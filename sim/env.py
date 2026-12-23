"""Gymnasium environments for Kestrel. gymnasium.make("Kestrel/Tabletop-v0", task="apple_in_bowl", control="joint")"""
import os
os.environ.setdefault("SHIM_MCCOMPAT", "0x800000001")               # ask Windows for the NVIDIA chip; ignored elsewhere
import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
import kitchen, scene
from control import *

CAMERAS = {"head": (480, 640), "wrist_L": (240, 320), "wrist_R": (240, 320), "room": (720, 1280)}
TASKS = {f"lift_{o}": (o, "lift", f"pick up the {o}") for o in scene.OBJECTS} | {f"{o}_in_bowl": (o, "bowl", f"put the {o} in the bowl") for o in ("apple", "lemon", "lime", "onion", "baseball")}
CHORES = {"fetch_apple": ({"apple": "bowl"}, "find the apple and put it in the bowl"),
          "swap": ({"lemon": "dining table", "spray_can": "sideboard"}, "bring the lemon to the dining table and take the spray can to the sideboard"),
          "tidy": ({"apple": "bowl", "lemon": "dining table", "lime": "dining table", "spray_can": "sideboard", "milk_can": "sideboard"},
                   "tidy the house: the apple goes in the bowl, the lemon and lime on the dining table, the spray can and milk can on the sideboard in the other room")}
KITCHEN = {"clear_table": ({"mug": "sink", "tin_can": "bin", "paper": "bin"}, "clear the table: the mug goes in the sink, the empty tin and the crumpled paper in the bin"),
           "put_away": ({"milk_can": "cupboard", "salt_box": "cupboard", "fork": "drawer", "spoon": "drawer"}, "put things away: the milk can and the salt in the food cupboard, the fork and spoon in the cutlery drawer, and leave both shut"),
           "wash_up": ({"plate_1": "rack", "plate_2": "rack"}, "wash both plates with the sponge until no dirt is left and stand them in the dish rack")}
KITCHEN["clean_up"] = ({k: v for goals, _ in KITCHEN.values() for k, v in goals.items()}, "clean up after dinner: " + "; ".join(t.split(": ")[-1] for _, t in KITCHEN.values()))
HZ = 25
TICK = .02                                                    # s between everything slower than the physics and the motor loop
CREEP = 1e-4                                                  # m in a tick
HOME = READY.copy(); HOME[:14] = [0, -.15, -.03, 1.95, -.1, -.2, .33]*2; HOME[14], HOME[17] = .42, .66      # elbows bent: hands clear of the table, the head camera's view and the doorway
SHOT = sum(int(getattr(mujoco.mjtState, f"mjSTATE_{n}")) for n in ("TIME", "QPOS", "MOCAP_POS", "MOCAP_QUAT"))      # what a recording keeps of each moment


class Camera:
    """Offscreen images of one size from MuJoCo's physically based renderer. Changing size mid-run costs 200 ms, so each size gets its own."""
    def __init__(self, m, size):
        from mujoco import mjrf
        from mujoco.rendering.filament import model_scene, renderer
        cfg = mjrf.ContextConfig(); cfg.graphics_api = mjrf.GraphicsApi.GRAPHICS_API_OPENGL; self.m, self.ctx, self.View = m, mjrf.Context(cfg), renderer.View; mode, px = mjrf.DrawMode, mjrf.PixelFormat
        self.r = renderer.Renderer(self.ctx); self.ctx.set_clear_color([.80, .88, 1.0]); self.scene = model_scene.ModelScene(self.ctx, m, self.r.scene("s"))
        self.kinds = {"rgb": (mode.DRAW_MODE_DEFAULT, np.empty((*size, 3), np.uint8), px.PIXEL_FORMAT_RGB8), "depth": (mode.DRAW_MODE_DEPTH, np.empty(size, np.float32), px.PIXEL_FORMAT_R32F)}
        for n, (_, buf, fmt) in self.kinds.items(): self.r.target(n, buf, fmt)

    def shoot(self, d, name, kind="rgb"):
        """kind: "rgb" or "depth" (metres along the view axis)."""
        m = self.m; c = mujoco.MjvCamera(); c.type, c.fixedcamid = mujoco.mjtCamera.mjCAMERA_FIXED, m.camera(name).id; self.scene.update(d); mode, buf, _ = self.kinds[kind]
        self.r.render([self.View(scene="s", target=kind, camera=mujoco.mjv_camera2GLCamera(m, d, c), draw_mode=mode, post_processing=kind == "rgb")])
        if kind == "rgb": return buf.copy()
        near, far = m.vis.map.znear*m.stat.extent, m.vis.map.zfar*m.stat.extent; return near*far/(buf*(far - near) + near)


class Tabletop(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": HZ}

    def __init__(self, task="apple_in_bowl", control="joint", cameras=(), render_mode=None, seconds=20, looks=True):
        """control: "joint" 23 joint targets and base speed, "hand" 29 hand-pose targets, "torque" 28 motor torques as a share of each limit. looks=False skips all textures when no camera is needed."""
        self.task, self.control, self.cameras, self.render_mode, self.limit = task, control, tuple(cameras), render_mode, int(seconds*HZ); self.setup(task)
        mujoco.mj_setCacheCapacity(mujoco.mj_getCache(), 0)      # it would keep a second copy of every texture, 0.5 GB
        self.m = self.build(looks).compile(); self.d = mujoco.MjData(self.m); self.robot = Kestrel(self.m, self.d); self.lens = {}; k = self.robot
        f = lambda lo, hi: spaces.Box(np.float32(lo), np.float32(hi), dtype=np.float32); base = [1, 1, 1.5]; big = lambda n: spaces.Box(-np.inf, np.inf, (n,), np.float32)
        lo, hi = k.lo, k.hi; box = [-1.2, -1.2, -1.0, *[-1]*6, 0], [1.2, 1.2, 1.0, *[1]*6, OPEN]
        self.action_space = {"joint": f([*lo[:7], 0, *lo[7:14], 0, *lo[14:], *np.negative(base)], [*hi[:7], OPEN, *hi[7:14], OPEN, *hi[14:], *base]),
                             "hand": f([*box[0], *box[0], 0, 0, *np.negative(base), *lo[14:]], [*box[1], *box[1], 1, 1, *base, *hi[14:]]), "torque": f([-1]*28, [1]*28)}[control]
        self.observation_space = spaces.Dict({"joint_pos": big(20), "joint_vel": big(20), "joint_torque": big(20), "hand_pose": big(18), "base": big(6), **({"objects": big(7*len(self.bodies))} if self.tells else {}),
                                              **{c: spaces.Box(0, 255, (*CAMERAS[c], 3), np.uint8) for c in self.cameras}})

    tells = True                                                  # observations include the true object positions
    places = scene.PLACES                                         # the furniture, in words
    aside = {}                                                    # joints of things that move by themselves, and where to put them so they are off the map

    def build(self, looks): return scene.build(self.objects, looks)

    def setup(self, task):
        self.object, self.kind, self.instruction = TASKS[task]; self.objects = [self.object, *[o for o in ("apple", "lemon", "spray_can") if o != self.object][:2]]; self.bodies = [*self.objects, "bowl"]

    def starts(self): return dict.fromkeys(self.bodies, "dining table")

    # ---- episode ----
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed); mujoco.mj_resetData(self.m, self.d); self.robot.reset(HOME); self.place()
        if not self.tells: self.robot.dead_reckon((0, 0, 0), self.np_random)
        self.steps, self.grasp = 0, {}; mujoco.mj_forward(self.m, self.d); self.run(.4); self.start = self.d.body(self.object).xpos[2]; return self.observe(), self.info()

    def place(self):
        spots = {n: [] for n in scene.SURFACES}
        for name, surface in self.starts().items():
            side = 1 if len(spots[surface]) % 2 else -1
            for _ in range(500):
                p = scene.spot(surface, self.np_random.uniform(*scene.REACH[0]), side*self.np_random.uniform(.06, scene.REACH[1]))
                if all(np.hypot(*(p - q)) > .15 for q in spots[surface]): break
            spots[surface].append(p); h = 0 if name == "bowl" else scene.size(name)[2]/2; a = self.np_random.uniform(-180, 180)
            self.d.joint(name).qpos = [*p, scene.SURFACES[surface]["top"] + h + .001, *scene.yaw(a)]

    def run(self, seconds):
        """Let the 500 Hz controller and the physics run on."""
        for n in range(max(1, round(seconds/self.m.opt.timestep))):
            mujoco.mj_step1(self.m, self.d)
            if n % round(TICK/self.m.opt.timestep) == 0: self.stick()
            self.robot.update(); mujoco.mj_step2(self.m, self.d)

    def stick(self):
        """MuJoCo's friction stops speed but not drift: every step a turning hand flings what it holds a hair outward, enough to lose a fork in seconds. Take back creep too slow to be a real slip."""
        d, was, self.grasp = self.d, self.grasp, {}
        for s, n in self.holding().items():
            tip, b = d.site(f"tcp_{s[0].upper()}"), d.body(n); R = tip.xmat.reshape(3, 3); p = R.T @ (b.xpos - tip.xpos); creep = (p - was.get((s, n), p))*(1, 0, 1)      # across the jaws the fingers decide
            if np.linalg.norm(creep) < CREEP: d.joint(n).qpos[:3] -= R @ creep; p = p - creep
            self.grasp[s, n] = p

    def apply(self, a):
        k = self.robot
        if self.control == "torque": k.torques(dict(zip(MOTORS, a*CAP))); return True
        if self.control == "joint":
            k.joints(dict(zip(BODY, [*a[:7], *a[8:15], *a[16:20]]))); k.gripper("left", a[7]); k.gripper("right", a[15]); k.drive(a[20:]); return True
        ok = True
        for i, s in enumerate(SIDES):
            p, u, v = a[10*i:10*i+3], a[10*i+3:10*i+6], a[10*i+6:10*i+9]; u = u/max(np.linalg.norm(u), 1e-6); v = v - u*(u @ v); v = v/max(np.linalg.norm(v), 1e-6); ok &= k.hand(s, p, np.stack([u, v, np.cross(u, v)], 1)); k.gripper(s, a[10*i+9])
        k.stiff = np.clip(a[20:22], 0, 1); k.drive(a[22:25]); k.joints(dict(zip(BODY[14:], a[25:]))); return ok

    def step(self, action):
        a = np.clip(np.asarray(action, np.float64), self.action_space.low, self.action_space.high); reach = self.apply(a); self.run(1/HZ); self.steps += 1; i = self.info() | {"in_reach": reach}
        fell = self.d.xmat[self.robot.base][8] < .9 or self.d.body(self.object).xpos[2] < .3; return self.observe(), self.reward(i), i["success"] or fell, self.steps >= self.limit, i

    # ---- what the robot knows ----
    def observe(self):
        k, d = self.robot, self.d; v = k.speeds()[:20]; q = np.concatenate([d.qpos[k.q[:14]], d.qpos[k.jq].sum(1), d.qpos[k.q[14:]]]); hands = [np.concatenate([p, R[:, 0], R[:, 1]]) for p, R in (k.tcp(s, "carriage") for s in SIDES)]
        out = dict(joint_pos=q, joint_vel=v, joint_torque=k.tau[:20], hand_pose=np.concatenate(hands), base=np.concatenate([k.pose(), k.tref]))
        if self.tells: out["objects"] = np.concatenate([d.joint(n).qpos for n in self.bodies])
        return {n: x.astype(np.float32) for n, x in out.items()} | self.look(self.cameras)

    def look(self, names, kind="rgb"):
        for z in {CAMERAS[n] for n in names} - self.lens.keys(): self.lens[z] = Camera(self.m, z)
        return {n: self.lens[CAMERAS[n]].shoot(self.d, n, kind) for n in names}

    def held(self, name):
        """Which hand holds the object: both finger pads must touch it."""
        b = self.m.geom_bodyid[self.d.contact.geom]; touch = {self.m.body(int(i)).name for i in b[(b == self.m.body(name).id).any(1)].ravel()}
        return next((s for s in SIDES if {f"jawL_{s[0].upper()}", f"jawR_{s[0].upper()}"} <= touch), None)

    def holding(self): return {s: o for o in self.objects if (s := self.held(o))}

    def rests(self, name, where):
        """Is the object really in the bowl, or standing on the named surface, and let go?"""
        p = self.d.body(name).xpos; b = self.d.body("bowl"); r = p - b.xpos
        if self.held(name): return False
        if where == "bowl": return bool(np.hypot(*r[:2]) < .045 and 0 < r[2] < .08 and b.xmat[8] > .9)
        s = scene.SURFACES[where]; return bool(np.all(np.abs(scene.local(where, p)) < s["half"]) and 0 < p[2] - s["top"] < .1 and np.hypot(*r[:2]) > .06)

    def info(self):
        held = self.held(self.object); ok = self.d.body(self.object).xpos[2] > self.start + .10 and held is not None if self.kind == "lift" else self.rests(self.object, "bowl")
        return dict(success=bool(ok), held=held, instruction=self.instruction)

    def reward(self, i):
        p = self.d.body(self.object).xpos; near = min(np.linalg.norm(self.robot.tcp(s)[0] - p) for s in SIDES); r = 1 - np.tanh(4*near) + (i["held"] is not None)
        if self.kind == "bowl" and i["held"]: r += 1 - np.tanh(4*np.linalg.norm(p - self.d.body("bowl").xpos - (0, 0, .08)))
        return float(r + 10*i["success"])

    def render(self): return self.look(["room"])["room"]


class Home(Tabletop):
    """Two rooms and a chore that needs both. Nothing in the observations says where the objects are: only the cameras can tell."""
    tells = False

    def __init__(self, task="tidy", seconds=900, **kw): super().__init__(task, seconds=seconds, **kw)

    def setup(self, task): self.goals, self.instruction = CHORES[task]; self.objects = list(self.goals); self.bodies = [*self.objects, "bowl"]; self.object = self.objects[0]

    def starts(self): return {n: self.np_random.choice([s for s in scene.SURFACES if s != ("dining table" if g == "bowl" else g)]) for n, g in self.goals.items()} | {"bowl": "dining table"}

    def info(self): done = {n: self.rests(n, g) for n, g in self.goals.items()}; return dict(success=all(done.values()), done=done, held=self.holding(), instruction=self.instruction)

    def reward(self, i): return float(np.mean(list(i["done"].values())) + 10*i["success"])


class Kitchen(Home):
    """The dining room after dinner, a kitchen next door, and a robot vacuum going about its own business in both."""
    places = {"dining table": scene.PLACES["dining table"], **kitchen.PLACES, "robot vacuum": "roams both rooms"}
    aside = {"vac_x": 30}
    RUB = .12                                                     # how far the sponge must slide over a smear to lift it, m

    def __init__(self, task="clean_up", **kw):
        super().__init__(task, **kw); m = self.m; self.plates = [o for o in self.objects if o.startswith("plate")]; self.dirt = {p: m.body_mocapid[[m.body(f"dirt_{p}_{i}").id for i in range(len(kitchen.SPOTS))]] for p in self.plates}
        self.vac = m.joint("vac_x").dofadr[0] + np.arange(3)

    def build(self, looks): return kitchen.build(self.objects, looks)

    def setup(self, task): self.goals, self.instruction = KITCHEN[task]; self.bodies = self.objects = [*self.goals, *(["sponge"] if "plate_1" in self.goals else [])]; self.object = self.objects[0]

    def place(self):
        rng, top = self.np_random, scene.SURFACES["dining table"]["top"]; row = rng.permutation([-.42, -.21, 0, .21, .42]); sides = rng.permutation([-1, 1]); inner = rng.permutation([-1, 1])
        at = {f"plate_{i + 1}": (.116, .30*sides[i], 0) for i in range(2)} | {n: (.15, .065*inner[i], 180) for i, n in enumerate(("fork", "spoon"))} | {n: (.35, row[i], rng.uniform(-180, 180)) for i, n in enumerate(("mug", "milk_can", "salt_box", "tin_can", "paper"))}
        for n in self.objects:
            if n == "sponge": self.d.joint(n).qpos = [rng.uniform(-4.36, -4.28), rng.uniform(-1.76, -1.70), kitchen.TOP + .001, *scene.yaw(rng.uniform(70, 110))]; continue
            deep, side, a = at[n]; loose = 0 if n.startswith("plate") else 1; p = scene.spot("dining table", deep + rng.uniform(-.006, .006) + loose*rng.uniform(-.02, .02), side + rng.uniform(-.03, .03)*(1 if a != 180 else .3))
            self.d.joint(n).qpos = [*p, top + .001 + (scene.size(n)[2]/2 if n in kitchen.SCANNED else 0), *scene.yaw(a + rng.uniform(-12, 12))]
        self.d.joint("vac_x").qpos, self.d.joint("vac_y").qpos, self.d.joint("vac_turn").qpos = rng.uniform(-5, -3), rng.uniform(-.6, .6), rng.uniform(-3, 3); self.roam, self.stuck, self.aim = 0., 0., None; self.rub = {p: np.zeros(len(kitchen.SPOTS)) for p in self.plates}; self.last = {}

    def run(self, seconds):
        for _ in range(max(1, round(seconds/TICK))): self.wander(TICK); super().run(TICK); self.scrub()

    def wander(self, dt):
        """The vacuum rolls straight until something stops it, backs off and picks a new way."""
        v = self.d.qvel[self.vac]; a = float(self.d.joint("vac_turn").qpos[0]); ahead = v[0]*np.cos(a) + v[1]*np.sin(a); go, spin = .22, 0.
        if self.roam > 0:
            self.roam -= dt; go = -.12
            if self.roam <= 0: self.aim = a + self.np_random.choice([-1, 1])*self.np_random.uniform(1, 2.6)
        elif self.aim is not None:
            e = self.aim - a; go, spin = 0., np.clip(4*e, -1.8, 1.8)
            if abs(e) < .04: self.aim = None
        else:
            self.stuck = self.stuck + dt if ahead < .05 else 0
            if self.stuck > .5: self.stuck, self.roam = 0, .6
        self.d.qfrc_applied[self.vac] = np.clip(np.array([80, 80, 1.])*([go*np.cos(a), go*np.sin(a), spin] - v), [-12, -12, -.6], [12, 12, .6])

    def scrub(self):
        """Smears follow their plate; a sponge sliding over one wears it away."""
        d = self.d; touching = np.sort(self.m.geom_bodyid[d.contact.geom], 1)
        for p, ids in self.dirt.items():
            b, sp, pad = d.body(p), d.body("sponge"), self.m.geom("sponge"); R = b.xmat.reshape(3, 3); at = (sp.xpos - b.xpos) @ R; S = R.T @ sp.xmat.reshape(3, 3); spots = np.c_[kitchen.SPOTS, np.full(len(ids), .0065)]
            if (touching == sorted((b.id, sp.id))).all(1).any():
                if p in self.last: self.rub[p][np.all(np.abs((spots - at) @ S - pad.pos) < pad.size + (.003, .005, .0075), axis=1)] += min(np.linalg.norm(at - self.last[p]), .02)
                self.last[p] = at
            else: self.last.pop(p, None)
            left = self.rub[p] < self.RUB; d.mocap_pos[ids] = np.where(left[:, None], b.xpos + spots @ R.T, (0, 0, -1)); d.mocap_quat[ids] = b.xquat

    def rests(self, name, where):
        p, b = self.d.body(name).xpos, self.d.body(name); x0, x1, y0, y1 = kitchen.SINK; a0, a1, front = kitchen.LARDER
        if self.held(name): return False
        if where == "sink": return bool(x0 < p[0] < x1 and y0 < p[1] < y1 and p[2] < kitchen.TOP)
        if where == "bin": return bool(np.hypot(*(p[:2] - kitchen.BIN[:2])) < kitchen.BIN[2] and p[2] < kitchen.BIN[3])
        if where == "cupboard": return bool(a0 < p[0] < a1 and front < p[1] and kitchen.SHELVES[0] < p[2] < 2.0) and self.shut("cupboard_left") and self.shut("cupboard_right")
        if where == "drawer": q = p - self.d.body("drawer").xpos; return bool(abs(q[0]) < .33 and -.5 < q[1] < 0 and .69 < p[2] < .82) and self.shut("drawer")
        (x, y), up = kitchen.RACK, abs(b.xmat[8]); return bool(abs(p[0] - x) < .25 and abs(p[1] - y) < .12 and p[2] > kitchen.TOP + .06 and up < .4) and bool(np.all(self.rub[name] >= self.RUB))

    def shut(self, joint): return bool(abs(self.d.joint(joint).qpos[0]) < .03)


def make(task, **kw): return (Kitchen if task in KITCHEN else Home if task in CHORES else Tabletop)(task, **kw)


gym.register("Kestrel/Tabletop-v0", entry_point=Tabletop)
gym.register("Kestrel/Home-v0", entry_point=Home)
gym.register("Kestrel/Kitchen-v0", entry_point=Kitchen)
