"""Gymnasium environments for Kestrel. gymnasium.make("Kestrel/Tabletop-v0", task="apple_in_bowl", control="joint")"""
import os
os.environ.setdefault("SHIM_MCCOMPAT", "0x800000001")               # ask Windows for the NVIDIA chip; ignored elsewhere
import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
import scene
from control import *

CAMERAS = {"head": (480, 640), "wrist_L": (240, 320), "wrist_R": (240, 320), "room": (720, 1280)}
TASKS = {f"lift_{o}": (o, "lift", f"pick up the {o}") for o in scene.OBJECTS} | {f"{o}_in_bowl": (o, "bowl", f"put the {o} in the bowl") for o in ("apple", "lemon", "lime", "onion", "baseball")}
CHORES = {"fetch_apple": ({"apple": "bowl"}, "find the apple and put it in the bowl"),
          "swap": ({"lemon": "dining table", "spray_can": "sideboard"}, "bring the lemon to the dining table and take the spray can to the sideboard"),
          "tidy": ({"apple": "bowl", "lemon": "dining table", "lime": "dining table", "spray_can": "sideboard", "milk_can": "sideboard"},
                   "tidy the house: the apple goes in the bowl, the lemon and lime on the dining table, the spray can and milk can on the sideboard in the other room")}
HZ = 25
HOME = READY.copy(); HOME[:14] = [0, -.15, -.03, 1.95, -.1, -.2, .33]*2; HOME[14], HOME[17] = .42, .66      # elbows bent: hands clear of the table, the head camera's view and the doorway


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
        self.m = scene.build(self.objects, looks).compile(); self.d = mujoco.MjData(self.m); self.robot = Kestrel(self.m, self.d); self.lens = {}; k = self.robot
        f = lambda lo, hi: spaces.Box(np.float32(lo), np.float32(hi), dtype=np.float32); base = [1, 1, 1.5]; big = lambda n: spaces.Box(-np.inf, np.inf, (n,), np.float32)
        lo, hi = k.lo, k.hi; box = [-1.2, -1.2, -1.0, *[-1]*6, 0], [1.2, 1.2, 1.0, *[1]*6, OPEN]
        self.action_space = {"joint": f([*lo[:7], 0, *lo[7:14], 0, *lo[14:], *np.negative(base)], [*hi[:7], OPEN, *hi[7:14], OPEN, *hi[14:], *base]),
                             "hand": f([*box[0], *box[0], 0, 0, *np.negative(base), *lo[14:]], [*box[1], *box[1], 1, 1, *base, *hi[14:]]), "torque": f([-1]*28, [1]*28)}[control]
        self.observation_space = spaces.Dict({"joint_pos": big(20), "joint_vel": big(20), "joint_torque": big(20), "hand_pose": big(18), "base": big(6), **({"objects": big(7*len(self.bodies))} if self.tells else {}),
                                              **{c: spaces.Box(0, 255, (*CAMERAS[c], 3), np.uint8) for c in self.cameras}})

    tells = True                                                  # observations include the true object positions

    def setup(self, task):
        self.object, self.kind, self.instruction = TASKS[task]; self.objects = [self.object, *[o for o in ("apple", "lemon", "spray_can") if o != self.object][:2]]; self.bodies = [*self.objects, "bowl"]

    def starts(self): return dict.fromkeys(self.bodies, "dining table")

    # ---- episode ----
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed); mujoco.mj_resetData(self.m, self.d); self.robot.reset(HOME); spots = {n: [] for n in scene.SURFACES}
        for name, surface in self.starts().items():
            side = 1 if len(spots[surface]) % 2 else -1
            for _ in range(500):
                p = scene.spot(surface, self.np_random.uniform(*scene.REACH[0]), side*self.np_random.uniform(.06, scene.REACH[1]))
                if all(np.hypot(*(p - q)) > .15 for q in spots[surface]): break
            spots[surface].append(p); h = 0 if name == "bowl" else scene.size(name)[2]/2; a = self.np_random.uniform(-180, 180)
            self.d.joint(name).qpos = [*p, scene.SURFACES[surface]["top"] + h + .001, *scene.yaw(a)]
        if not self.tells: self.robot.dead_reckon((0, 0, 0), self.np_random)
        self.steps = 0; mujoco.mj_forward(self.m, self.d); self.run(.4); self.start = self.d.body(self.object).xpos[2]; return self.observe(), self.info()

    def run(self, seconds):
        """Let the 500 Hz controller and the physics run on."""
        for _ in range(max(1, round(seconds/self.m.opt.timestep))):
            mujoco.mj_step1(self.m, self.d); self.robot.update(); mujoco.mj_step2(self.m, self.d)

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
        g = self.m.geom_bodyid; b = self.m.body(name).id; touch = {self.m.body(int(g[c.geom1] if g[c.geom2] == b else g[c.geom2])).name for c in self.d.contact if b in (g[c.geom1], g[c.geom2])}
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


gym.register("Kestrel/Tabletop-v0", entry_point=Tabletop)
gym.register("Kestrel/Home-v0", entry_point=Home)
