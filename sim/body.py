"""What stands between the MCP tools and the controller: cameras with a real sensor's flaws, finding its own place on the house map, and moves that are checked against that map first."""
import cv2
import mujoco
import numpy as np
import scene
from control import SIDES, kin
from env import CAMERAS, HOME

RANGE = {"head": (.4, 6.0), "wrist_L": (.07, .6), "wrist_R": (.07, .6)}      # m, usable depth of the RealSense D455 and D405
GRAIN = {"head": .0022, "wrist_L": .0068, "wrist_R": .0068}                  # ASSUMED depth noise at 1 m, growing with distance squared
VISIBLE = np.array([0, 0, 1, 0, 0, 0], np.uint8)
CRAWL = .05                                                                  # slower than this, tyre friction would stall the wheels, m/s


def grasp_frame(pitch, yaw):
    """Hand rotation that approaches along (yaw, pitch down) with the jaws closing horizontally."""
    return kin.rot("z", yaw) @ kin.rot("y", pitch - np.pi/2)


class Body:
    """Knows the house map and the robot's own readings. It never reads where the objects are, nor where the base really is."""
    def __init__(self, env, seed=0):
        self.env, self.k, self.m = env, env.robot, env.m; self.rng = np.random.default_rng(seed); self.sim = mujoco.MjData(env.m); m = self.m
        self.mine = m.body_rootid == m.body_rootid[self.k.base]; self.floor = m.geom("floor").id; self.focal = {c: CAMERAS[c][0]/2/np.tan(np.radians(m.camera(c).fovy[0]/2)) for c in RANGE}
        self.mount = {c: (self.rng.normal(0, .002, 3), kin.rot("x", self.rng.normal(0, .0035)) @ kin.rot("y", self.rng.normal(0, .0035))) for c in RANGE}      # ASSUMED: cameras sit 2 mm and 0.2 deg off the drawing
        self.photos = {}; self.k.dead_reckon(self.rng.normal(0, (.03, .03, .02)), self.rng); self.locate()      # ASSUMED: whoever parked the robot was 3 cm and 1 deg off the mark

    def imagine(self, joints=None):
        """The mapped house with the robot where it believes it is, and none of the loose objects."""
        k, s = self.k, self.sim; s.qpos[:] = self.m.qpos0; x, y, a = k.pose(); s.qpos[:7] = x, y, 0, *scene.yaw(np.degrees(a))
        for i in (k.q, k.jq, k.sq): s.qpos[i] = self.env.d.qpos[i]
        for j, n in enumerate(self.env.bodies): s.joint(n).qpos = j, 0, -5, 1, 0, 0, 0
        if joints is not None: s.qpos[k.q] = joints
        mujoco.mj_kinematics(self.m, s)

    # ---- cameras ----
    def look(self, cam):
        """A colour picture. Its depth is kept for measure()."""
        self.photos[cam] = self.depth(cam), self.k.pose(); return self.env.look([cam])[cam]

    def measure(self, cam, pixels):
        """World points under pixels of the last picture from a camera, None where there is no reading."""
        shot, pose = self.photos[cam]; o, Rb = self.frame(pose); t, R = shot["at"]; out = []
        for u, v in pixels:
            z = shot["depth"][max(v - 2, 0):v + 3, max(u - 2, 0):u + 3]; z = z[z > 0]
            out.append(Rb @ (R @ self.rays(cam, np.array([v]), np.array([u]))[0]*np.median(z) + t) + o if len(z) else None)
        return out

    def depth(self, cam):
        """A depth image with a real sensor's flaws, and where the camera was, seen from the base."""
        z = self.env.look([cam], "depth")[cam]; edge = cv2.dilate(z, np.ones((3, 3))) - cv2.erode(z, np.ones((3, 3))) > .02 + .02*z; grain = cv2.resize(self.rng.normal(0, 1, (z.shape[0]//2, z.shape[1]//2)), z.shape[::-1])*1.5; z = z + GRAIN[cam]*z*z*grain
        z[edge | (z < RANGE[cam][0]) | (z > RANGE[cam][1])] = 0
        self.imagine(); mujoco.mj_camlight(self.m, self.sim); c, o, Rb = self.sim.cam(cam), self.sim.xpos[self.k.base], self.sim.xmat[self.k.base].reshape(3, 3); dt, dR = self.mount[cam]; Rc = c.xmat.reshape(3, 3)
        return dict(depth=z, at=(Rb.T @ (c.xpos + Rc @ dt - o), Rb.T @ Rc @ dR))

    def rays(self, cam, v, u): (h, w), f = CAMERAS[cam], self.focal[cam]; return np.stack([(u + .5 - w/2)/f, -(v + .5 - h/2)/f, -np.ones(len(u))], 1)

    @staticmethod
    def frame(pose): return np.array([*pose[:2], 0]), kin.rot("z", pose[2])

    def locate(self):
        """Look left, right and ahead, then correct the base's place by matching depth to the house map."""
        shots = []
        for pan in (.6, -.6, 0): self.k.joints(dict(head_pan=pan, head_tilt=.62)); self.env.run(.45); shots.append(self.depth("head"))
        T, N, D, S = [], [], [], []
        for n, s in enumerate(shots): v, u = np.nonzero(s["depth"]); i = self.rng.choice(len(v), min(350, len(v)), False); t, R = s["at"]; T.append(t); N.append(np.full(len(i), n)); D.append(self.rays("head", v[i], u[i]) @ R.T); S.append(s["depth"][v[i], u[i]])
        T = np.stack(T); N, D, S = map(np.concatenate, (N, D, S)); start = pose = self.k.pose(); self.imagine(); lens = self.m.camera("head").bodyid[0]
        def cast(p):
            o, R = self.frame(p); d, g = np.empty(len(S)), np.empty(len(S), np.int32); W = D @ R.T
            for n, c in enumerate(T @ R.T + o): j = np.flatnonzero(N == n); a, b = np.empty(len(j)), np.empty(len(j), np.int32); mujoco.mj_multiRay(self.m, self.sim, c, W[j].ravel(), VISIBLE, 1, lens, b, a, None, len(j), 20.0); d[j], g[j] = a, b
            return S - d, g
        g = cast(pose)[1]; own = (g >= 0) & self.mine[self.m.geom_bodyid[g]]; N, D, S = N[~own], D[~own], S[~own]; self.sim.qpos[2] = -50; mujoco.mj_kinematics(self.m, self.sim)      # drop the pixels that show its own arms, then leave only the house to hit
        trust = len(S)*np.diag((.0002, .0002, .0004))      # where the images leave a direction open, keep to the wheels
        for scale in (.3, .15, .15, .08, .05, .03, .03):      # tightening: loose objects are not on the map and drop out as misfits
            r, g = cast(pose); ok = g >= 0; J = np.empty((len(r), 3))
            for a, h in enumerate((.004, .004, .002)): q = pose.copy(); q[a] += h; r2, g2 = cast(q); J[:, a] = (r2 - r)/h; ok &= g2 >= 0
            ok &= (np.abs(r) < scale) & (np.abs(J).max(1) < 20)
            if ok.sum() < 60: break
            w = (1 - (r[ok]/scale)**2)/S[ok]; A = J[ok]*w[:, None]; pose = pose - np.linalg.solve(A.T @ A + trust, A.T @ (r[ok]*w) + trust @ (pose - start))
        move = pose - start; good = np.hypot(*move[:2]) < .3 and abs(move[2]) < .2
        if good: self.k.track[:] = pose; self.k.hold = None
        return good

    # ---- moving ----
    def clear(self, joints):
        """True when the robot, with its joints there, touches neither the mapped house nor itself."""
        self.imagine(joints); m = self.m; mujoco.mj_collision(m, self.sim); return not any(self.floor not in (c.geom1, c.geom2) and self.mine[m.geom_bodyid[[c.geom1, c.geom2]]].any() for c in self.sim.contact)

    def path(self, q0, q1): return all(self.clear(q0 + (q1 - q0)*t) for t in np.linspace(0, 1, 15)[1:])

    def go(self, *stops, speed=1.0):
        """Smooth, coordinated move through sets of joint positions at a share of the mode's speed."""
        k = self.k; Q = np.array([k.goal, *stops]); step = np.diff(Q, axis=0); top = k.vmax*speed*.6; top[14] = k.vlift*.8; when = np.r_[0, np.cumsum(np.abs(step/top).max(1))]
        if when[-1] < 1e-6: return
        n = int(np.ceil(max(.3, 1.5*when[-1])*50))
        for t in np.arange(1, n + 1)/n: at = when[-1]*t*t*(3 - 2*t); k.goal = np.array([np.interp(at, when, q) for q in Q.T]); self.env.run(.02)
        self.env.run(.12)

    def line(self, side, p, R):
        """Joint positions that take a hand straight to a pose in the carriage frame, or None if the arm cannot follow the line."""
        k = self.k; i = 7*SIDES.index(side); p0, R0 = k.tcp(side, "carriage"); a, b, turn = scene.quat(R0), scene.quat(R), np.zeros(3); mujoco.mju_subQuat(turn, b, a); n = int(np.ceil(max(np.linalg.norm(p - p0)/.02, np.linalg.norm(turn)/.1, 1))); stops = [k.goal]
        for t in np.arange(1, n + 1)/n:
            w, Rt, q = a.copy(), np.zeros(9), stops[-1].copy(); mujoco.mju_quatIntegrate(w, turn, t); mujoco.mju_quat2Mat(Rt, w); arm = k.solve(side, p0 + (p - p0)*t, Rt.reshape(3, 3), q[i:i+7])
            if arm is None or np.abs(arm - q[i:i+7]).max() > .5: return None      # a jump means the elbow would have to flip on the way
            q[i:i+7] = arm; stops.append(q)
        return stops[1:]

    def move_hand(self, side, point, pitch, heading, speed, arc=False):
        """Go to a world point, straight unless an arc is allowed. Returns (moved, why not)."""
        k = self.k; o, Rc = k.world(k.carriage); p, R = Rc.T @ (np.asarray(point) - o), Rc.T @ grasp_frame(pitch, heading); arm = k.solve(side, p, R)
        if arm is None: return False, "out of reach at this lift height; try another pitch, heading, lift or base position"
        if arc: i = 7*SIDES.index(side); q = k.goal.copy(); q[i:i+7] = arm; stops = [q]; free = self.path(k.goal, q)
        else:
            stops = self.line(side, p, R)
            if stops is None: return False, "in reach, but the arm cannot follow a straight line there; go by way of another point, or set arc=true if there is nothing loose nearby to knock over"
            free = all(map(self.clear, stops))
        if not free: return False, "the way there would hit the furniture or the robot; go round by way of another point"
        self.go(*stops, speed=speed); return True, ""

    def home(self):
        """Raise the lift if it is low, bring the arms in, then settle at the ready height when that is clear."""
        q = self.k.goal.copy(); q[14] = max(q[14], HOME[14]); self.go(q); q = np.r_[HOME[:14], q[14:]]; self.go(q)
        if self.path(q, HOME): self.go(HOME)

    def drive_to(self, x, y, heading=None):
        """Roll the base in a straight line to a floor position. Returns whether it got there."""
        k = self.k; h = k.pose()[2] if heading is None else heading; best, stuck = np.inf, 0
        for _ in range(500):
            e = k.offset((x, y, h)); n = np.hypot(*e[:2]); far, off = n > .008, abs(e[2]) > .015; left = n + .3*abs(e[2]); stuck = 0 if left < best - .002 else stuck + 1; best = min(best, left)
            if not (far or off) or stuck > 40: break      # no closer for 1.6 s: something is in the way
            v, w = np.clip(2*n, CRAWL*far, .8*k.vbase), np.clip(2.5*abs(e[2]), CRAWL*2*off, 1.2); k.drive([*(e[:2]*v/max(n, 1e-9)), np.copysign(w, e[2])]); self.env.run(.04)
        k.drive((0, 0, 0)); self.env.run(.5); return bool(np.hypot(*k.offset((x, y, h))[:2]) < .03)
