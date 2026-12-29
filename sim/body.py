"""What stands between the MCP tools and the controller: cameras with a real sensor's flaws, finding its own place on the house map, and moves that are checked against that map first.
Every move is a generator that sets targets and yields once per TICK, so the world's clock never has to wait for it."""
import cv2
import mujoco
import numpy as np
import scene
from control import SIDES, kin
from env import CAMERAS, HOME, TICK

RANGE = {"head": (.4, 6.0), "wrist_L": (.07, .6), "wrist_R": (.07, .6)}      # m, usable depth of the RealSense D455 and D405
GRAIN = {"head": .0022, "wrist_L": .0068, "wrist_R": .0068}                  # ASSUMED depth noise at 1 m, growing with distance squared
VISIBLE, HOUSE = np.array([[0, 1, 1, 0, 0, 0], [0, 0, 1, 0, 0, 0]], np.uint8)      # what a camera sees, and the same without doors and drawers
PARTS = {"left": range(7), "right": range(7, 14), "trunk": (14, 15), "head": (16, 17), "base": ()}      # what a move can keep busy, and its joints
BUMP = .09                                                                   # an arm joint this far behind its target has met something, rad: free moves reach .06
SQUEEZE = 1.6                                                                # grip per newton of pull: holds down to a friction of 0.3
STEPS = np.arange(-5, 6)/10                                                   # base moves to consider when a hand cannot reach, m
TOUCH = .002                                                                 # fingertips may press this far into a surface to get hold of something flat, m
TURN = 1.2                                                                   # base turning speed, rad/s
CRAWL = .05                                                                  # slower than this, tyre friction would stall the wheels, m/s


def first(clashes): return next(filter(None, clashes), "")


def grasp_frame(pitch, yaw, roll):
    """Hand rotation that approaches along (yaw, pitch down). The jaws close horizontally at roll 0 and up and down at a quarter turn."""
    return kin.rot("z", yaw) @ kin.rot("y", pitch - np.pi/2) @ kin.rot("z", roll)


def settle(cast, guess, S, trust):
    """Least squares from a guess at the base's pose. It tightens as it goes: loose objects are not on the map and drop out as misfits."""
    pose = guess
    for scale in (.3, .15, .15, .08, .05, .03, .03):
        r, g, at_door = cast(pose); ok = g >= 0; J = np.empty((len(r), 3))
        for a, h in enumerate((.004, .004, .002)): q = pose.copy(); q[a] += h; r2, g2, _ = cast(q); J[:, a] = (r2 - r)/h; ok &= g2 >= 0
        ok &= (np.abs(r) < scale) & (np.abs(J).max(1) < 20)
        if (ok & ~at_door).sum() > 200: ok &= ~at_door
        if ok.sum() < 60: break
        w = (1 - (r[ok]/scale)**2)/S[ok]; A = J[ok]*w[:, None]; pose = pose - np.linalg.solve(A.T @ A + trust, A.T @ (r[ok]*w) + trust @ (pose - guess))
    return pose


class Body:
    """Knows the house map and the robot's own readings. It never reads where the objects are, nor where the base really is."""
    def __init__(self, env, seed=0):
        self.env, self.k, self.m = env, env.robot, env.m; self.rng = np.random.default_rng(seed); self.sim = mujoco.MjData(env.m); m = self.m
        self.mine = m.body_rootid == m.body_rootid[self.k.base]; self.mine[self.k.cables.bodies] = True; self.fixed = m.body_weldid == 0; self.floor = m.geom("floor").id; self.focal = {c: CAMERAS[c][0]/2/np.tan(np.radians(m.camera(c).fovy[0]/2)) for c in RANGE}
        self.mount = {c: (self.rng.normal(0, .002, 3), kin.rot("x", self.rng.normal(0, .0035)) @ kin.rot("y", self.rng.normal(0, .0035))) for c in RANGE}      # ASSUMED: cameras sit 2 mm and 0.2 deg off the drawing
        for j, n in enumerate(env.bodies): self.sim.joint(n).qpos = j, 0, -5, 1, 0, 0, 0
        for n, v in env.aside.items(): self.sim.joint(n).qpos = v
        self.bare = self.sim.qpos.copy()      # the house with everything loose out of the way
        self.photos, self.moves, self.news, self.held = {}, {}, [], [False, False]; self.k.dead_reckon(self.rng.normal(0, (.03, .03, .02)), self.rng); self.start("locate", ("head",), self.locate()); self.finish()      # ASSUMED: whoever parked the robot was 3 cm and 1 deg off the mark

    def imagine(self, joints=None, step=(0, 0, 0)):
        """The mapped house with the robot where it believes it is, or a step ahead, to the left and round from there, and none of the loose objects."""
        k, s = self.k, self.sim; s.qpos[:] = self.bare; x, y, a = k.pose(); c, n = np.cos(a), np.sin(a); s.qpos[:7] = x + c*step[0] - n*step[1], y + n*step[0] + c*step[1], 0, *scene.yaw(np.degrees(a + step[2]))
        for i in (k.q, k.jq, k.sq): s.qpos[i] = self.env.d.qpos[i]
        if joints is not None: s.qpos[k.q] = joints
        mujoco.mj_kinematics(self.m, s)

    # ---- moves over time ----
    def start(self, name, parts, move):
        """Begin a move. It takes over from any other that uses the same parts."""
        self.stop(parts); self.moves[name] = parts, move

    def stop(self, parts=tuple(PARTS)):
        for name in [n for n, (p, _) in self.moves.items() if set(p) & set(parts)]:
            busy, move = self.moves.pop(name); move.close(); self.news.append(f"{name}: stopped"); on = [j for p in busy for j in PARTS.get(p, ())]; self.k.goal[on] = self.env.d.qpos[self.k.q[on]]
            if "base" in busy: self.k.drive((0, 0, 0))

    def busy(self, *parts): return any(set(p) & set(parts) for p, _ in self.moves.values())

    def tick(self):
        for name, (_, move) in list(self.moves.items()):
            try: next(move)
            except StopIteration as end: del self.moves[name]; self.news.append(f"{name}: {end.value or 'done'}")
        for i, side in enumerate(SIDES):      # squeeze in step with the pull on the hand, before what it holds can slide out
            if not self.held[i]: continue
            pull = np.linalg.norm(self.k.load(side))
            if self.k.gap(side) < self.k.open[i] + .003: self.held[i] = False; self.news.append(f"{side} hand: lost what it held")
            elif self.k.grip[i] < min(SQUEEZE*pull, 140): self.k.gripper(side, self.k.open[i], 1.25*SQUEEZE*pull); self.news.append(f"{side} hand: {pull:.0f} N pull, gripping harder")

    def finish(self):
        """Run the world until every move is over."""
        while self.moves: self.tick(); self.env.run(TICK)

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
        for pan in (.6, -.6, 0):
            self.k.joints(dict(head_pan=pan, head_tilt=.62))
            for _ in range(23): yield
            shots.append(self.depth("head"))
        pose = self.match(shots)
        if pose is None: return "the view did not match the map; position unchanged"
        self.k.track[:] = pose; self.k.hold = None

    def match(self, shots):
        """The base pose from which the head's depth images fit the house map best, or None."""
        T, N, D, S = [], [], [], []
        for n, s in enumerate(shots): v, u = np.nonzero(s["depth"]); i = self.rng.choice(len(v), min(350, len(v)), False); t, R = s["at"]; T.append(t); N.append(np.full(len(i), n)); D.append(self.rays("head", v[i], u[i]) @ R.T); S.append(s["depth"][v[i], u[i]])
        T = np.stack(T); N, D, S = map(np.concatenate, (N, D, S)); start = self.k.pose(); self.imagine(); self.k.cables.place(self.sim); lens = self.m.camera("head").bodyid[0]; door = np.r_[self.m.geom_group == 1, False]
        def shoot(p, on, groups):
            o, R = self.frame(p); d, g = np.empty(len(on)), np.empty(len(on), np.int32); W = D[on] @ R.T
            for n, c in enumerate(T @ R.T + o): j = np.flatnonzero(N[on] == n); a, b = np.empty(len(j)), np.empty(len(j), np.int32); mujoco.mj_multiRay(self.m, self.sim, c, W[j].ravel(), groups, 1, lens, b, a, None, len(j), 20.0); d[j], g[j] = a, b
            return S[on] - d, g
        def cast(p):
            r, g = shoot(p, np.arange(len(S)), VISIBLE); at_door = door[g]; on = np.flatnonzero(at_door)      # a door may be shut or open: take whichever fits
            if len(on): r2, g2 = shoot(p, on, HOUSE); better = np.abs(r2) < np.abs(r[on]); r[on[better]], g[on[better]] = r2[better], g2[better]
            return r, g, at_door
        g = cast(start)[1]; own = (g >= 0) & self.mine[self.m.geom_bodyid[g]]; N, D, S = N[~own], D[~own], S[~own]; self.sim.qpos[2] = -50; mujoco.mj_kinematics(self.m, self.sim); self.k.cables.place(self.sim)      # drop the pixels that show its own arms, then leave only the house to hit
        trust = len(S)*np.diag((.0002, .0002, .0004)); best = 0, None      # where the images leave a direction open, keep to the wheels
        for shift in ((0, 0, 0), (0, .15, 0), (0, -.15, 0), (.15, 0, 0), (-.15, 0, 0)):      # the wheels may have slipped further than one fit can pull back
            pose = settle(cast, start + shift, S, trust); r, g, at_door = cast(pose); good = (g >= 0) & (np.abs(r) < .03); fit = good.sum()/max((good | ~at_door).sum(), .3*len(S)); move = pose - start
            if fit > best[0] and np.hypot(*move[:2]) < .3 and abs(move[2]) < .2: best = fit, pose
            if best[0] > .98: break      # wrong places have scored up to .978, right ones .984 and more
        return best[1] if best[0] >= .7 else None

    # ---- moving ----
    def clash(self, joints=None, step=(0, 0, 0)):
        """What the robot, with its joints there, would touch: the mapped house or itself. Empty when nothing. Doors and drawers move, so they do not count."""
        self.imagine(joints, step); m = self.m; mujoco.mj_collision(m, self.sim); c = self.sim.contact; b = m.geom_bodyid[c.geom]; bad = self.mine[b].any(1) & (self.mine | self.fixed)[b].all(1) & (c.geom != self.floor).all(1) & (c.dist < -TOUCH)
        if not bad.any(): return ""
        n = bad.argmax(); part, other = (m.body(i).name if self.mine[i] else "the house" for i in sorted(b[n], key=lambda i: not self.mine[i])); x, y, z = c.pos[n]
        return f"{part} would touch {other} at x {x:.2f}, y {y:.2f}, z {z:.2f}"

    def path(self, q0, q1, step=(0, 0, 0)):
        """The first clash on the way between two sets of joint positions."""
        return first(self.clash(q0 + (q1 - q0)*t, step) for t in np.linspace(1, 0, 15))

    def go(self, *stops, speed=1.0):
        """Smooth, coordinated move through sets of joint positions at a share of the mode's speed. An arm that meets something stops there."""
        k = self.k; Q = np.array([k.goal, *stops]); on = np.ptp(Q, axis=0) > 1e-6; arm = on & (np.arange(18) < 14); step = np.diff(Q, axis=0); top = k.vmax*np.clip(speed, .1, 1)*.6; top[14] = k.vlift*.8; when = np.r_[0, np.cumsum(np.abs(step/top).max(1))]
        def move():      # which joints are its own is settled above, before another move can shift them
            behind = 0; n = int(np.ceil(max(.3, 1.5*when[-1])/TICK))
            for t in np.r_[np.arange(1, n + 1)/n, np.ones(6)] if on.any() else ():
                at = when[-1]*t*t*(3 - 2*t); k.goal[on] = [np.interp(at, when, q) for q in Q.T[on]]; yield
                q = self.env.d.qpos[k.q]; behind = behind + 1 if arm.any() and np.abs(k.ref - q)[arm].max() > BUMP else 0
                if behind > 2: k.goal[on] = k.ref[on] = q[on]; k.dref[on] = 0; return "met something and stopped"
        return move()

    def line(self, side, p, R):
        """Joint positions that take a hand straight to a pose in the carriage frame, or None if the arm cannot follow the line."""
        k = self.k; i = 7*SIDES.index(side); p0, R0 = k.tcp(side, "carriage"); a, b, turn = scene.quat(R0), scene.quat(R), np.zeros(3); mujoco.mju_subQuat(turn, b, a); n = int(np.ceil(max(np.linalg.norm(p - p0)/.02, np.linalg.norm(turn)/.1, 1))); stops = [k.goal]
        for t in np.arange(1, n + 1)/n:
            w, Rt, q = a.copy(), np.zeros(9), stops[-1].copy(); mujoco.mju_quatIntegrate(w, turn, t); mujoco.mju_quat2Mat(Rt, w); arm = k.solve(side, p0 + (p - p0)*t, Rt.reshape(3, 3), q[i:i+7])
            if arm is None or np.abs(arm - q[i:i+7]).max() > .5: return None      # a jump means the elbow would have to flip on the way
            q[i:i+7] = arm; stops.append(q)
        return stops[1:]

    def reach(self, side, point, pitch, heading, roll, arc):
        """Joint positions that take a hand to a world point, straight unless an arc is allowed. Returns (stops or None, why not)."""
        k = self.k; i = 7*SIDES.index(side); o, Rc = k.world(k.carriage); p = Rc.T @ (np.asarray(point) - o); why = "out of reach"
        ways = [Rc.T @ grasp_frame(pitch, heading, r) for r in (roll, roll - np.copysign(np.pi, roll))[:1 + (abs(np.sin(roll)) > .5)]]      # turned on its side, the hand works either way up
        found = [(arm, R) for R in ways if (arm := k.solve(side, p, R)) is not None]
        for arm, R in sorted(found, key=lambda f: np.abs(f[0] - k.goal[i:i+7]).max()):
            q = k.goal.copy(); q[i:i+7] = arm; stops = [q] if arc else self.line(side, p, R)
            if stops is None: why = "in reach, but not in a straight line from here; go by way of another point, or set arc=true if there is nothing loose nearby to knock over"; continue
            hit = self.path(k.goal, q) if arc else first(map(self.clash, stops))
            if not hit: return stops, ""
            why = f"on the way {hit}; go round by way of another point"
        return None, why + self.advise(side, p, ways)

    def swing(self, side, x, y, angle):
        """Joint positions that carry a hand round an upright axis, as with a door on its hinge. The wrist turns as the arm needs, trying other ways out of a dead end."""
        k = self.k; i = 7*SIDES.index(side); o, Rc = k.world(k.carriage); p0, R0 = k.tcp(side); axis = np.array([x, y, p0[2]]); ws = np.linspace(0, angle, int(np.ceil(abs(angle)/.05)) + 1); best, seen = [], set()
        trail = [(0, 0, k.goal.copy(), [])]      # step, wrist turn in twentieths of a rad, joints, joints on the way
        while trail and len(best) < len(ws) - 1:
            n, turn, q, way = trail.pop(); best = max(best, way, key=len)
            if n + 1 == len(ws) or (n, turn) in seen: continue
            seen.add((n, turn)); p = Rc.T @ (axis + kin.rot("z", ws[n + 1]) @ (p0 - axis) - o)
            for g in sorted(range(turn - 2, turn + 3), key=lambda g: -abs(g/20 - ws[n + 1]/2)):      # the last one pushed is tried first
                arm = k.solve(side, p, Rc.T @ kin.rot("z", g/20) @ R0, q[i:i+7])
                if arm is None or np.abs(arm - q[i:i+7]).max() > .35: continue
                new = q.copy(); new[i:i+7] = arm
                if not self.clash(new): trail.append((n + 1, g, new, [*way, new]))
        return best, "" if len(best) == len(ws) - 1 else f"only the first {abs(ws[len(best)]):.2f} rad are possible from here"

    def advise(self, side, p, ways):
        """The smallest change of lift height and base position from which a hand could swing to a pose."""
        k = self.k; i = 7*SIDES.index(side); now = k.goal[14]; turn = kin.rot("z", k.goal[15]); x, y, a = k.pose(); c, n = np.cos(a), np.sin(a)
        for dx, dy, z in sorted(((dx, dy, z) for dx in STEPS for dy in STEPS for z in (now, *np.arange(0, .53, .13))), key=lambda t: np.hypot(*t[:2]) + .5*abs(t[2] - now)):
            for R in ways:
                arm = k.solve(side, p - turn.T @ (dx, dy, z - now), R); q0 = k.goal.copy(); q0[14] = z; q = q0.copy()
                if arm is None: continue
                q[i:i+7] = arm
                if self.path(q0, q, (dx, dy, 0)): continue
                return ". From here an arc would do it" if (dx, dy, z) == (0, 0, now) else f". It would be in reach with the lift at {z:.2f} and the base at x {x + c*dx - n*dy:.2f}, y {y + n*dx + c*dy:.2f}"
        return ". No lift height or base position within 0.5 m helps; try another pitch or heading"

    def grip(self, side, opening, force):
        """Set the fingers going and wait until they are still."""
        i = SIDES.index(side); self.held[i] = False; self.k.gripper(side, opening, force); v = self.k.jv[i]
        for n in range(75):
            yield
            if n > 8 and np.abs(self.env.d.qvel[v]).max() < .002: break
        g = self.k.gap(side)
        if g < opening + .003: return
        self.held[i] = True; on = PARTS[side]
        if not self.busy(side): self.k.goal[on] = self.env.d.qpos[self.k.q[on]]      # something fixed, like a door handle, pulls the hand to itself: settle there
        return f"holding something {1000*g:.0f} mm wide"

    def push(self, torques, seconds):
        self.k.torques(torques)
        try:
            for _ in range(round(seconds/TICK)): yield
        finally: self.k.release()

    def home(self):
        """Raise the lift if it is low, bring the arms in, then settle at the ready height when that is clear. Gently, if a hand is full."""
        q = self.k.goal.copy(); q[14] = max(q[14], HOME[14]); v = .4 if any(self.held) else 1; hit = yield from self.go(q, speed=v); q = np.r_[HOME[:14], q[14:]]; hit = hit or (yield from self.go(q, speed=v))
        if not hit and not self.path(q, HOME): hit = yield from self.go(HOME, speed=v)
        return hit

    def roll(self, twist, seconds):
        self.k.drive(twist)
        for _ in range(round(seconds/TICK)): yield
        yield from self.halt()

    def halt(self):
        self.k.drive((0, 0, 0))
        for _ in range(25): yield

    def track(self, x, y, h):
        """The first clash on a straight drive to a floor position. The base turns as it rolls, so the corners swing out."""
        e = self.k.offset((x, y, h)); n = np.hypot(*e[:2]); v = .8*self.k.vbase; end = max(n/v, abs(e[2])/TURN)
        if self.clash(): return ""      # already against something: let it get away
        return first(self.clash(step=(*e[:2]*min(1, t*v/max(n, 1e-9)), np.clip(e[2], -TURN*t, TURN*t))) for t in np.linspace(0, end, int(end/.06) + 2)[1:])

    def drive_to(self, x, y, h):
        """Roll the base in a straight line to a floor position."""
        k = self.k; best, stuck = np.inf, 0
        for _ in range(1000):
            e = k.offset((x, y, h)); n = np.hypot(*e[:2]); far, off = n > .008, abs(e[2]) > .015; left = n + .3*abs(e[2]); stuck = 0 if left < best - .002 else stuck + 1; best = min(best, left)
            if not (far or off) or stuck > 80: break      # no closer for 1.6 s: something is in the way
            v, w = np.clip(2*n, CRAWL*far, .8*k.vbase), np.clip(2.5*abs(e[2]), CRAWL*2*off, TURN); k.drive([*(e[:2]*v/max(n, 1e-9)), np.copysign(w, e[2])]); yield
        yield from self.halt(); return "done" if np.hypot(*k.offset((x, y, h))[:2]) < .03 else "did not get there; something may be in the way. The wheels may have slipped, so locate before anything else"
