"""Kestrel's real-time controller: turns joint, hand, base or torque commands into motor torques inside the design limits."""
import json, math, os, sys
import mujoco
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, os.path.join(ROOT, "source"))
import kinematics as kin, performance as pf, robot as rb
from cables import Cables

SIDES = ("left", "right")
ARMS = [f"{s}_j{i}" for s in SIDES for i in range(1, 8)]
BODY = ARMS + ["lift", "waist", "head_pan", "head_tilt"]            # joints under position control, SI units
MOTORS = ARMS + ["left_jaw", "right_jaw", "lift", "waist", "head_pan", "head_tilt"] + [f"drive_{i}" for i in range(4)] + [f"steer_{i}" for i in range(4)]
READY = np.radians([*rb.READY]*2 + [0, 0, 0, 25]); READY[14] = .26
REST = [("RS05", 100)]*2 + [("RS06", 1/.0191), ("RS04", 1), ("RS05", 1), ("RS05", 1)] + [("RS06", 1)]*4 + [("RS02", 1)]*4      # motor and ratio: jaws, lift, waist, head, drive, steer
PEAK = np.r_[pf.PEAK, pf.PEAK, [pf.MOTOR[n][1]*r for n, r in REST]]
W0 = np.r_[pf.W0, pf.W0, [pf.MOTOR[n][2]*pf.RPM/r for n, r in REST]]
CAP = np.r_[pf.limit("work"), pf.limit("work"), 140, 140, 420, .8*PEAK[17:]]      # belts inside working tension, motors at 80 % of peak
MODES = {n: (v["tcp_mps"], v["base_mps"], v["lift_mps"]) for n, v in json.load(open(os.path.join(ROOT, "control", "kestrel_control.json"), encoding="utf-8"))["modes"].items() if n in ("teach", "shared", "work", "fast")}
SPEED = np.array([3, 3, 4, 4, 6, 6, 6]*2 + [.6, 1.5, 4, 4.0])       # reference rate limits at 1 m/s hand speed; scaled by mode
WN = np.array([22, 22, 26, 26, 34, 34, 34]*2 + [14, 14, 24, 24.0])  # tracking stiffness, rad/s
TRAIL, WHEEL = rb.TRAIL/1e3, rb.WHEEL_R/1e3
STEER_MAX = 25.0                                                     # rad/s: 240 rpm, inside the 250 to 300 rpm the casters' slip rings are rated for
MIRROR = pf.b.M
OPEN = .09                                                           # widest jaw opening, m
RETRACT = np.linspace(-np.pi, np.pi, 73)


class Kestrel:
    def __init__(self, m, d):
        self.m, self.d = m, d
        jid = [m.joint(n).id for n in BODY]; self.q, self.v = m.jnt_qposadr[jid], m.jnt_dofadr[jid]; self.lo, self.hi = m.jnt_range[jid].T
        jaw = [m.joint(f"{s}_jaw_{x}").id for s in SIDES for x in "ab"]; self.jq, self.jv = m.jnt_qposadr[jaw].reshape(2, 2), m.jnt_dofadr[jaw].reshape(2, 2)
        c = [m.joint(f"{n}_{i}").id for n in ("steer", "drive") for i in range(4)]; self.sq, self.sv, self.dv = m.jnt_qposadr[c[:4]], m.jnt_dofadr[c[:4]], m.jnt_dofadr[c[4:]]
        self.act = np.array([m.actuator(n).id for n in MOTORS]); self.base, self.carriage = m.body("base").id, m.body("carriage").id
        self.corners = m.body_pos[[m.body(f"steer{i}").id for i in range(4)], :2]; self.M = np.zeros((m.nv, m.nv)); self.rz = m.jnt_dofadr[m.joint("root").id] + 5; self.spring = m.actuator("lift_spring").biasprm[0]; self.cables, self.beat = Cables(m), 0; self.set_mode("shared"); self.reset()

    def set_mode(self, mode): self.mode = mode; self.vhand, self.vbase, self.vlift = MODES[mode]; self.vmax = SPEED*np.clip(self.vhand, .25, 4); self.vmax[14] = self.vlift

    def reset(self, q=READY):
        self.d.qpos[self.q] = q; self.d.qpos[self.jq] = OPEN/2; self.goal = np.array(q, float); self.ref = self.goal.copy(); self.dref, self.lag = np.zeros(18), np.zeros(18)
        self.open, self.grip = np.full(2, OPEN), np.full(2, 40.0); self.twist, self.tref, self.stiff = np.zeros(3), np.zeros(3), np.ones(2); self.torque = {}; self.hold = self.track = None

    # ---- commands ----
    def joints(self, values):
        """{joint name: target}, rad or m."""
        self.goal = self.within(values)

    def within(self, values):
        """The present targets with some changed, kept inside the joint limits."""
        q = self.goal.copy()
        for n, v in values.items(): i = BODY.index(n); q[i] = np.clip(v, self.lo[i] + (.05 if i < 14 else 0), self.hi[i] - (.05 if i < 14 else 0))
        return q

    def solve(self, side, pos, R, near=None):
        """Arm joints for a hand pose in the carriage frame, or None if it is out of reach. Picks the solution closest to `near`."""
        k = SIDES.index(side); near = self.goal[7*k:7*k+7] if near is None else near
        if k: pos, R = MIRROR @ pos, MIRROR @ R @ MIRROR
        q, ok = kin.ik(np.asarray(pos, float), np.asarray(R, float), kin.RS, RETRACT)
        if len(q): ok &= np.all((q > kin.LIMITS[:, 0] + .05) & (q < kin.LIMITS[:, 1] - .05), 1)
        return q[ok][np.abs(q[ok] - near).max(1).argmin()] if ok.any() else None

    def hand(self, side, pos, R):
        """Hand pose target in the carriage frame. Returns False, and holds, when it is out of reach."""
        q = self.solve(side, pos, R)
        if q is None: return False
        k = SIDES.index(side); self.goal[7*k:7*k+7] = q; return True

    def gripper(self, side, opening, force=40.0): k = SIDES.index(side); self.open[k], self.grip[k] = np.clip(opening, 0, OPEN), np.clip(force, 5, 140)

    def drive(self, twist): self.twist = np.clip(np.asarray(twist, float), [-self.vbase]*2 + [-2.5], [self.vbase]*2 + [2.5]); self.hold = None

    def torques(self, values):
        """{motor name: N m or N}. These motors ignore position targets until release()."""
        for n, v in values.items(): self.torque[MOTORS.index(n)] = float(v)

    def release(self): self.torque = {}; self.goal = self.d.qpos[self.q].copy(); self.ref = self.goal.copy(); self.dref[:] = 0

    # ---- state ----
    def speeds(self): v = self.d.qvel; return np.concatenate([v[self.v[:14]], v[self.jv].mean(1), v[self.v[14:]], v[self.dv], v[self.sv]])

    def gap(self, side): return self.d.qpos[self.jq[SIDES.index(side)]].sum()      # between the finger pads

    def world(self, body):
        """Place and rotation of a robot body, going by where the base believes it is."""
        p, R = self.d.xpos[body].copy(), self.d.xmat[body].reshape(3, 3).copy()
        if self.track is None: return p, R
        o, Rb, A = self.d.xpos[self.base], self.d.xmat[self.base].reshape(3, 3), kin.rot("z", self.track[2])
        return A @ Rb.T @ (p - o) + (*self.track[:2], 0), A @ Rb.T @ R

    def tcp(self, side, frame="world"):
        s = self.d.site(f"tcp_{side[0].upper()}"); Rc = self.d.xmat[self.carriage].reshape(3, 3); p, R = Rc.T @ (s.xpos - self.d.xpos[self.carriage]), Rc.T @ s.xmat.reshape(3, 3)
        if frame == "carriage": return p, R
        o, A = self.world(self.carriage); return o + A @ p, A @ R

    def dead_reckon(self, start, rng):
        """From now on know the base's place only from wheel and gyro readings, with the errors real ones have. The cameras correct the drift."""
        self.track, self.hold = np.array(start, float), None; self.skew = 1 + rng.normal(0, .01), 1 + rng.normal(0, .003), rng.normal(0, 5e-4)      # ASSUMED: wheel size 1 %, gyro scale 0.3 % and bias 0.03 deg/s

    def _reckon(self, dt):
        roll, turn = self.d.qvel[self.dv]*WHEEL, self.d.qvel[self.sv]
        if max(np.abs(roll).max(), np.abs(turn).max()*TRAIL) < .002: return      # standing still: do not integrate the gyro's bias
        w = self.d.qvel[self.rz]*self.skew[1] + self.skew[2]; phi = self.d.qpos[self.sq]; c, s = np.cos(phi), np.sin(phi); side = TRAIL*(turn + w)
        vx, vy = self.skew[0]*np.mean(roll*c - side*s), self.skew[0]*np.mean(roll*s + side*c); a = self.track[2] + w*dt/2
        self.track += dt*np.array([vx*np.cos(a) - vy*np.sin(a), vx*np.sin(a) + vy*np.cos(a), w])

    def pose(self):
        """Base x, y and heading: dead reckoning if that was switched on, else the simulator's own."""
        if self.track is not None: return self.track.copy()
        R = self.d.xmat[self.base].reshape(3, 3)
        return np.array([*self.d.xpos[self.base][:2], np.arctan2(R[1, 0], R[0, 0])])

    def offset(self, spot):
        """A floor pose (x, y, heading) as seen from the base."""
        p = self.pose(); e = np.asarray(spot, float) - p; c, s = np.cos(p[2]), np.sin(p[2]); e[:2] = c*e[0] + s*e[1], c*e[1] - s*e[0]; e[2] = math.remainder(e[2], 2*np.pi); return e

    def gravity(self): g = self.d.qfrc_bias[self.v] - self.d.qfrc_gravcomp[self.v]; g[14] -= self.spring; return g

    def load(self, side):
        """Force on a hand in world axes, N, felt as motor torque beyond what gravity and the arm's own motion explain."""
        i = 7*SIDES.index(side); j = np.zeros((6, self.m.nv)); mujoco.mj_jacSite(self.m, self.d, j[:3], j[3:], self.m.site(f"tcp_{side[0].upper()}").id); own = self.gravity() + self.M[self.v] @ self.d.qacc
        return np.linalg.lstsq(j[:, self.v[i:i+7]].T, own[i:i+7] - self.tau[i:i+7], rcond=None)[0][:3]

    # ---- 500 Hz loop ----
    def _track(self, dt):
        vmax = self.vmax; amax = vmax*8
        want = np.clip((self.goal - self.ref)*10, -vmax, vmax); self.dref += np.clip(want - self.dref, -amax*dt, amax*dt); self.ref += self.dref*dt
        wn = WN*np.concatenate([np.repeat(.4 + .6*self.stiff, 7), np.ones(4)])
        e = self.ref - self.d.qpos[self.q]
        self.lag = np.clip(self.lag + .2*wn**3*e*dt, -.03*wn**2, .03*wn**2)*(np.abs(self.dref) < .2*vmax)      # integral for friction and payload, only near rest
        acc = wn**2*e + self.lag + 2*wn*(self.dref - self.d.qvel[self.v])
        mujoco.mj_fullM(self.m, self.d, self.M); return self.M[np.ix_(self.v, self.v)] @ acc + self.gravity()

    def _grip(self):
        a, v = self.d.qpos[self.jq].mean(1), self.d.qvel[self.jv].mean(1); e = self.open/2 - a; return np.clip(np.where(e < 0, self.grip/.001, 5000)*e, -self.grip, self.grip) - 220*v      # full force from 1 mm away, or thin things are barely held

    def _wheels(self, dt):
        """Powered casters: rolling moves the steer axis along the wheel, steering moves it sideways by the trail."""
        lim = np.interp(self.d.qpos[self.q[14]], [0, .26, .52], [2.2, 1.8, 1.6])*dt; want = self.twist
        if self.hold is None and not np.any(want) and np.abs(self.tref).max() < 1e-3: self.hold = self.pose()
        if self.hold is not None:                                      # park: hold the spot against arm reactions
            want = np.clip(4*self.offset(self.hold), -.25, .25)
        step = want - self.tref; n = np.hypot(*step[:2]); step[:2] *= min(1, lim/max(n, 1e-9)); step[2] = np.clip(step[2], -6*dt, 6*dt); self.tref = self.tref + step
        vx, vy, w = self.tref; phi = self.d.qpos[self.sq]; c, s = np.cos(phi), np.sin(phi); v = np.stack([vx - w*self.corners[:, 1], vy + w*self.corners[:, 0]])
        roll, turn = (v[0]*c + v[1]*s)/WHEEL, np.clip((v[1]*c - v[0]*s)/TRAIL - w, -STEER_MAX, STEER_MAX)
        return np.concatenate([4.0*(roll - self.d.qvel[self.dv]), 1.2*(turn - self.d.qvel[self.sv])])

    def update(self):
        """Set the motor torques for the next physics step."""
        dt = self.m.opt.timestep
        self.beat += 1
        if self.beat % 15 == 1: self.cables.update(self.d)          # about 30 times a second: this only moves pictures
        if self.track is not None: self._reckon(dt)
        body = self._track(dt); tau = np.concatenate([body[:14], self._grip(), body[14:], self._wheels(dt)])
        for i, v in self.torque.items(): tau[i] = v
        w = self.speeds(); fade = 1.5*PEAK*np.clip(1 - np.abs(w)/W0, 0, None); cap = np.where(tau*w > 0, np.minimum(CAP, fade), CAP)      # motors lose drive torque with speed, not braking torque
        self.tau = np.clip(tau, -cap, cap); self.d.ctrl[self.act] = self.tau
