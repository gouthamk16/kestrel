"""Moves the wiring with the robot: the loops round each joint and the cable chain on the lift.

The loops are drawn, not simulated: they have no weight or contact here. Each is a row of capsules on moving bodies,
placed on the circle the real loop follows, so what you see is where the cable has to be at that joint angle.
"""
import math, os, sys
import mujoco
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source"))
import build as b, harness

LINKS = 12                                    # capsules per joint loop
CHAIN_LINKS = 18


def loops():
    """(name, joint in the simulator, parent link, mirrored, loop) for every joint loop on the robot."""
    out = []
    for joint, loop in harness.LOOPS.items():
        if joint[0] == "j" and joint[1:].isdigit():
            out += [(f"{joint}_{s}", f"{side}_{joint}", f"{loop[0]}_{s}", s == "R", loop) for s, side in (("L", "left"), ("R", "right"))]
        else:
            out.append((joint, joint, loop[0], False, loop))
    return out


def capsules():
    """(body name, radius, half length, colour) of every capsule, for make_robot.py."""
    from harness_check import limits
    out = []
    for name, joint, _, _, loop in loops():
        wide = harness.loop_length(joint.split("_", 1)[1] if joint[:4] in ("left", "righ") else joint, *limits(joint.split("_", 1)[1] if joint[:4] in ("left", "righ") else joint))[1]
        out += [(f"cable_{name}_{i}", loop[8]/1000, loop[5]*math.radians(wide)/LINKS/2000, "loop") for i in range(LINKS)]
    reach = harness.chain_path()[1]
    return out + [(f"cable_chain_{i}", .0125, reach/CHAIN_LINKS/2000, "chain") for i in range(CHAIN_LINKS)]


def resample(path, n):
    P = np.array(path, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, s[-1], n + 1)
    return np.column_stack([np.interp(t, s, P[:, i]) for i in range(3)])


class Cables:
    def __init__(self, m):
        L = loops(); self.m = m
        self.parent = np.array([m.body(l[2]).id for l in L]); self.joint = np.array([m.joint(l[1]).qposadr[0] for l in L])
        ax, zero = (np.array([l[4][i] for l in L], float) for i in (2, 3)); self.u, self.v = zero, np.cross(ax, zero)
        self.centre = np.array([l[4][1] for l in L], float) + ax*np.array([[l[4][4]] for l in L]); self.r = np.array([l[4][5] for l in L], float)
        self.start, self.end = (np.radians([l[4][i] for l in L]) for i in (6, 7)); self.flip = np.where([[l[3]] for l in L], [[1, -1, 1]], [[1, 1, 1]])
        self.ids = np.array([m.body(f"cable_{l[0]}_{i}").mocapid[0] for l in L for i in range(LINKS)])
        self.chain = np.array([m.body(f"cable_chain_{i}").mocapid[0] for i in range(CHAIN_LINKS)]); self.torso, self.lift = m.body("torso").id, m.joint("lift").qposadr[0]
        self.bodies = np.flatnonzero(np.isin(m.body_mocapid, np.r_[self.ids, self.chain]))
        lifts = np.linspace(0, 520, 53); self.lifts, self.shapes = lifts, np.array([resample(harness.chain_path(z)[0], CHAIN_LINKS) for z in lifts])/1000

    def update(self, d):
        """Place every capsule for the present joint angles."""
        q = d.qpos[self.joint]; t = np.linspace(0, 1, LINKS + 1); a = self.start[:, None] + (self.end + q - self.start)[:, None]*t
        p = self.centre[:, None] + self.r[:, None, None]*(np.cos(a)[..., None]*self.u[:, None] + np.sin(a)[..., None]*self.v[:, None]); p = p*self.flip[:, None]/1000
        p = d.xpos[self.parent][:, None] + np.einsum("lij,lnj->lni", d.xmat[self.parent].reshape(-1, 3, 3), p)
        self._place(d, self.ids, p[:, :-1].reshape(-1, 3), p[:, 1:].reshape(-1, 3))
        s = self.shapes[int(round(np.clip(d.qpos[self.lift], 0, .52)*100))] @ d.xmat[self.torso].reshape(3, 3).T + d.xpos[self.torso]
        self._place(d, self.chain, s[:-1], s[1:])

    def place(self, d):
        """Update, and make the capsules' poses current too."""
        self.update(d); mujoco.mj_kinematics(self.m, d)

    @staticmethod
    def _place(d, ids, a, c):
        """Centre each capsule between a and c with its long axis, z, along the line."""
        w = c - a; w = w/np.maximum(np.linalg.norm(w, axis=1), 1e-9)[:, None]; w = np.where(w[:, 2:] < -.999999, [[1e-3, 0, -1]], w)
        quat = np.column_stack([1 + w[:, 2], -w[:, 1], w[:, 0], np.zeros(len(w))])           # shortest turn from z to w
        d.mocap_pos[ids] = (a + c)/2; d.mocap_quat[ids] = quat/np.linalg.norm(quat, axis=1)[:, None]
