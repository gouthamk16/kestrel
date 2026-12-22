"""Shoulder orientation study: how much of the two-hand work volume both arms can really use."""
import itertools, json
from multiprocessing import Pool
import numpy as np
from kinematics import *

rng = np.random.default_rng(0)
SW = np.linspace(-np.pi, np.pi, 36, endpoint=False)

def tool(fwd, roll=0.0):
    z = -np.asarray(fwd, float) / np.linalg.norm(fwd)
    y = np.cross(z, [1, 0, 0]) if abs(z[0]) < 0.9 else np.cross(z, [0, 0, 1.0]); y /= np.linalg.norm(y)
    R = np.stack([np.cross(y, z), y, z], -1)
    return R @ rot("z", roll)

DIRS = [(0,0,-1),(1,0,0),(1,0,-1),(0,-1,0),(.7,-.7,0),(0,-.7,-.7)]
TOOLS = [tool(d, r) for d in DIRS for r in (0, np.pi/2)]
PTS = np.array(list(itertools.product(np.linspace(.25,.65,5), np.linspace(-.30,.30,7), np.linspace(-.5,.2,6))))

def score(args):
    sweep, droop = np.radians(args)
    Rs = shoulder_rot(sweep, droop)
    ok = np.zeros((len(PTS), len(TOOLS))); man = []
    for i, p in enumerate(PTS):
        for j, R in enumerate(TOOLS):
            q, m = ik(p, R, Rs, SW)
            if m.any():
                ok[i, j] = 1
                c = q[m][rng.integers(m.sum(), size=min(6, m.sum()))]
                s = [np.linalg.svd(jacobian(k, Rs) * np.array([[1]]*3+[[.25]]*3), compute_uv=False) for k in c]
                man.append(max(v[-1] / v[0] for v in s))
    mir = [int(np.argmin(np.linalg.norm(PTS - p * [1,-1,1], axis=1))) for p in PTS]
    both = ok * ok[mir]
    return dict(sweep=args[0], droop=args[1], single=ok.mean(), both=both.mean(), iso=float(np.mean(man)))

if __name__ == "__main__":
    # self-check: IK must reproduce FK
    Rs = shoulder_rot(.2, .3); worst = 0; found = 0
    for _ in range(300):
        q = rng.uniform(LIMITS[:,0]*.95, LIMITS[:,1]*.95); p, R, *_ = fk(q, Rs)
        s, m = ik(p, R, Rs, np.linspace(-np.pi, np.pi, 24)); found += m.any()
        if len(s):
            pp, RR, *_ = fk(s, Rs)
            worst = max(worst, np.abs(pp-p).max(), np.abs(RR-R).max())
        J = jacobian(q, Rs); h = 1e-6
        num = np.array([(fk(q+h*np.eye(7)[k], Rs)[0]-p)/h for k in range(7)]).T
        assert np.abs(num - J[:3]).max() < 1e-4
    print("IK/FK worst error", worst, "solved", found, "/300")
    with Pool(14) as P:
        res = P.map(score, itertools.product((0,10,20,30), (-20,-10,0,10,20,30)))
    for r in sorted(res, key=lambda r: -r["both"]): print({k: round(v,3) for k,v in r.items()})
    json.dump(res, open("../analysis/shoulder_study.json","w"), indent=1)
