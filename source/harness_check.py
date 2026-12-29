"""Checks the wiring against the metal and the joints, and writes the cable cutting list.

1. Every cable at joint zero: how deep, if at all, its centre line comes closer to another part than its own radius.
2. Every joint loop over the full joint range: length needed, and tightest bend.
3. The cable chain over the full lift travel.
"""
import csv, json, math, sys
import numpy as np
import trimesh
import build as b, harness as h, kinematics as k, robot as rb
from dsl import BEND, bends, curve
from fasteners import inside

ALLOW = .8            # mm a soft cable may press into a neighbour before it counts
END = 12.0            # mm of each end left out: that is the plug, clamp or splice


def limits(joint):
    if joint[0] == "j" and joint[1:].isdigit(): return np.degrees(k.LIMITS[int(joint[1:]) - 1])
    return rb.RANGE[joint]


def clashes():
    W = b.pose({"lift": rb.TRAVEL}); solid = []; cables = []
    for i in b.instances():
        if i[1].endswith("_R"): continue
        p = i[0]; V, T = b.load(p.id); V = b.placed(V, W, i)
        if p.id.startswith(("W-", "CH-")): cables += [] if "CLAMP" in p.id else [(i, op) for op in p.ops]
        else: solid.append((p.id, i[1], V, T, V.min(0), V.max(0)))
    out = {}
    for (p, f, R, t, mir), op in cables:
        path, r = op.data; C = curve(path, bend=BEND*r); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; C = C[(s > END) & (s < s[-1] - END)]
        if not len(C): continue
        Rw, tw = W[f]; C = (C @ R.T + t) @ Rw.T + tw
        for pid, link, V, T, lo, hi in solid:
            near = np.all((C > lo - r) & (C < hi + r), 1)
            if not near.any(): continue
            Q = C[near]; _, d, _ = trimesh.proximity.closest_point_naive(trimesh.Trimesh(V, T, process=False), Q) if len(T) < 400 else closest(V, T, Q)
            d = np.where(inside(Q, V, T), -d, d); n = d.argmin(); deep = r - d[n]
            key = (p.id, pid)
            if deep > ALLOW and deep > out.get(key, (0,))[0]: out[key] = (round(float(deep), 1), f, link, Q[n].round(0).tolist())
    return sorted(((v[0], *a, *v[1:]) for a, v in out.items()), reverse=True)


def closest(V, T, Q):
    tree = trimesh.proximity.ProximityQuery(trimesh.Trimesh(V, T, process=False)); return tree.on_surface(Q)


def length(name):
    if name in h.LOOPS: return h.loop_length(name, *limits(name))[0]
    if name == "lift": return h.chain_path()[1]
    C = curve(h.RUNS[name][2], bend=BEND*h.RUNS[name][1]); return float(np.linalg.norm(np.diff(C, axis=0), axis=1).sum())


def loops():
    rows = []
    for j in h.LOOPS:
        L, wide = h.loop_length(j, *limits(j)); rows.append(dict(joint=j, range_deg=[round(float(v)) for v in limits(j)], cut_length_mm=round(L), widest_wrap_deg=round(float(wide)), bend_radius_mm=h.LOOPS[j][5], bundle_mm=2*h.LOOPS[j][8]))
    return rows


def cut_list():
    rows = []
    for c, (a, z, wire, fuse, plug, via) in h.CIRCUITS.items():
        L = sum(length(v) for v in via); rows.append([c, a, z, wire, fuse, plug, " > ".join(via), round(L), int(math.ceil((L*1.05 + 100)/50)*50)])
    with open("../reference/harness.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["circuit", "from", "to", "conductors", "fuse", "connector", "route", "route length mm", "cut length mm"]); w.writerows(rows)
    return rows


if __name__ == "__main__":
    b.build(); C = clashes(); L = loops(); rows = cut_list()
    tight = {n: round(float(bends(curve(p, bend=BEND*r)).min()/r), 1) for n, (_, r, p, _) in h.RUNS.items()}; print('tightest bend, in bundle radii:', min(tight.items(), key=lambda x: x[1]))
    for c in C: print(*c)
    print(len(C), "clashes"); [print(l) for l in L]
    ends = [h.chain_path(z)[0] for z in (0, 260, 520)]; print("chain lowest point", [round(min(p[2] for p in e)) for e in ends], "mm; length", round(h.chain_path()[1]))
    for r in rows: print(r[0], r[7], r[8])
    json.dump(dict(clashes=C, loops=L), open("../analysis/harness.json", "w"), indent=1)
