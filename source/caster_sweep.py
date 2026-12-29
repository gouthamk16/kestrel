"""Turns every caster through a full circle and measures the smallest gap between the fork or wheel and the rest of the base."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import trimesh
import build as b, robot as rb

FORK = ("CM-01", "CM-10", "CM-11", "CM-05", "CM-06", "CM-12", "RS06")          # the parts that swing below the deck
STEP = 6                                                                       # deg


def corner(i):
    W = b.pose(); swing, still = [], trimesh.collision.CollisionManager()
    for inst in b.instances():
        p, f = inst[:2]
        if f in (f"steer{i}", f"wheel{i}") and p.id in FORK: swing.append(b.placed(b.load(p.id)[0], W, inst))
        elif f == "base" or f.startswith("mount"):
            V, T = b.load(p.id); still.add_object(f"{p.id}.{f}.{len(still._objs)}", trimesh.Trimesh(b.placed(V, W, inst), T, process=False))
    points = np.vstack(swing); q = np.array([*rb.Q[i], 0]); hull = trimesh.convex.convex_hull
    parts = [hull(V - q) for V in swing]; best = (9e9, None, None)
    for a in range(0, 360, STEP):
        T = np.eye(4); T[:3, :3] = b.axis_rot((0, 0, 1), np.radians(a)); T[:3, 3] = q
        for m in parts:
            d, name = still.min_distance_single(m, T, return_name=True)
            if d < best[0]: best = (d, a, name)
    r = np.hypot(*(points - q)[:, :2].T).max()
    return dict(corner=i, smallest_gap_mm=round(float(best[0]), 1), at_deg=best[1], to=best[2].rsplit(".", 1)[0], swing_radius_mm=round(float(r), 1))


if __name__ == "__main__":
    b.build()
    with ProcessPoolExecutor(4) as ex: out = list(ex.map(corner, range(4)))
    print(*out, sep="\n"); json.dump(out, open("../analysis/caster_sweep.json", "w"), indent=1)
