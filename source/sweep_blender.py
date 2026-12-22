"""Joint-range collision sweep. Run: blender -b --factory-startup --python sweep_blender.py -- <job> <npz> <out>"""
import json, os, sys
import numpy as np
from mathutils.bvhtree import BVHTree
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robot as rb
from build import pose
job, npz, out = sys.argv[sys.argv.index("--")+1:]
D = np.load(npz, allow_pickle=True)["data"].item()
MESH = D["mesh"]

def tree(names, W):
    V, T, k = [], [], 0
    for n in names:
        if n not in MESH: continue
        v, t = MESH[n]; V.append(v@W[n][0].T+W[n][1]); T.append(t+k); k += len(v)
    return BVHTree.FromPolygons(np.vstack(V).tolist(), np.vstack(T).tolist())
def hit(A, B, q):
    W = pose({k: (v if k == "lift" or "jaw" in k else np.radians(v)) for k, v in q.items()})
    return len(tree(A, W).overlap(tree(B, W))) > 0

L = lambda *n: [f"{x}_L" for x in n]
FORE, HAND = L("arm4", "arm5"), L("arm7", "jawL", "jawR")
r = {}
rng = lambda a, b, s: list(np.arange(a, b+.1, s).tolist())
if job == "j1":
    r["j1"] = [(a, hit(L("arm1"), ["carriage", "torso", *L("shoulder")], {"left_j1": a, "lift": 520})) for a in rng(-180, 180, 7.5)]
    r["j2"] = [(a, hit(L("arm2", "arm3", "arm4", "arm5"), L("arm1", "shoulder"), {"left_j2": a, "lift": 520})) for a in rng(-60, 190, 2.5)]
    r["j2_j1fwd"] = [(a, hit(L("arm2", "arm3", "arm4"), [*L("arm1", "shoulder"), "carriage"], {"left_j1": 90, "left_j2": a, "lift": 520})) for a in rng(-60, 190, 5)]
if job == "j3":
    r["j3"] = [(a, hit(L("arm3", "arm4"), L("arm1", "arm2"), {"left_j3": a, "left_j4": 90, "lift": 520})) for a in rng(-180, 180, 7.5)]
    r["j4"] = [(a, hit(FORE, L("arm2", "arm3"), {"left_j4": a, "lift": 520})) for a in rng(-20, 150, 2.5)]
if job == "j45":
    r["j45"] = [(a, b, hit(L("arm5", "arm6"), L("arm2", "arm3"), {"left_j4": a, "left_j5": b, "lift": 520})) for a in rng(80, 135, 5) for b in rng(-180, 180, 22.5)]
if job.startswith("j67"):
    r[job] = [(a, b, c, hit(L("arm6")+HAND, L("arm5"), {"left_j6": a, "left_j7": b, "lift": 520, "left_jaw_a": c, "left_jaw_b": c}))
                for a in (rng(-100, 0, 10) if job == "j67a" else rng(10, 100, 10)) for b in rng(-60, 60, 5) for c in (0, 45)]
    if job == "j67a": r["j7"] = [(b, hit(HAND, L("arm6"), {"left_j7": b, "lift": 520})) for b in rng(-80, 80, 2.5)]
if job == "misc":
    ST = [f"steer{i}" for i in range(4)] + [f"wheel{i}" for i in range(4)]
    r["steer"] = [(a, hit(ST, ["base", *(f"mount{i}" for i in range(4))], {f"steer_{i}": a for i in range(4)})) for a in rng(0, 360, 7.5)]
    r["lift"] = [(a, hit(["carriage", *L("shoulder", "arm1")], ["torso", "base"], {"left_j1": 90, "lift": a})) for a in rng(0, 520, 20)]
    r["pan"] = [(a, hit(["pan", "tilt"], ["carriage", "torso"], {"head_pan": a, "lift": z})) for a in rng(-180, 180, 15) for z in (0, 300)]
    r["tilt"] = [(a, hit(["tilt"], ["pan", "carriage"], {"head_tilt": a})) for a in rng(-90, 90, 5)]
    HAND2 = lambda s: [f"{x}_{s}" for x in ("arm3", "arm4", "arm5", "arm6", "arm7", "jawL", "jawR")]
    for n, v in dict(ready=rb.READY, stow=rb.STOW).items():
        Q = {f"{s}_j{i+1}": a for s in ("left", "right") for i, a in enumerate(v)}
        r[n] = [(z, hit(HAND2("L"), ["base", "torso", "carriage", "pan", "tilt", *HAND2("R")], {**Q, "lift": z})) for z in rng(0, 520, 40)]
    r["hang"] = [(z, hit(HAND2("L"), ["base", "torso", "carriage"], {"lift": z})) for z in rng(0, 520, 20)]
    r["waist"] = [(a, hit(["torso"], ["base"], {"waist": a})) for a in rng(-180, 180, 15)]
json.dump(r, open(out, "w"))
