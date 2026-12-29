"""Interference in the zero pose with the lift fully up: boolean-intersect every pair of placed solids whose boxes overlap."""
import itertools, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import build as b, robot as rb
from dsl import forma

# Pairs that are meant to share volume in the CAD: press fits, meshing teeth, belts on teeth.
FIT = [("BL-", "UA-0"), ("BL-", "FA-05"), ("BL-", "WR-03"), ("BL-LIFT", "TS-"), ("GR-03", "GR-04"), ("TS-10", "TS-0"), ("BL-STEER", "CM-0")]

def code(inst, W, tag):
    p, f, R, t, mir = inst
    Rw, tw = W[f]; A = Rw @ R; T = Rw @ t + tw
    y = -np.arcsin(np.clip(A[2,0], -1, 1))
    if abs(A[2,0]) < .9999: x, z = np.arctan2(A[2,1], A[2,2]), np.arctan2(A[1,0], A[0,0])
    else: x, z = np.arctan2(-A[1,2], A[1,1]), 0.0
    e = np.degrees([x, y, z]); assert np.allclose(b.euler(e), A, atol=1e-6)
    src = forma(p).replace("_t", f"_{tag}t").replace("p = p |", f"{tag} = {tag} |").replace("\np = ", f"\n{tag} = ")
    m = " | mirror(y)" if mir else ""
    return src + f"{tag} = {tag}{m} | rot({e[0]:.6f},{e[1]:.6f},{e[2]:.6f}) | move({T[0]:.5f},{T[1]:.5f},{T[2]:.5f})\n"

def test(job):
    i, j, W, k = job
    src = os.path.join(b.WORK, f"pair{k}.forma")
    open(src, "w").write(code(i, W, "aa") + code(j, W, "bb") + "cc = intersect(aa, bb)\n")
    r = subprocess.run(["node", b.FORMA, "eval", "--unit", "mm", "--no-strict", "--json", src], capture_output=True, text=True)
    os.remove(src)
    try: return i, j, abs(json.loads(r.stdout[r.stdout.index('{"ok"'):])["parts"]["cc"]["volume"])
    except Exception: return i, j, 0.0 if "empty" in (r.stdout + r.stderr).lower() else float("nan")

if __name__ == "__main__":
    mesh = b.build(); W = b.pose({"lift": rb.TRAVEL})
    inst = [i for i in b.instances() if not i[1].endswith("_R") and not i[0].id.startswith(("W-", "CH-"))]      # harness_check.py covers the cables; all four corners: each has different neighbours
    bb = [(v.min(0), v.max(0)) for v in (b.placed(mesh[i[0].id]["V"], W, i) for i in inst)]
    jobs = [(inst[i], inst[j], W, f"{i}_{j}") for i, j in itertools.combinations(range(len(inst)), 2)
            if np.all(np.minimum(bb[i][1], bb[j][1]) - np.maximum(bb[i][0], bb[j][0]) > .05)]
    only = sys.argv[1:]                                                          # part ids: re-test just the pairs that involve them, and keep the stored result
    if only: jobs = [j for j in jobs if {j[0][0].id, j[1][0].id} & set(only)]
    print("pairs", len(jobs))
    with ThreadPoolExecutor(14) as ex: res = list(ex.map(test, jobs))
    fit = lambda a, c: any((a.startswith(x) and c.startswith(y)) or (c.startswith(x) and a.startswith(y)) for x, y in FIT)
    out = []
    for i, j, v in sorted(res, key=lambda r: -r[2] if r[2] == r[2] else -1e9):
        if not v < 5: out.append(dict(a=i[0].id, a_link=i[1], b=j[0].id, b_link=j[1], mm3=round(v, 1), intended=fit(i[0].id, j[0].id)))
    for o in out: print("fit " if o["intended"] else "****", o["a"], o["a_link"], o["b"], o["b_link"], o["mm3"])
    if not only: json.dump(dict(pairs_tested=len(jobs), overlaps=out), open("../analysis/interference.json", "w"), indent=1)
