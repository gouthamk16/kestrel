"""Prepares link meshes and runs the collision sweeps in parallel background Blender processes."""
import json, os, subprocess, sys
from dataclasses import replace
import numpy as np
import build as b
BL = os.environ.get("BLENDER_BIN", "C:/Program Files/Blender Foundation/Blender 4.5/blender.exe")
SKIP = ("BL-", "BR-", "EL-SLIP", "SP-STRIP")          # flexible or concentric running fits
def link_meshes(mesh):
    out = {}
    for p, f, R, t, mir in b.instances():
        if p.id.startswith(SKIP) or (p.id == "TS-10"): continue
        V, T = mesh[p.id]["V"], mesh[p.id]["T"]
        # Pull every surface in 0.2 mm so bolted faces that merely touch are not reported.
        fn = np.cross(V[T[:,1]] - V[T[:,0]], V[T[:,2]] - V[T[:,0]])
        n = np.zeros_like(V)
        for k in range(3): np.add.at(n, T[:, k], fn)
        V = (V - .2*n/np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)) @ R.T + t
        if mir: V, T = V @ b.M, T[:, ::-1]
        v, tt = out.get(f, (np.empty((0,3)), np.empty((0,3), int))); out[f] = (np.vstack([v, V]), np.vstack([tt, T + len(v)]))
    return out
if __name__ == "__main__":
    mesh = b.build()
    for p in b.rb.P:                                      # output pins turn with the joint, the rest of the motor does not
        ops = [o for o in p.ops if "stands" not in o.label]
        if len(ops) < len(p.ops): q = replace(p, id=p.id + "-nopins", ops=ops); b.solve(q); mesh[p.id]["V"], mesh[p.id]["T"] = b.load(q.id)
    npz = os.path.join(b.WORK, "links.npz")
    np.savez(npz, data=dict(mesh=link_meshes(mesh)))
    jobs = sys.argv[1:] or ["j1", "j3", "j45", "j67a", "j67b", "misc"]
    ps = [(j, os.path.join(b.WORK, f"sweep_{j}.json")) for j in jobs]
    run = [subprocess.Popen([BL, "-b", "--factory-startup", "--python-exit-code", "1", "--python", "sweep_blender.py", "--", j, npz, o], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for j, o in ps]
    res = {}
    for (j, o), p in zip(ps, run):
        txt = p.communicate()[0]
        if p.returncode: print(j, "FAILED", txt[-1200:]); continue
        res.update(json.load(open(o)))
    json.dump(res, open("../analysis/joint_sweeps.json", "w"))
    for k, v in res.items():
        if len(v[0]) == 2: print(k, "collides at", [x[0] for x in v if x[1]])
    if "j67a" in res: res["j67"] = res["j67a"] + res["j67b"]
    if "j45" in res:
        for a in sorted({x[0] for x in res["j45"]}): print("j4", a, "blocked j5:", [x[1] for x in res["j45"] if x[0] == a and x[2]])
    if "j67" in res:
        for a in sorted({x[0] for x in res["j67"]}): print("j6", a, "blocked j7:", sorted({x[1] for x in res["j67"] if x[0] == a and x[3]}))
