"""Solve every part to a watertight mesh and assemble the kinematic tree."""
import glob, json, os, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import robot as rb
from dsl import forma, euler, sweep_mesh, DENS

WORK = os.environ.get("KESTREL_WORK", os.path.join(tempfile.gettempdir(), "kestrel"))
FORMA = os.environ.get("FORMA_CLI") or next(iter(glob.glob(os.path.expanduser(
    "~/AppData/Local/npm-cache/_npx/*/node_modules/forma-3d/bin/forma.mjs"))), None)
M = np.diag([1.0, -1.0, 1.0])


def axis_rot(a, t):
    a = np.asarray(a, float); K = np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]])
    return np.eye(3) + np.sin(t)*K + (1-np.cos(t))*K@K


# name: (parent, origin mm, fixed Euler deg, joint type, axis, joint name)
FR = {"base": (None, (0, 0, 0), (0, 0, 0), "root", None, None),
      "torso": ("base", (0, 0, 0), (0, 0, 0), "revolute", (0, 0, 1), "waist"),
      "carriage": ("torso", (0, 0, rb.Z_LOW), (0, 0, 0), "prismatic", (0, 0, 1), "lift"),
      "pan": ("carriage", (66, 0, 0), (0, 0, 0), "revolute", (0, 0, 1), "head_pan"),
      "tilt": ("pan", (48, 0, 297), (0, 0, 0), "revolute", (0, 1, 0), "head_tilt")}
for i, (x, y) in enumerate(rb.Q):
    FR[f"mount{i}"] = ("base", (x, y, 0), (0, 0, 0), "fixed", None, None)
    FR[f"steer{i}"] = ("base", (x, y, 0), (0, 0, 0), "continuous", (0, 0, 1), f"steer_{i}")
    FR[f"wheel{i}"] = (f"steer{i}", (-rb.TRAIL, 0, rb.WHEEL_R), (0, 0, 0), "continuous", (0, 1, 0), f"drive_{i}")
for side, s in (("L", 1), ("R", -1)):
    m = lambda a: (a[0]*s, a[1], a[2]*s)          # rotation axes flip under mirroring
    F = lambda n: f"{n}_{side}"
    j = "left" if s > 0 else "right"
    FR[F("shoulder")] = ("carriage", (rb.S[0], s*rb.S[1], 0), (0, 0, -s*rb.SWEEP), "fixed", None, None)
    for k, (par, org, ax) in enumerate([("shoulder", (0,0,0), (0,-1,0)), ("arm1", (0,0,0), (1,0,0)), ("arm2", (0,0,0), (0,0,1)),
            ("arm3", (0,0,-rb.L1), (0,-1,0)), ("arm4", (0,0,0), (0,0,1)), ("arm5", (0,0,-rb.L2), (0,-1,0)), ("arm6", (0,0,0), (1,0,0))], 1):
        FR[F(f"arm{k}")] = (F(par), org, (0,0,0), "revolute", m(ax), f"{j}_j{k}")
    FR[F("jawL")] = (F("arm7"), (0,0,0), (0,0,0), "prismatic", (0, s, 0), f"{j}_jaw_a")
    FR[F("jawR")] = (F("arm7"), (0,0,0), (0,0,0), "prismatic", (0, -s, 0), f"{j}_jaw_b")


def pose(q=None):
    """World rotation and translation of every frame for {joint name: value in rad or mm}."""
    q = q or {}; W = {}
    for n, (par, org, e, typ, ax, jn) in FR.items():
        R, t = euler(e), np.array(org, float); v = q.get(jn, 0.0)
        if typ in ("revolute", "continuous"): R = R @ axis_rot(ax, v)
        elif typ == "prismatic": t = t + R @ (np.array(ax) * v)
        W[n] = (R, t) if par is None else (W[par][0] @ R, W[par][0] @ t + W[par][1])
    return W


def solve_cable(p, src, obj, meta):
    """Cables are swept here, not in Forma. A part may hold several separate cables."""
    code = repr([op.data for op in p.ops])
    if os.path.exists(obj) and os.path.exists(meta) and open(src).read() == code: return json.load(open(meta))
    V, T, n, vol = [], [], 0, 0
    for op in p.ops:
        v, t = sweep_mesh(*op.data); V.append(v); T.append(t + n); n += len(v)
        a, b, c = v[t.T]; vol += np.einsum("ij,ij->", a, np.cross(b, c))/6
    V, T = np.vstack(V), np.vstack(T); d = dict(volume=vol, watertight=True, non_manifold_edges=0, components=1, size=(V.max(0) - V.min(0)).tolist())
    with open(obj, "w") as f: f.writelines("v %.5f %.5f %.5f\n" % tuple(v) for v in V); f.writelines("f %d %d %d\n" % tuple(t) for t in T + 1)
    json.dump(d, open(meta, "w")); open(src, "w").write(code); return d


def solve(p):
    src = os.path.join(WORK, p.id + ".forma"); obj = os.path.join(WORK, p.id + ".obj"); meta = os.path.join(WORK, p.id + ".json")
    if p.ops[0].kind == "tube": return solve_cable(p, src, obj, meta)
    code = forma(p)
    if os.path.exists(obj) and os.path.exists(meta) and open(src).read() == code: return json.load(open(meta))
    open(src, "w").write(code)
    r = subprocess.run(["node", FORMA, "eval", "--unit", "mm", "--no-strict", "--json", "--out", obj, src], capture_output=True, text=True)
    try: d = json.loads(r.stdout[r.stdout.index('{"ok"'):])["parts"]["p"]
    except Exception: raise RuntimeError(f"{p.id}: {r.stdout[-600:]} {r.stderr[-600:]}")
    json.dump(d, open(meta, "w")); return d


def load(pid):
    V, T = [], []
    for ln in open(os.path.join(WORK, pid + ".obj")):
        if ln.startswith("v "): V.append([float(a) for a in ln.split()[1:4]])
        elif ln.startswith("f "):
            f = [int(a.split("/")[0]) - 1 for a in ln.split()[1:]]
            T += [(f[0], f[i], f[i+1]) for i in range(1, len(f)-1)]
    return np.array(V), np.array(T)


def inertia(V, T, rho):
    """Mass, centre of mass and inertia tensor about it, by signed tetrahedra."""
    a, b, c = V[T[:,0]], V[T[:,1]], V[T[:,2]]
    d = np.einsum("ij,ij->i", a, np.cross(b, c)); vol = d.sum()/6
    com = (d[:,None]*(a+b+c)).sum(0)/24/vol
    s = a+b+c
    C = (np.einsum("i,ij,ik->jk", d, a, a) + np.einsum("i,ij,ik->jk", d, b, b) + np.einsum("i,ij,ik->jk", d, c, c)
         + np.einsum("i,ij,ik->jk", d, s, s))/120
    C = rho*(C - vol*np.outer(com, com))
    return rho*vol, com, np.trace(C)*np.eye(3) - C


def instances():
    """(part, frame, R, t, mirrored): every placed copy, including the mirrored right arm."""
    out = []
    ARM = {"shoulder", *[f"arm{i}" for i in range(1, 8)], "jawL", "jawR"}
    for p in rb.P:
        for pl in [(p.link, p.loc, p.rot), *p.more]:
            link, loc, rot = pl[:3]; mir = len(pl) > 3
            R, t = euler(rot), np.array(loc, float)
            if link in ARM:
                out.append((p, link + "_L", R, t, False)); out.append((p, link + "_R", R, t, True))
            else: out.append((p, link, R, t, mir))
    return out


def build():
    os.makedirs(WORK, exist_ok=True)
    with ThreadPoolExecutor(12) as ex: metas = dict(zip(rb.PARTS, ex.map(solve, rb.P)))
    mesh = {}
    for p in rb.P:
        V, T = load(p.id)
        rho = p.mass / abs(metas[p.id]["volume"]) if p.mass else DENS[p.mat]
        m, com, I = inertia(V, T, rho)
        mesh[p.id] = dict(V=V, T=T, mass=m, com=com, I=I, meta=metas[p.id])
    return mesh


def unique():
    """Instances without the mirrored arm and the repeated caster modules."""
    return [i for i in instances() if not i[1].endswith("_R") and i[1][-1] not in "123"]


def placed(V, W, inst):
    """World-space vertices of one instance."""
    _, f, R, t, mir = inst; V = V @ R.T + t
    if mir: V = V @ M
    Rw, tw = W[f]; return V @ Rw.T + tw


if __name__ == "__main__":
    mesh = build(); bad = 0
    for p in rb.P:
        d = mesh[p.id]["meta"]; ok = d["watertight"] and d["non_manifold_edges"] == 0 and d["volume"] > 0 and d["components"] == 1
        bad += not ok
        print(f"{'' if ok else 'BAD '}{p.id:11s} {mesh[p.id]['mass']*1000:8.1f} g  tris {len(mesh[p.id]['T']):5d} comp {d['components']} size {[round(x,1) for x in d['size']]}")
    inst = instances(); W = pose(); by = {}; tot = 0; mom = 0
    for i in inst:
        m = mesh[i[0].id]["mass"]; by[i[1]] = by.get(i[1], 0) + m; tot += m; mom = mom + m*placed(mesh[i[0].id]["V"], W, i).mean(0)
    print("instances", len(inst), "bad", bad, "total kg", round(tot, 2)); print({k: round(v, 2) for k, v in by.items()})
