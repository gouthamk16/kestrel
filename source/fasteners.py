"""Zero-pose screw checks: every clearance hole needs a coaxial thread, and room for the head at one end."""
import json, re
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import build as b, robot as rb
from dsl import AX, centres

STOCK = 4, 5, 6, 8, 10, 12, 14, 16, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90, 100

def inside(P, V, T):
    """Parity of a slightly skewed ray, for points P against a closed mesh."""
    d = np.array([.0123, .0217, 1.0]); a = V[T[:,0]]; e1, e2 = V[T[:,1]] - a, V[T[:,2]] - a; h = np.cross(d, e2); det = (e1*h).sum(1); ok = np.abs(det) > 1e-12
    a, e1, e2, h, det = a[ok], e1[ok], e2[ok], h[ok], det[ok]; s = P[:, None] - a; u = (s*h).sum(2)/det; q = np.cross(s, e1); v = (q @ d)/det; t = (q*e2).sum(2)/det
    return ((u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)).sum(1) % 2 == 1

def one(k):
    inst, B, S = CTX; p, f, R, t, mir = inst[k]; out = []; V, T = S[k]; Rw, tw = W[f]
    w = lambda x: (lambda y: (y @ b.M if mir else y))(np.atleast_2d(x) @ R.T + t) @ Rw.T + tw
    for o in p.ops:
        m = re.search(r"M(\d) clear", o.label)
        if not (o.kind == "cyl" and o.cut and m): continue
        M = int(m[1]); low = "low head" in o.label; i, j, a = AX[o.axis]
        if "countersunk" in o.label: continue
        for c in centres(o):
            def at(du, dv, z): x = np.zeros((len(z), 3)); x[:, i], x[:, j], x[:, a] = c[0] + du, c[1] + dv, z; return w(turn(o, x))
            z = np.arange(o.lo, o.hi, .1); solid = np.any([inside(at(dx, dy, z), V, T) for dx, dy in ((o.data[2]+.7, 0), (-o.data[2]-.7, 0), (0, o.data[2]+.7), (0, -o.data[2]-.7))], 0)
            if not solid.any(): out.append((p.id, f, o.label, [round(q, 1) for q in c], "no material")); continue
            res = []
            for face, sg in ((z[solid].max() + .1, 1), (z[solid].min(), -1)):
                g = np.linspace(0, 2*np.pi, 12, endpoint=False); rr = np.repeat([.45*M, .85*M], 12); g = np.tile(g, 2); P = np.vstack([at(rr*np.cos(g), rr*np.sin(g), np.full(24, face + sg*h)) for h in (.25, .5*M*(.5 if low else 1), .95*M*(.6 if low else 1))])
                bad = {inst[n][0].id for n in range(len(inst)) if np.all(P.max(0) >= B[n][0]) and np.all(P.min(0) <= B[n][1]) and inside(P, *S[n]).any()}
                res.append(bad)
            if res[0] and res[1]: out.append((p.id, f, o.label, [round(q, 1) for q in c], f"+{o.axis} side: {sorted(res[0])}; -{o.axis} side: {sorted(res[1])}"))
    return out

def turn(o, x):
    if not o.turn: return x
    a, d, c = o.turn; return (x - c) @ b.euler([d if a == k else 0 for k in "xyz"]).T + c

def axes(word):
    """World start, unit direction and length of every hole whose label carries this word."""
    out = []
    for n, (p, f, R, t, mir) in enumerate(CTX[0]):
        for o in p.ops:
            m = re.search(rf"M(\d) {word}", o.label)
            if o.kind != "cyl" or not o.cut or not m: continue
            i, j, a = AX[o.axis]
            for c in centres(o):
                x = np.zeros((2, 3)); x[:, i], x[:, j], x[:, a] = c[0], c[1], (o.lo, o.hi); x = turn(o, x) @ R.T + t; x = (x @ b.M if mir else x) @ W[f][0].T + W[f][1]
                L = np.linalg.norm(x[1] - x[0]); out.append((p.id, f, o.label, int(m[1]), x[0], (x[1] - x[0])/L, L, n))
    return out

def mates(h, T):
    """Holes in T, on other parts, coaxial with hole h and touching it end to end."""
    _, _, _, m, x, d, l, n = h; r = np.array([t[4] for t in T]) - x; D = np.array([t[5] for t in T]) @ d; s = r @ d; e = s + D*[t[6] for t in T]; off = np.linalg.norm(r - s[:, None]*d, axis=1)
    ok = (np.array([t[3] for t in T]) == m) & (np.abs(D) > .9999) & (off < .3) & (np.maximum(s, e) > -2) & (np.minimum(s, e) < l + 2); return [T[i] for i in np.flatnonzero(ok) if T[i][7] != n]

def unmatched():
    C, T = axes("clear"), axes("tapped"); out = [{}, {}, {}]
    def add(k, h): t = f"{h[0]} {h[1]}: {h[2]}"; out[k][t] = out[k].get(t, 0) + 1
    for h in C:
        if not mates(h, T): add(0, h)
    for h in T:
        c, t = mates(h, C), mates(h, T)
        if t and not c: add(1, h)
        elif not c: add(2, h)
    return dict(zip(("clear hole without thread", "thread facing thread", "thread without screw"), out))

def solid(h):
    """Length of material around a hole, mm."""
    _, _, lab, m, x, d, l, n = h; r = m + .3 if "countersunk" in lab else m/2 + .95; e = np.cross(d, [1, 0, 0] if abs(d[0]) < .9 else [0, 1, 0]); e /= np.linalg.norm(e); g = np.cross(d, e); z = np.arange(.05, l, .1)
    return round(max(inside(x + z[:, None]*d + r*(e*np.cos(a) + g*np.sin(a)), *CTX[2][n]).sum() for a in np.arange(8)*np.pi/4)*.1, 1)

def schedule():
    """(part, joint, mate, size, quantity per robot, grip mm, length text) for every screwed joint."""
    init(); T = axes("tapped"); rows = {}
    for h in axes("clear"):
        pid, f, lab, m = h[:4]; k = (pid, lab, m); q = 2 if f.endswith("_L") else 4 if f in ("mount0", "steer0", "wheel0") else 1
        if k in rows: rows[k][0] += q; continue
        t = mates(h, T); mate = t[0][0] if t else "nut" if "cross" in lab else lab.split()[0]; g = solid(h); rows[k] = [q, mate, g, "160 with nut"]
        if t: rows[k][3] = length(t[0], g, rb.ACT[mate]["rear"][3] if "body mount" in t[0][2] else 0)
    return [(p, l, r[1], f"M{m}", r[0], r[2], r[3]) for (p, l, m), r in rows.items() if p != "TS-04"]

def length(h, g, dead=0):
    """Longest stock screw that fits thread h under grip g; one size up if that would engage less than 0.75 d, or less than a shallow thread allows. A motor's screws pass dead mm of clear hole first."""
    _, _, _, m, x, d, l, n = h; u = solid(h) - dead; g += dead; i = max(i for i, L in enumerate(STOCK) if L <= g + min(u - .3, 2*m))
    if STOCK[i] - g >= min(.75*m, u - .5): return f"{STOCK[i]} (engages {STOCK[i] - g:.1f})"
    L = STOCK[i + 1]; blind = inside(np.array([x - .3*d, x + (l + .3)*d]), *CTX[2][n]).any(); w = max(0, np.ceil(2*(L - g - u + .3))/2) if blind else 0
    return f"{L} " + (f"with {w:g} washer " if w > 0 else "") + f"(engages {min(L - g - w, u):.1f})"

def init():
    global CTX, W
    W = b.pose({"lift": rb.TRAVEL}); inst = b.unique()
    S = []
    for i in inst: V, T = b.load(i[0].id); S.append((b.placed(V, W, i), T))
    CTX = inst, [(v.min(0), v.max(0)) for v, _ in S], S

if __name__ == "__main__":
    b.build(); init(); n = len(CTX[0]); uses = sum(len(centres(o)) for i in CTX[0] for o in i[0].ops if re.search(r"M\d clear", o.label))
    with ProcessPoolExecutor(12, initializer=init) as ex: res = [r for x in ex.map(one, range(n)) for r in x]
    no = unmatched(); json.dump(dict(holes=uses, blocked=res, no_thread=no), open("../analysis/fasteners.json", "w"), indent=1); print("clearance holes", uses, "blocked", len(res))
    for r in res: print(*r)
    for t, d in no.items(): print(t + ":", *[f"{n} x {k}" for k, n in d.items()], sep="\n  ")
