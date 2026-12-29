"""Hidden-line drawing engine: depth-buffer visibility, vector edges, hatched sections, dimensions."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.path import Path
from matplotlib.patches import PathPatch

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "hatch.linewidth": .35})
INK, HID, DIM, RED = "#15202b", "#9fb0bd", "#0b5fa5", "#c0392b"
COL = dict(alu=(.80,.83,.86), dark=(.36,.41,.47), steel=(.68,.70,.73), shell=(.93,.92,.88), rubber=(.27,.28,.30),
           motor=(.22,.25,.30), accent=(.95,.55,.16), clear=(.78,.88,.93), cable=(.10,.10,.12), loop=(.13,.42,.72), chain=(.20,.20,.22), red=(.84,.18,.15))
# name: (screen right, screen up, towards viewer, caption)
VIEW = {"-Y": ((1,0,0),(0,0,1),(0,-1,0), "from -Y  (Numpad 1)"), "+Y": ((-1,0,0),(0,0,1),(0,1,0), "from +Y  (Ctrl+Numpad 1)"),
        "+X": ((0,1,0),(0,0,1),(1,0,0), "from +X  (Numpad 3)"), "-X": ((0,-1,0),(0,0,1),(-1,0,0), "from -X  (Ctrl+Numpad 3)"),
        "+Z": ((1,0,0),(0,1,0),(0,0,1), "from +Z  (Numpad 7)"), "-Z": ((1,0,0),(0,-1,0),(0,0,-1), "from -Z  (Ctrl+Numpad 7)")}


def iso(x, y, z):
    n = np.array([x, y, z], float); n /= np.linalg.norm(n)
    r = np.cross([0, 0, 1], n); r /= np.linalg.norm(r)
    return r, np.cross(n, r), n


def basis(v): return np.array(VIEW[v][:3], float) if isinstance(v, str) else np.array(v, float)


def features(V, T):
    """Unique edges with their two faces, plus unit face normals."""
    n = np.cross(V[T[:,1]] - V[T[:,0]], V[T[:,2]] - V[T[:,0]]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    e = np.sort(np.vstack([T[:, [0,1]], T[:, [1,2]], T[:, [2,0]]]), 1); f = np.tile(np.arange(len(T)), 3)
    o = np.lexsort((e[:,1], e[:,0])); e, f = e[o], f[o]
    s = np.flatnonzero(np.all(e[1:] == e[:-1], 1))
    return e[s], f[s], f[s+1], n


class Scene:
    """bodies: list of (V, T, colour, tag) in one coordinate system."""
    def __init__(self, bodies):
        self.b = [(V, T, np.array(c), tag, *features(V, T)) for V, T, c, tag in bodies]

    def box(self, B):
        P = np.vstack([b[0] @ B.T for b in self.b]); return P.min(0), P.max(0)

    def render(self, view, px, clip=None, pad=2):
        """px: pixels per mm. clip: keep only depth <= clip. Returns image, tag buffer and visible/hidden segments."""
        B = basis(view); lo, hi = self.box(B)
        w, h = (np.ceil((hi[:2] - lo[:2])*px).astype(int) + 2*pad + 1)
        Z = np.full((h, w), -np.inf); I = np.ones((h, w, 4), np.float32); I[..., 3] = 0; tag = np.full((h, w), -1, int)
        light = np.array([-.35, .5, .79])
        PP = []
        for k, (V, T, c, _, e, f1, f2, n) in enumerate(self.b):
            P = V @ B.T; Q = np.column_stack([(P[:, :2] - lo[:2])*px + pad, P[:, 2]]); PP.append(Q); N = n @ B.T
            use = np.flatnonzero(np.abs(N[:, 2]) > 1e-6) if clip is not None else np.flatnonzero(N[:, 2] > 1e-6)
            C = Q[T[use]][:, :, :2]; c0 = np.ceil(C.min(1) - 1e-6).astype(int); c1 = np.floor(C.max(1) + 1e-6).astype(int)
            hit = np.all(c1 >= c0, 1)                                      # skip triangles that cover no pixel centre
            for t, (x0, y0), (x1, y1) in zip(use[hit], c0[hit].tolist(), c1[hit].tolist()):
                a, b, d = Q[T[t]].tolist()
                den = (b[0]-a[0])*(d[1]-a[1]) - (d[0]-a[0])*(b[1]-a[1])
                if abs(den) < 1e-9: continue
                X = np.arange(x0, x1+1); Y = np.arange(y0, y1+1)[:, None]
                u = ((X-a[0])*(d[1]-a[1]) - (d[0]-a[0])*(Y-a[1]))/den; v = ((b[0]-a[0])*(Y-a[1]) - (X-a[0])*(b[1]-a[1]))/den
                z = a[2] + u*(b[2]-a[2]) + v*(d[2]-a[2]); zs = Z[y0:y1+1, x0:x1+1]
                m = (u >= -1e-6) & (v >= -1e-6) & (u+v <= 1+1e-6) & (z > zs)
                if clip is not None: m &= z <= clip + 1e-6
                if not m.any(): continue
                zs[m] = z[m]; tag[y0:y1+1, x0:x1+1][m] = k
                s = N[t] if N[t, 2] > 0 else -N[t]
                I[y0:y1+1, x0:x1+1][m] = (*np.clip(c*(.62 + .42*max(0, s @ light)) + .05, 0, 1), 1)
        pad_ = np.pad(Z, 1, constant_values=-np.inf)
        near = np.min([pad_[1+j:h+1+j, 1+i:w+1+i] for i in (-1,0,1) for j in (-1,0,1)], 0)
        eps = .08 + .7/px
        vis, hid = [], []
        for Q, (V, T, c, _, e, f1, f2, n) in zip(PP, self.b):
            nz = n @ B[2]; sharp = (n[f1]*n[f2]).sum(1) < .87; sil = (nz[f1] > 1e-6) != (nz[f2] > 1e-6)
            E = e[sharp | sil]; A, D = Q[E[:, 0]], Q[E[:, 1]] - Q[E[:, 0]]; L = np.hypot(D[:, 0], D[:, 1]); g = L >= .3
            if not g.any(): continue
            A, D, m = A[g], D[g], np.maximum(2, (L[g]/1.5).astype(int) + 1)
            k = np.repeat(np.arange(len(m)), m); j = np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m)      # edge index, sample index
            p = A[k] + ((j + .5)/m[k])[:, None]*D[k]; xi = np.clip(np.rint(p[:, 0]).astype(int), 0, w-1); yi = np.clip(np.rint(p[:, 1]).astype(int), 0, h-1)
            ok = p[:, 2] >= near[yi, xi] - eps; keep = np.ones(len(p), bool) if clip is None else p[:, 2] <= clip + 1e-6
            for want, out in ((ok & keep, vis), (~ok & keep, hid)):
                on = np.flatnonzero(want & ((j == 0) | ~np.r_[False, want[:-1]])); off = np.flatnonzero(want & ((j == m[k]-1) | ~np.r_[want[1:], False]))
                q = k[on]; out.append(np.stack([A[q, :2] + (j[on]/m[q])[:, None]*D[q, :2], A[q, :2] + ((j[off] + 1)/m[q])[:, None]*D[q, :2]], 1))
        mm = lambda S: (np.concatenate([np.zeros((0, 2, 2)), *S]) - pad)/px + lo[:2]
        ext = (lo[0] - (pad+.5)/px, lo[0] + (w-pad-.5)/px, lo[1] - (pad+.5)/px, lo[1] + (h-pad-.5)/px)
        return dict(img=I, tag=tag, vis=mm(vis), hid=mm(hid), ext=ext, lo=lo, hi=hi, px=px, pad=pad)

    def cut(self, view, d):
        """Section loops of every body at depth d along the view normal: list of (body index, loops)."""
        B = basis(view); out = []
        for k, b in enumerate(self.b):
            P = b[0] @ B.T; z = P[:, 2] - d - 1.37e-4; T = b[1]; s = z[T] > 0; hit = T[s.any(1) & ~s.all(1)]
            nxt = {}
            for t in hit:
                q = [(tuple(sorted((t[i], t[(i+1) % 3]))), z[t[i]] > 0) for i in range(3) if (z[t[i]] > 0) != (z[t[(i+1) % 3]] > 0)]
                a, c = (q[0][0], q[1][0]) if q[0][1] else (q[1][0], q[0][0]); nxt[a] = c
            pt = lambda e: (P[e[0]] + (P[e[1]] - P[e[0]])*z[e[0]]/(z[e[0]] - z[e[1]]))[:2]
            loops = []
            while nxt:
                s0, c = nxt.popitem(); L = [pt(s0)]
                while c != s0 and c in nxt: L.append(pt(c)); c = nxt.pop(c)
                if len(L) > 2: loops.append(np.array(L))
            if loops: out.append((k, loops))
        return out


def paint(ax, r, at, scale, shade=1.0, hidden=True, lw=.45):
    """Place a render with its model origin (0,0) at sheet point `at` (sheet mm), scale = sheet mm per model mm."""
    x0, x1, y0, y1 = (np.array(r["ext"])*scale) + [at[0], at[0], at[1], at[1]]
    im = r["img"].copy(); im[..., :3] = 1 - shade*(1 - im[..., :3])
    ax.imshow(im, extent=(x0, x1, y0, y1), origin="lower", interpolation="none", zorder=2)
    if hidden and len(r["hid"]): ax.add_collection(LineCollection(r["hid"]*scale + at, colors=HID, linewidths=.22, linestyles=(0, (3, 2)), zorder=3))
    ax.add_collection(LineCollection(r["vis"]*scale + at, colors=INK, linewidths=lw, capstyle="round", zorder=4))


def hatch(ax, loops, at, scale, k=0, face="#ffffff"):
    v, c = [], []
    for L in loops:
        q = L*scale + at; v += [*q, q[0]]; c += [Path.MOVETO] + [Path.LINETO]*(len(q)-1) + [Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(v, c), facecolor=face, edgecolor=RED, hatch=("////", "\\\\\\\\", "xxxx", "----")[k % 4], lw=.6, zorder=5))


def dim(ax, p, q, off, text, fs=5.2):
    """Linear dimension between sheet points p, q; off = perpendicular offset vector."""
    p, q, off = map(np.array, (p, q, off)); a, b = p + off, q + off; u = off/np.linalg.norm(off)
    for s, e in ((p, a), (q, b)): ax.plot(*zip(s + u*.8, e + u*1.2), color=DIM, lw=.25, zorder=6)
    ax.annotate("", a, b, arrowprops=dict(arrowstyle="<|-|>,head_width=.09,head_length=.22", color=DIM, lw=.4, shrinkA=0, shrinkB=0), zorder=6)
    ax.text(*((a+b)/2 + u*1.4), text, color=DIM, fontsize=fs, ha="center", va="center", rotation=90 if abs(off[0]) > abs(off[1]) else 0, zorder=7)


def ordinate(ax, vals, at, scale, edge, along, side, fs=3.9, gap=1.75, reach=6):
    """Coordinate labels read from the part origin. along: 0 = horizontal axis; side: -1 below/left, +1 above/right."""
    vals = sorted(set(round(v, 2) for v in vals))
    if not vals: return
    pos = np.array(vals)*scale + at[along]; lab = pos.copy()
    for _ in range(300):                                                    # relax labels apart
        d = np.diff(lab); bad = np.flatnonzero(d < gap - 1e-3)
        if not len(bad): break
        for i in bad: s = (gap - (lab[i+1] - lab[i]))/2; lab[i] -= s; lab[i+1] += s
    for v, p, l in zip(vals, pos, lab):
        pts = [(p, edge + side*.6), (p, edge + side*reach*.35), (l, edge + side*reach*.75), (l, edge + side*reach)]
        if along: pts = [(b, a) for a, b in pts]
        ax.plot(*zip(*pts), color=DIM, lw=.18, zorder=6)
        x, y = pts[-1]; s = f"{v:.2f}".rstrip("0").rstrip(".")
        ax.text(x + (0 if not along else side*.4), y + (side*.4 if not along else 0), "0" if s == "-0" else s, fontsize=fs, color=DIM, zorder=7,
                rotation=0 if along else 90, ha=("left" if side > 0 else "right") if along else "center", va="center" if along else ("bottom" if side > 0 else "top"))


def pick(r, at, scale, names):
    """Sheet point on the largest visible patch of each named body."""
    pts = {}
    for k in np.unique(r["tag"]):
        if k < 0: continue
        yy, xx = np.nonzero(r["tag"] == k)
        if len(xx) < 25: continue
        i = np.argmin((xx - np.median(xx))**2 + (yy - np.median(yy))**2)
        if names[k] not in pts or len(xx) > pts[names[k]][0]:
            pts[names[k]] = (len(xx), ((np.array([xx[i], yy[i]]) - r["pad"])/r["px"] + r["lo"][:2])*scale + at)
    return pts


def balloons(ax, pts, box, fs=5):
    """Labels in two side columns with leaders. pts: name -> (weight, sheet point)."""
    it = sorted(((n, p[1]) for n, p in pts.items()), key=lambda q: q[1][0]); half = (len(it) + 1)//2; x0, x1, y0, y1 = box
    for grp, x, ha in ((it[:half], x0, "right"), (it[half:], x1, "left")):
        grp.sort(key=lambda q: q[1][1]); n = len(grp); g = min(7.5, (y1 - y0)/max(n, 1)); y = np.array([p[1] for _, p in grp])
        for i in range(1, n): y[i] = max(y[i], y[i-1] + g)
        if n and y[-1] > y1: y[-1] = y1
        for i in range(n-2, -1, -1): y[i] = min(y[i], y[i+1] - g)
        for (nm, p), yy in zip(grp, y):
            ax.plot([p[0], x + (3 if ha == "right" else -3), x], [p[1], yy, yy], color=RED, lw=.35, zorder=8); ax.plot(*p, "o", color=RED, ms=1.3, zorder=8)
            ax.text(x + (-.8 if ha == "right" else .8), yy, nm, fontsize=fs, ha=ha, va="center", color=INK, zorder=9)


def sheet(title, no, sub="", scale=""):
    """Blank A3 sheet with border and title strip; axes are in sheet millimetres."""
    w, h = 420, 297; fig = plt.figure(figsize=(w/25.4, h/25.4)); ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, w), ylim=(0, h)); ax.axis("off"); ax.set_aspect("equal")
    ax.add_patch(plt.Rectangle((6, 6), w-12, h-12, fill=False, ec=INK, lw=.9)); ax.plot([6, w-6], [h-18, h-18], color=INK, lw=.6)
    ax.text(10, h-12, title, fontsize=13, weight="bold", va="center", color=INK)
    ax.text(w-10, h-9.6, no, fontsize=9, weight="bold", ha="right", va="center", color=INK)
    ax.text(w-10, h-14.6, f"KESTREL bi-arm robot  |  mm, third angle  |  {scale or 'not to scale'}", fontsize=5.6, ha="right", va="center", color=INK)
    if sub: ax.text(w/2, h-12, sub, fontsize=6.4, va="center", ha="center", color=INK)
    return fig, ax


def nice_scale(s):
    """Largest standard sheet scale not above s."""
    std = [.05, .1, .125, .2, .25, 1/3, .5, .75, 1, 1.5, 2, 3, 4, 5]
    v = max([a for a in std if a <= s], default=s); return v, (f"scale {v:g}:1" if v >= 1 else f"scale 1:{1/v:.3g}")
