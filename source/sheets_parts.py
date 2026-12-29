"""One A3 sheet per part: six views, two isometrics, a section, coordinates and the full build table."""
import os, sys, textwrap
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import build as b, robot as rb
from draw import *
from dsl import AX, centres, describe

OUT = os.path.join("..", "drawings", "parts")
MAT = {"AL7075": "7075-T6", "AL6061": "6061-T6", "STEEL": "42CrMo4", "PA12-CF": "PA12-CF (MJF)", "TPU": "TPU 85A", "PU": "PU 90A", "ABS": "ABS 4 mm", "PC": "Polycarbonate", "BUY": "bought in"}


def coords(p, a):
    """Feature coordinates along part axis a (0,1,2) worth reading off a view."""
    c = []
    for o in p.ops:
        if o.turn: continue
        i, j, k = AX[o.axis]
        if o.kind == "box": c += o.data[a]; continue
        if a == k: c += [] if o.cut else [o.lo, o.hi]; continue
        q = 0 if a == i else 1
        if o.kind == "cyl":
            if o.n == 1 or not o.bc: c.append(o.data[q])
            elif o.n <= 8: c.append(o.data[q])
        elif o.kind == "plate": c += [t[q] for t in o.data]
        elif len(o.data) <= 14: c += [t[q] for t in o.data]
    return c


def steps(p):
    """Build steps, with identical holes at different centres merged: list of (op, all ops in the step)."""
    out = []
    for o in p.ops:
        key = (o.kind, o.axis, o.data[2], o.lo, o.hi, o.label, o.cut, o.n, o.bc, o.a0, o.at, o.turn) if o.kind == "cyl" else None
        if key and out and out[-1][0] == key: out[-1][1].append(o)
        else: out.append((key, [o]))
    return [g for _, g in out]


def step_text(g):
    t = describe(g[0])
    if len(g) == 1: return t
    u, v = {"x": "yz", "y": "xz", "z": "xy"}[g[0].axis]; head, rest = t.split("; centre ", 1); tail = "; " + rest.split("; ", 1)[1] if "; " in rest else ""
    return f"{head}; {len(g)} centres ({u},{v}): " + " ".join(f"({o.data[0]:g},{o.data[1]:g})" for o in g) + tail


def thin(v, lo, hi, n):
    v = sorted({round(x, 1) for x in v if lo - .06 <= x <= hi + .06})
    if len(v) > n: v = [v[i] for i in np.unique(np.linspace(0, len(v)-1, n).round().astype(int))]
    return v


def one(pid):
    p = rb.PARTS[pid]; V, T = b.load(pid); vol = b.inertia(V, T, 1.0)
    mass = p.mass or vol[0]*b.DENS[p.mat]; S = Scene([(V, T, COL[p.color], pid)]); lo, hi = V.min(0), V.max(0); D = hi - lo
    n = sum(i[0].id == pid for i in b.instances())
    hand = " (half mirrored)" if p.mat != "BUY" and any(i[0].id == pid and i[4] for i in b.instances()) and "ymmetric" not in p.note and "One part number" not in p.note else ""
    # columns: -X | -Y | +X | +Y ; rows: +Z, main, -Z
    W, H, gx, gy = 262, 262, 17, 17
    raw = min((W - 4*gx - 8)/(2*D[0] + 2*D[1]), (H - 3*gy - 12)/(D[2] + 2*D[1]), 5); s, stxt = nice_scale(raw)
    if s < raw*.72: s, stxt = raw, f"scale {raw:.3g}:1"
    px = 12*s; ST = steps(p)
    fig, ax = sheet(p.name, pid, f"{MAT[p.mat]}  |  {p.make}  |  {mass*1000:,.0f} g each  |  {n} per robot{hand}  |  {D[0]:.1f} x {D[1]:.1f} x {D[2]:.1f}", stxt)
    cw = np.array([D[1], D[0], D[1], D[0]])*s; tot = cw.sum() + 3*gx; x0 = 8 + gx/2 + 4 + (W - 8 - tot)/2; cx = x0 + np.cumsum(np.r_[0, cw[:3] + gx]) + cw/2
    rh = np.array([D[1], D[2], D[1]])*s; toth = rh.sum() + 2*gy; y1 = 279 - 7 - (H - 8 - toth)/2; cy = y1 - np.cumsum(np.r_[0, rh[:2] + gy]) - rh/2
    mid = (lo + hi)/2
    for v, c, r in (("-X", 0, 1), ("-Y", 1, 1), ("+X", 2, 1), ("+Y", 3, 1), ("+Z", 1, 0), ("-Z", 1, 2)):
        B = basis(v); m = B @ mid; at = np.array([cx[c], cy[r]]) - m[:2]*s; R = S.render(v, px); paint(ax, R, at, s, shade=.45)
        l, h = R["lo"][:2]*s + at, R["hi"][:2]*s + at
        ax.text(cx[c], h[1] + (2.2 if v != "+Z" else 9.6), VIEW[v][3], fontsize=5, ha="center", color=INK, weight="bold")
        for q in range(2):                                                 # datum lines through the part origin
            if l[q] - 1 <= at[q] <= h[q] + 1:
                a, e = ([at[0]]*2, [l[1]-1.5, h[1]+1.5]) if q == 0 else ([l[0]-1.5, h[0]+1.5], [at[1]]*2)
                ax.plot(a, e, color=RED, lw=.25, dashes=(8, 2, 2, 2), zorder=6)
        w = int(np.argmax(np.abs(B[2])))
        for i, g in enumerate(ST, 1):                                      # red step numbers beside each hole or boss
            o = g[0]
            if o.kind != "cyl" or o.turn or AX[o.axis][2] != w or (v in ("+Y", "-X", "-Z") and not o.cut): continue
            c = np.zeros(3); c[AX[o.axis][0]], c[AX[o.axis][1]] = centres(o)[0]; q = (B @ c)[:2]*s + at
            ax.text(*(q + (o.data[2]*s*.72 + .2)), str(i), fontsize=4, color=RED, zorder=8, ha="left", va="bottom", clip_on=True)
        sg = lambda q: (int(np.argmax(np.abs(B[q]))), B[q][np.argmax(np.abs(B[q]))])
        if v in ("-Y", "+Z", "+X"):
            cap = lambda length: max(4, int(length/1.9))
            a, k = sg(0); ordinate(ax, [k*c_ for c_ in thin(coords(p, a) + [lo[a], hi[a]], lo[a], hi[a], cap(h[0]-l[0]+8))], at, s, h[1] if v == "+Z" else l[1], 0, 1 if v == "+Z" else -1)
            a, k = sg(1); ordinate(ax, [k*c_ for c_ in thin(coords(p, a) + [lo[a], hi[a]], lo[a], hi[a], cap(h[1]-l[1]+8))], at, s, h[0] if v != "-Y" else l[0], 1, 1 if v != "-Y" else -1)
    dim(ax, (cx[3]-cw[3]/2, cy[1]-rh[1]/2), (cx[3]+cw[3]/2, cy[1]-rh[1]/2), (0, -5), f"X {D[0]:.1f}")
    dim(ax, (cx[3]+cw[3]/2, cy[1]-rh[1]/2), (cx[3]+cw[3]/2, cy[1]+rh[1]/2), (5, 0), f"Z {D[2]:.1f}")
    dim(ax, (cx[0]-cw[0]/2, cy[1]-rh[1]/2), (cx[0]+cw[0]/2, cy[1]-rh[1]/2), (0, -5), f"Y {D[1]:.1f}")
    # corners: isometrics on the left column, section and lower isometric on the right columns
    def fit(R, x, y, w, h, cap, loops=()):
        e = R["hi"][:2] - R["lo"][:2]; k = min(w/e[0], h/e[1], 4*s if s < 1 else 5); at = np.array([x + w/2, y + h/2]) - (R["hi"] + R["lo"])[:2]/2*k
        paint(ax, R, at, k, shade=1 if not loops else .4, hidden=False, lw=.4)
        for _, L in loops: hatch(ax, L, at, k)
        ax.text(x + w/2, y - 3, cap, fontsize=5, ha="center", weight="bold", color=INK); return k
    top = cy[1] + rh[1]/2 + 7; bot = cy[1] - rh[1]/2 - 9; lw = max(cx[1] - cw[1]/2 - 14 - 10, 30); rx = cx[1] + cw[1]/2 + 13; rw = 276 - rx
    big = lambda v: S.render(v, 700/max(np.ptp(V @ basis(v).T, axis=0)[:2]))
    hT, hB = 274 - top - 6, bot - 14
    fit(big(iso(1, -1.2, .8)), 10, top + 4, lw, hT, "isometric, front-right above"); fit(big(iso(-1.2, 1, -.8)), 10, 13, lw, hB, "isometric, rear-left below")
    fit(big(iso(1.2, 1, .7)), rx + rw*.5, 13, rw*.48, hB, "isometric, front-left above")
    a = "xyz".index(p.sec); v = ("+X", "-Y", "+Z")[a]; d = p.sec_at*basis(v)[2][a]
    if not lo[a] < p.sec_at < hi[a]: p_at = mid[a]; d = p_at*basis(v)[2][a]
    else: p_at = p.sec_at
    Rs = S.render(v, 700/max(np.ptp(V @ basis(v).T, axis=0)[:2]), clip=d)
    fit(Rs, rx, top + 4, rw*.98, hT, f"SECTION at {p.sec.upper()} = {p_at:g}, {VIEW[v][3].split('  ')[0]}", S.cut(v, d))
    ax.text(rx + rw*.24, 13 + hB*.55, "Red chain lines = part origin (0,0,0).\nBlue numbers are coordinates\nfrom that origin, not spacings.\nRed numbers are build-table steps.", fontsize=5.2, ha="center", va="center", color=RED)
    # right-hand column: build table and placement
    x, y = 286, 274; ax.plot([282, 282], [6, 279], color=INK, lw=.6)
    f = lambda t: "(" + ", ".join(f"{q:g}" for q in t) + ")"
    L = [("BUILD TABLE: do these in order, in part coordinates (mm)", True)]
    for i, g in enumerate(ST, 1): L.append((f"{i}. {'CUT' if g[0].cut else 'ADD'}  {g[0].label}: {step_text(g)}", False))
    L.append(("PLACEMENT: location, XYZ rotation in deg, parent frame", True))
    pl = [(p.link, p.loc, p.rot), *p.more]
    for q in pl: L.append((f"{q[0]}: loc {f(q[1])}  rot {f(q[2])}" + ("  mirrored in Y" if len(q) > 3 else ""), False))
    if p.link in ("shoulder", "jawL", "jawR") or p.link.startswith("arm"): L.append(("Left arm shown. Right arm: mirror each location and the mesh in Y.", False))
    if p.note: L += [("NOTES", True), (p.note, False)]
    if p.mat != "BUY": L.append(("General tolerance ISO 2768-mK; bearing seats as labelled; break edges 0.3; internal corners R3 min unless the function needs less.", False))
    fs = 7.2
    while True:
        rows = [(w, h) for t, h in L for w in textwrap.wrap(t, int(128/(fs*.176)), subsequent_indent="" if h else "    ")]
        lh = fs*.44
        if len(rows)*lh < 262 or fs < 3.4: break
        fs -= .15
    for t, h in rows: ax.text(x, y, t, fontsize=fs, weight="bold" if h else "normal", va="top", color=INK); y -= lh
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{pid}.pdf", dpi=300); fig.savefig(f"{OUT}/{pid}.png", dpi=170); plt.close(fig); return pid, round(fs, 2)


if __name__ == "__main__":
    ids = sys.argv[1:] or [i for i, p in rb.PARTS.items() if p.ops[0].kind != "tube"]        # cables, clips and the chain have no sheets
    with ProcessPoolExecutor(12) as ex:
        small = [r for r in ex.map(one, ids) if r[1] < 5]
    print(len(ids), "sheets; small text:", small)
