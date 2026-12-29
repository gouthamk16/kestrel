"""Assembly drawings: general arrangement, exploded views, sections, joint limits, workspace and wiring."""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import build as b, robot as rb, kinematics as k
from draw import *

OUT = os.path.join("..", "drawings", "assembly")
READY = dict(zip([f"j{i}" for i in range(1, 8)], rb.READY))
MESH = {}
ARM = [f"arm{i}_L" for i in range(1, 8)] + ["jawL_L", "jawR_L"]
NAME = {p.id: p.name for p in rb.P}
short = lambda pid: f"{pid}  {NAME[pid]}" if not pid.startswith("RS0") else f"{pid} actuator"


def q_of(v, lift=0, **kw):
    q = {f"{s}_{j}": np.radians(a) for s in ("left", "right") for j, a in v.items()}; q["lift"] = lift; q.update(kw); return q


def bodies(keep, q=None, root=None, move=None):
    """Placed meshes, optionally relative to a root frame and pushed apart by move(part id, frame)."""
    W = b.pose(q); out = []
    R0, t0 = W[root] if root else (np.eye(3), np.zeros(3))
    for i in b.instances():
        if not keep(i[0].id, i[1]) or move and i[0].mat == "CABLE": continue       # exploded views leave cables out
        if i[0].id not in MESH: MESH[i[0].id] = b.load(i[0].id)
        V, T = MESH[i[0].id]; V = b.placed(V, W, i); T = T[:, ::-1] if i[4] else T
        V = (V - t0) @ R0
        if move: V = V + np.array(move(i[0].id, i[1]), float)
        out.append((V, T, COL[i[0].color], i[0].id))
    return out


def show(ax, S, view, box, cap, clip=None, label=True, k_=None, col=None, px=None, fs=5):
    """Fit one view into a sheet box (x, y, w, h). Returns sheet origin and scale."""
    B = basis(view); lo, hi = S.box(B); x, y, w, h = box; e = hi - lo; k_ = k_ or min(w/e[0], h/e[1])
    at = np.array([x + w/2, y + h/2]) - (lo + hi)[:2]/2*k_
    R = S.render(view, px or min(9*k_, 1500/max(e[:2])), clip=clip); paint(ax, R, at, k_, shade=1 if clip is None else .45, hidden=False, lw=.32)
    names = [short(z[3]) for z in S.b]; pts = pick(R, at, k_, names) if label else {}
    if clip is not None:
        pts = {}
        for n, (i, L) in enumerate(S.cut(view, clip)):
            c = S.b[i][2]; hatch(ax, L, at, k_, i, face=tuple(.65 + .35*c))
            big = max(L, key=lambda p: abs(np.sum(p[:-1, 0]*p[1:, 1] - p[1:, 0]*p[:-1, 1]))); a = abs(np.sum(big[:-1, 0]*big[1:, 1] - big[1:, 0]*big[:-1, 1]))
            j = np.argmax(np.hypot(*np.diff(np.vstack([big, big[:1]]), axis=0).T)); m = (big[j] + big[(j+1) % len(big)])/2
            if label and (names[i] not in pts or a > pts[names[i]][0]): pts[names[i]] = (a, m*k_ + at)
    pts = {n: p for n, p in pts.items() if not n.startswith(("W-", "CH-"))}        # cables are listed in reference/harness.csv
    if label: balloons(ax, pts, col or (x - 6, x + w + 6, y + 2, y + h - 2), fs)
    if cap: ax.text(x + w/2, y - 4, cap, fontsize=6, ha="center", weight="bold", color=INK)
    return at, k_


def save(fig, no):
    os.makedirs(OUT, exist_ok=True); fig.savefig(f"{OUT}/{no}.pdf", dpi=300); fig.savefig(f"{OUT}/{no}.png", dpi=170); plt.close(fig); return no


ALL = lambda p, f: True


def a01():
    fig, ax = sheet("General arrangement", "A01", "Ready pose: J1 20, J2 10, J4 95, J6 -25 deg; lift 260 mm", "scale 1:10")
    S = Scene(bodies(ALL, q_of(READY, 260))); s = .1; m = {}
    for v, c, r in (("-X", 48, 0), ("-Y", 146, 0), ("+X", 240, 0), ("+Y", 338, 0), ("+Z", 146, 234), ("-Z", 253, 234)):
        lo, hi = S.box(basis(v)); w, h = (hi - lo)[:2]*s
        at, _ = show(ax, S, v, (c - w/2, (r - h/2) if v in ("+Z", "-Z") else 34, w, h), None, label=False, k_=s, px=1.0); m[v] = (lo, hi, at)
        nm = {"+X": "FRONT", "-X": "REAR", "-Y": "RIGHT SIDE", "+Y": "LEFT SIDE", "+Z": "TOP", "-Z": "UNDERSIDE"}[v]
        ax.text(c, (r - h/2 - 8) if v in ("+Z", "-Z") else 17, f"{nm}, {VIEW[v][3]}", fontsize=6.2, ha="center", weight="bold", color=INK)
    P = lambda v, x, y: np.array([x, y])*s + m[v][2]
    lo, hi, _ = m["+X"]; dim(ax, P("+X", lo[0], 0), P("+X", hi[0], 0), (0, -7), f"{hi[0]-lo[0]:.0f}")
    lo, hi, _ = m["-Y"]; dim(ax, P("-Y", lo[0], 0), P("-Y", hi[0], 0), (0, -7), f"{hi[0]-lo[0]:.0f}"); dim(ax, P("-Y", lo[0], 0), P("-Y", lo[0], hi[1]), (-9, 0), f"{hi[1]:.0f}")
    lo, hi, _ = m["+Y"]; x = hi[0]
    dim(ax, P("+Y", x, 0), P("+Y", x, rb.Z_LOW + 260), (7, 0), f"shoulder {rb.Z_LOW + 260} ({rb.Z_LOW} to {rb.Z_LOW + rb.TRAVEL})"); dim(ax, P("+Y", x, 0), P("+Y", x, 296), (13, 0), "deck 296")
    lo, hi, _ = m["+Z"]; dim(ax, P("+Z", -325, -325), P("+Z", -325, 325), (-7, 0), "base 650"); 
    mass = json.load(open("../analysis/perf_system.json"))["mass"]; eye = b.pose({"lift": rb.TRAVEL})["tilt"][1][2]
    ax.text(318, 262, f"Overall height {m['-Y'][1][1]:.0f} mm to the column cap.\nHead camera centre is {eye - rb.Z_LOW - rb.TRAVEL:.0f} mm above the shoulder line,\nso it reaches {eye:.0f} mm with the lift fully up.\nMass by calculation {mass:.1f} kg, fasteners not included.\nZ = 0 is the floor. X is forward, Y is the robot's left.", fontsize=6.4, va="top", color=INK, linespacing=1.5)
    return save(fig, "A01")


def a02():
    fig, ax = sheet("Robot, all visible parts named", "A02", "Ready pose, lift 260 mm")
    S = Scene(bodies(ALL, q_of(READY, 260)))
    show(ax, S, iso(1, -1.1, .55), (62, 24, 95, 245), "from front right, above", col=(56, 163, 24, 270), px=1.1)
    show(ax, S, iso(-1, 1.1, .5), (268, 24, 95, 245), "from rear left, above", col=(262, 369, 24, 270), px=1.1)
    return save(fig, "A02")


def a03():
    fig, ax = sheet("Joint frames and kinematic chain", "A03", "Zero pose. Every frame below is parallel to its parent unless a rotation is listed.")
    W = b.pose({}); B = basis(iso(1, -1.3, .5)); s = .13; at = np.array([92, 20]) + [0, 14]; P = lambda f: (B @ W[f][1])[:2]*s + at
    for n, (par, *_r) in b.FR.items():
        if par: ax.plot(*zip(P(par), P(n)), color=INK if not n.endswith("_R") else HID, lw=2.2, solid_capstyle="round", zorder=2)
    tcp = (B @ (W["arm7_L"][1] + [0, 0, -170]))[:2]*s + at; ax.plot(*zip(P("arm7_L"), tcp), color=INK, lw=2.2); ax.text(*(tcp + [2, -3]), "TCP", fontsize=6, color=RED)
    for a, c, t in ((0, RED, "X"), (1, "#1e8449", "Y"), (2, DIM, "Z")):
        o = np.array([26, 250.]); e = o + B[:2, a]*16; ax.annotate("", e, o, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2)); ax.text(*(o + B[:2, a]*20), t, color=c, fontsize=7, ha="center", va="center")
    lab = {"torso": "waist", "carriage": "lift", "pan": "head pan", "tilt": "head tilt", "arm3_L": "J1 J2 J3", "arm5_L": "J4 J5", "arm7_L": "J6 J7", "steer0": "steer 0", "wheel0": "drive 0"}
    for f, t in lab.items(): ax.plot(*P(f), "o", color=RED, ms=4, zorder=5); ax.text(*(P(f) + [2.5, 1.5]), t, fontsize=6.4, color=RED, zorder=6)
    LIM = {j: f"{a} to {c}" + (" mm" if j in ("lift", "jaw") else "") for j, (a, c) in rb.RANGE.items()}
    rows = [("frame", "parent", "origin in parent (mm)", "rot (deg)", "type", "axis", "joint", "limits")]
    for n, (par, org, e, typ, axv, jn) in b.FR.items():
        if n.endswith("_R") or n[-1] in "123" and n[:5] in ("mount", "steer", "wheel"): continue
        j = (jn or "").replace("left_", ""); lim = LIM.get(j[:3] if "jaw" in j else j, "")
        if j[:1] == "j" and j[1:].isdigit(): a = np.degrees(k.LIMITS[int(j[1]) - 1]); lim = f"{a[0]:.0f} to {a[1]:.0f}"
        rows.append((n, par or "", "(" + ", ".join(f"{q:g}" for q in org) + ")", "" if not any(e) else f"Z {e[2]:g}", typ, "" if axv is None else "(" + ", ".join(f"{q:g}" for q in axv) + ")", j, lim))
    X = (186, 212, 240, 280, 297, 322, 344, 372); y = 268
    for i, r in enumerate(rows):
        for x, t in zip(X, r): ax.text(x, y, t, fontsize=6.1, weight="bold" if not i else "normal", color=INK)
        y -= 6.1
    ax.text(186, y - 4, "Right arm: negate the Y of every origin, reverse the shoulder rotation, and flip the X and Z components of each\nrotation axis. The same joint numbers then give the mirrored pose.\n"
            "mount1..3 and steer1..3 sit at (205,-205), (-205,205), (-205,-205). TCP is (0, 0, -170) in arm7; fingertips end at -178.\n"
            "Euler angles are XYZ order, as in Blender. J1, J2, J3 meet at one point; so do J6 and J7. J4 lies on the straight line\nbetween them. That gives a closed-form inverse solution with one free elbow swivel angle.", fontsize=6.3, va="top", color=INK, linespacing=1.5)
    return save(fig, "A03")


LEFT = lambda p, f: f in ARM or f == "shoulder_L"


def a04():
    fig, ax = sheet("Left arm assembly", "A04", "Zero pose, drawn in the shoulder frame (sweep removed). Right arm is the mirror.", "scale 1:4")
    S = Scene(bodies(LEFT, {}, "shoulder_L")); s = .25; O = {}
    for v, c in (("-X", 62), ("-Y", 142), ("+X", 222), ("+Y", 302)):
        lo, hi = S.box(basis(v)); w, h = (hi - lo)[:2]*s; O[v] = show(ax, S, v, (c - w/2, 30, w, h), None, label=False, k_=s, px=2.6)[0]; ax.text(c, 20, VIEW[v][3], fontsize=6.2, ha="center", weight="bold")
        for z in (0, -310, -590, -760): ax.plot([c - w/2 - 3, c + w/2 + 3], [O[v][1] + z*s]*2, color=RED, lw=.3, dashes=(8, 2, 2, 2), zorder=6)
    x = 342
    for z0, z1, t in ((0, -310, "upper arm 310"), (-310, -590, "forearm 280"), (-590, -760, "hand 170"), ): dim(ax, (x, O["+Y"][1] + z1*s), (x, O["+Y"][1] + z0*s), (6, 0), t)
    dim(ax, (x, O["+Y"][1] - 760*s), (x, O["+Y"][1]), (15, 0), "shoulder to TCP 760")
    for z, t in ((0, "J1 pitch, J2 roll, J3 yaw"), (-310, "J4 elbow, J5 forearm roll"), (-590, "J6 wrist pitch, J7 wrist yaw"), (-760, "TCP")): ax.text(364, O["+Y"][1] + z*s, t, fontsize=6.4, color=RED, va="center")
    return save(fig, "A04")


def explode(p, f):
    """Hand-tuned separation of the arm for the exploded view, in shoulder axes."""
    base = {"shoulder_L": (0, -150, 0), "arm1_L": (-90, -60, 0), "arm2_L": (60, 0, -20), "arm3_L": (0, 0, -170), "arm4_L": (0, 0, -330), "arm5_L": (0, 0, -470), "arm6_L": (0, 0, -640), "arm7_L": (0, 0, -760), "jawL_L": (0, 0, -900), "jawR_L": (0, 0, -900)}[f]
    y = {("UA-02", 3): -110, ("RS06", 3): -45, ("UA-04", 3): 70, ("BL-425-25", 3): 135, ("UA-03", 3): 200, ("BR-6805", 3): 0, ("UA-07", 3): 0, ("UA-05", 4): 90,
         ("FA-03", 5): -120, ("RS02", 5): -60, ("FA-05", 5): 60, ("BL-400-15", 5): 115, ("FA-04", 5): 175, ("WR-03", 6): 80}
    n = int(f[3]) if f.startswith("arm") else 0; d = np.array(base, float); d[1] += y.get((p, n), 0)
    if p in ("UA-07", "FA-07"): d[0] -= 150
    if (p, n) in (("RS04", 1),): d[0] -= 10
    if p == "RS03": d[2] -= 60
    if (p, n) == ("RS02", 4): d[2] -= 70
    if (p, n) == ("RS02", 6): d[0] += 90
    if (p, n) == ("WR-02", 7): d[0] += 150
    if p in ("GR-08", "SN-D405"): d += (230 if p == "GR-08" else 270, 0, 0)
    if p == "RS05": d[2] -= 60
    if p in ("GR-01", "RL-MGN9"): d[2] -= 90
    if p == "GR-09": d[2] -= 78
    if p == "GR-03": d[2] -= 110
    if p == "GR-02": d[2] -= 40
    if f.startswith("jaw"): d[2] += {"RL-MGN9C": 0, "GR-04": -20, "GR-05": -60, "GR-06": -100, "GR-07": -100}[p]; d[1] += (1 if f == "jawL_L" else -1)*(20 + (30 if p == "GR-06" else 0))
    return d


def a05():
    fig, ax = sheet("Left arm, exploded", "A05", "Parts pushed apart along their assembly directions. Distances are not dimensions.")
    S = Scene(bodies(LEFT, {}, "shoulder_L", explode)); show(ax, S, iso(1, -1.15, .45), (90, 16, 240, 256), None, col=(66, 354, 20, 270), px=.9, fs=6)
    return save(fig, "A05")


def section_sheet(no, title, sub, items):
    fig, ax = sheet(title, no, sub)
    for keep, q, root, view, clip, box, cap, col in items: show(ax, Scene(bodies(keep, q, root)), view, box, cap, clip=clip, col=col, fs=5.6)
    return save(fig, no)


def a06():
    up = lambda p, f: f in ("arm3_L", "arm4_L") and p != "RS02" and p != "UA-01"
    return section_sheet("A06", "Elbow drive and elbow joint", "RS06 drives a 24T:48T belt, 2:1. Sections pass through the joint centre.", [
        (up, {}, "arm3_L", "+X", 0, (70, 24, 95, 245), "section at x = 0, from +X", None),
        (lambda p, f: f in ("arm3_L", "arm4_L"), {"left_j4": np.radians(90)}, "arm3_L", "+Y", None, (255, 150, 90, 118), "belt side, elbow at 90 deg", None),
        (lambda p, f: f in ("arm3_L", "arm4_L"), {"left_j4": np.radians(120)}, "arm3_L", "-Y", None, (255, 24, 90, 112), "motor side, elbow at the 120 deg limit", None)])


def a07():
    fo = lambda p, f: f in ("arm5_L", "arm6_L", "arm7_L", "jawL_L", "jawR_L") and p != "FA-02"
    return section_sheet("A07", "Wrist and forearm", "RS02 drives J6 through a 32T:32T belt. J7 is direct.", [
        (fo, {}, "arm5_L", "+X", 0, (70, 24, 95, 245), "section at x = 0, from +X", None),
        (fo, {}, "arm5_L", "-Y", 0, (262, 24, 90, 245), "section at y = 0, from -Y", None)])


def a08():
    sh = lambda p, f: f in ("shoulder_L", "arm1_L", "arm2_L")
    fig, ax = sheet("Shoulder", "A08", "J1 pitch, J2 roll and J3 upper-arm yaw meet at one point")
    show(ax, Scene(bodies(sh, {}, "shoulder_L")), "+Z", (62, 150, 110, 118), "section at z = 0, from +Z", clip=0, fs=5.6)
    show(ax, Scene(bodies(sh, {}, "shoulder_L")), "-Y", (62, 24, 110, 112), "section at y = 0, from -Y", clip=0, fs=5.6)
    bm = lambda p, f: f in ("carriage", "shoulder_L", "shoulder_R", "arm1_L", "arm1_R", "arm2_L", "arm2_R")
    at, s = show(ax, Scene(bodies(bm, {}, "carriage")), "+Z", (250, 160, 130, 100), "both shoulders on the beam, from +Z", label=False)
    for y in (220, -220): ax.plot([at[0] + 110*s], [at[1] + y*s], "+", color=RED, ms=9, zorder=9)
    dim(ax, at + np.array([110, -220])*s, at + np.array([110, 220])*s, (42, 0), "shoulder centres 440"); ax.text(at[0] + 118*s, at[1], "sweep 20 deg each side;\ncentres 110 mm ahead\nof the waist axis", fontsize=5.8, color=RED, zorder=9)
    show(ax, Scene(bodies(bm, {}, "carriage")), iso(1, -1, .6), (244, 26, 130, 112), "same group, from front right", fs=5.6)
    return save(fig, "A08")


def a09():
    g = lambda p, f: f in ("arm7_L", "jawL_L", "jawR_L"); fig, ax = sheet("Gripper and wrist camera", "A09", "Rack-and-pinion parallel jaw, 0 to 90 mm opening")
    o = {"left_jaw_a": 45., "left_jaw_b": 45.}; C, O = Scene(bodies(g, {}, "arm7_L")), Scene(bodies(g, o, "arm7_L"))
    at, s = show(ax, O, "+X", (62, 165, 100, 95), "open, from +X", fs=5.6); dim(ax, at + np.array([-45, -178])*s, at + np.array([45, -178])*s, (0, -7), "90 opening"); 
    show(ax, C, "+X", (270, 165, 90, 95), "closed, from +X", label=False)
    show(ax, O, "-Z", (50, 30, 125, 108), "open, from below", fs=5.6, col=(48, 178, 32, 136))
    up = {"WR-02": 60, "RS05": 25, "GR-02": 0, "GR-01": -30, "RL-MGN9": -55, "GR-09": 0, "GR-03": -45, "RL-MGN9C": -85, "GR-04": -105, "GR-05": -140, "GR-06": -175, "GR-07": -175, "GR-08": 60, "SN-D405": 60}
    E = bodies(g, o, "arm7_L", lambda p, f: ((60 if p in ("GR-08", "SN-D405") else 0) + (40 if p == "SN-D405" else 0), (45 if f == "jawL_L" else -45)*(p == "GR-07") , up[p]))
    show(ax, Scene(E), iso(1, -1.1, .4), (262, 24, 95, 125), "exploded", fs=5.6)
    return save(fig, "A09")


def a10():
    t = lambda p, f: f in ("torso", "carriage"); fig, ax = sheet("Torso and lift", "A10", "520 mm belt lift with 200 N spring assist. Carriage drawn at 260 mm.")
    S = Scene(bodies(t, {"lift": 260.}, "torso"))
    show(ax, S, "-Y", (62, 24, 60, 245), "section at y = 0, from -Y", clip=0, fs=5.6)
    at, s = show(ax, S, "+X", (192, 24, 60, 245), "from the front (+X)", fs=5.6)
    show(ax, S, iso(-1, -1, .5), (318, 24, 55, 245), "from the rear", label=False)
    for z, tx in ((720, "low 720"), (980, "drawn 980"), (1240, "high 1240")): ax.plot([285, 312], [at[1] + z*s]*2, color=DIM, lw=.5); ax.text(286, at[1] + z*s + 1, f"shoulder {tx}", fontsize=5.6, color=DIM)
    return save(fig, "A10")


def a11():
    w = lambda p, f: f in ("base", "torso") and not p.startswith(("TS-04", "TS-06", "TS-07", "TS-08", "TS-09", "TS-10", "TS-12", "RL", "BL", "SP", "SN", "EL-EST"))
    return section_sheet("A11", "Waist bearing and base, section", "RS04 turns the column directly; the RB12016 crossed roller takes the bending load.", [
        (lambda p, f: w(p, f) and not (p == "RS06" and f == "torso"), {}, "base", "-Y", 0, (55, 150, 310, 112), "section at y = 0, from -Y", (50, 372, 150, 268)),
        (lambda p, f: p in ("TS-01", "TS-02", "TS-03", "TS-13", "TS-14", "BR-RB12016", "BS-01") or p == "RS04" and f == "base", {}, "base", "-X", 0, (90, 24, 240, 100), "waist only, section at x = 0, from -X", (80, 340, 24, 128))])


def a12():
    fig, ax = sheet("Base layout", "A12", "Open deck, four powered casters, steer axes at (\u00b1205, \u00b1205), trail 30 mm")
    n = lambda p, f: f == "base" or f[:5] in ("mount", "steer", "wheel"); lid = lambda p, f: n(p, f) and p not in ("EL-THOR", "EL-CLIP", "BS-05", "SN-MID360", "EL-ESTOP", "CM-13")
    at, s = show(ax, Scene(bodies(lid, {}, "base")), "+Z", (62, 140, 128, 128), "computer, stands and belt guards removed, from +Z (front is to the right)", fs=5.6); show(ax, Scene(bodies(n, {}, "base")), "-Z", (270, 140, 128*.9, 128), "underside, from -Z", label=False)
    dim(ax, at + np.array([-205, 330])*s, at + np.array([205, 330])*s, (0, 5), "410 between steer axes")
    show(ax, Scene(bodies(n, {}, "base")), "+X", (40, 30, 110, 78), "front", label=False); show(ax, Scene(bodies(n, {}, "base")), iso(1, -1, .7), (225, 24, 130, 100), "all parts", fs=5.6)
    return save(fig, "A12")


def a13():
    c = lambda p, f: f in ("mount0", "steer0", "wheel0"); fig, ax = sheet("Powered caster module, 4 off", "A13", "Floor is z = 0 and the origin is on the steer axis")
    S = Scene(bodies(c, {}, "steer0")); at, s = show(ax, S, "-Y", (66, 24, 80, 245), None, label=False, px=5)
    dim(ax, at + np.array([-30, 0])*s, at + np.array([0, 0])*s, (0, -5), "trail 30"); dim(ax, at + np.array([-105, 0])*s, at + np.array([-105, 283.5])*s, (-8, 0), "283.5"); ax.text(106, 14, "from -Y", fontsize=6, weight="bold", ha="center")
    show(ax, S, "+X", (182, 24, 62, 245), "section at x = 0, from +X", clip=0, fs=5.6, col=(176, 250, 24, 268))
    dz = {"CM-06": -60, "CM-05": -60, "RS06": 0, "CM-01": 40, "CM-10": 0, "CM-11": 0, "CM-12": -60, "BR-6902": 0, "CM-02": 90, "CM-07": 140, "BR-RB5013": 170, "CM-03": 220, "CM-04": 220, "RS02": 260, "CM-08": 300, "CM-09": 300, "BL-STEER": 340, "CM-14": 340, "CM-13": 400, "EL-SLIP": 450}
    show(ax, Scene(bodies(c, {}, "steer0", lambda p, f: (0, {"CM-06": 90, "CM-05": 40, "CM-12": 130, "BR-6902": 170, "CM-11": 200, "RS06": -40, "CM-10": -90}.get(p, 0), dz.get(p, 0) if p not in ("CM-05", "CM-06", "CM-12") else 0))), iso(1, 1.2, .4), (308, 24, 58, 245), "exploded", fs=5.6)
    return save(fig, "A13")


def a14():
    h = lambda p, f: f in ("pan", "tilt") or p in ("HD-01",) or p == "RS05" and f == "carriage"
    fig, ax = sheet("Head", "A14", "Pan and tilt, each direct on an RS05. Origin is the carriage frame."); S = Scene(bodies(h, {}, "carriage"))
    show(ax, S, "-Y", (62, 24, 80, 245), "from -Y", fs=5.6); show(ax, S, "+X", (190, 60, 90, 170), "from +X", label=False); show(ax, S, iso(1, -1, .5), (318, 40, 62, 210), "from front right", label=False)
    return save(fig, "A14")


def a15():
    fig, ax = sheet("Joint range, both ends of every arm joint", "A15", "Top row is the lower limit, bottom row the upper limit. Limits come from the collision sweeps.")
    keep = lambda p, f: f in ARM or f in ("shoulder_L", "carriage"); V = {1: "+Y", 2: "+X", 3: "+Z", 4: "+Y", 5: "-Z", 6: "+Y", 7: "+X"}
    for i, n in enumerate(("shoulder pitch", "shoulder roll", "upper-arm yaw", "elbow", "forearm roll", "wrist pitch", "wrist yaw")):
        for j, a in enumerate(np.degrees(k.LIMITS[i])):
            q = {f"left_j{i+1}": np.radians(a)}
            if i == 2: q["left_j4"] = np.radians(90)
            if i == 4: q["left_j6"] = np.radians(60)
            kp = keep if i < 4 else (lambda p, f: f in ARM[3:])
            x = 14 + i*57.5; show(ax, Scene(bodies(kp, q, "carriage")), V[i+1], (x, 150 - j*122, 46, 104), f"J{i+1} = {a:.0f} deg, {VIEW[V[i+1]][3].split('  ')[0]}", label=False, px=1.3)
        ax.text(14 + i*57.5 + 23, 268, f"J{i+1} {n}", fontsize=7, weight="bold", ha="center")
    ax.text(210, 13, "J3 views have the elbow at 90 deg, and J5 views the wrist at 60 deg, so the rotation can be seen.", fontsize=6, ha="center")
    return save(fig, "A15")


def a16():
    fig, ax = sheet("Reach and payload", "A16", "Calculated from the kinematics and the modelled masses. Not measured.")
    rng = np.random.default_rng(3); q = rng.uniform(k.LIMITS[:, 0], k.LIMITS[:, 1], (400000, 7)); P = k.fk(q, k.RS)[0]
    g = lambda r, t, x, y: (lambda a: (a.set_title(t, fontsize=8, loc="left"), a.set_xlabel(x, fontsize=7), a.set_ylabel(y, fontsize=7), a.tick_params(labelsize=6), a.grid(lw=.3, alpha=.5), a)[-1])(fig.add_axes(r))
    a = g([.06, .53, .26, .35], "Side: both shoulder heights", "x forward of waist axis (m)", "height (m)")
    m = np.abs(P[:, 1] - .22) < .06
    for z, c, t in ((.72, "#2a6f97", "lift down"), (1.24, "#e08e2b", "lift up")): a.plot(P[m, 0], P[m, 2] + z, ".", ms=.7, color=c, alpha=.35, label=t)
    a.axhline(0, color=INK, lw=1); a.add_patch(plt.Rectangle((-.325, .04), .65, .256, fc="#ddd", ec=INK, lw=.6)); a.legend(fontsize=6, markerscale=12, loc="upper left"); a.set_aspect("equal"); a.set_ylim(-.15, 2.1)
    a = g([.37, .53, .26, .35], "Top: overlap of both hands at bench height", "x (m)", "y left (m)"); m = np.abs(P[:, 2] + .15) < .06
    for s, c, t in ((1, "#2a6f97", "left"), (-1, "#e08e2b", "right")): a.plot(P[m, 0], s*P[m, 1], ".", ms=.7, color=c, alpha=.35, label=t)
    a.add_patch(plt.Rectangle((-.325, -.325), .65, .65, fc="none", ec=INK, lw=.6)); a.legend(fontsize=6, markerscale=12, loc="upper left"); a.set_aspect("equal")
    L = json.load(open("../analysis/perf_load.json")); a = g([.69, .55, .27, .31], "Payload each arm can hold continuously", "horizontal reach from shoulder (m)", "payload per hand (kg)")
    a.plot([L[p]["reach"] for p in L], [float(p) for p in L], "-o", color="#2a6f97", ms=4); a.set_xlim(.35, .8)
    H = np.array(json.load(open("../analysis/perf_swing_ground_nominal.json"))["nominal"]["history"]); t = H[:, 0]
    a = g([.06, .08, .26, .33], "Fastest arm swing, hand speed", "time (s)", "TCP speed (m/s)"); a.plot(t, H[:, 10], color=RED)
    a = g([.37, .08, .26, .33], "Same swing, joint speeds", "time (s)", "rad/s")
    for i, n, c in ((4, "J1", "#2a6f97"), (5, "J4", "#e08e2b"), (6, "J6", "#1e8449")): a.plot(t, H[:, i], label=n, color=c)
    a.legend(fontsize=6); a = g([.69, .08, .27, .33], "Same swing, joint torques", "time (s)", "N m")
    for i, n, c in ((7, "J1", "#2a6f97"), (8, "J4", "#e08e2b"), (9, "J6", "#1e8449")): a.plot(t, H[:, i], label=n, color=c)
    a.legend(fontsize=6); return save(fig, "A16")


def a17():
    fig, ax = sheet("Power and control wiring", "A17", "One CAN bus carries at most four actuators")
    def bx(x, y, w, h, t, c="#eef3f7", fs=6.4): ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec=INK, lw=.7, zorder=3)); ax.text(x + w/2, y + h/2, t, fontsize=fs, ha="center", va="center", zorder=4, linespacing=1.4)
    ln = lambda pts, c=DIM, lw=1: ax.plot(*zip(*pts), color=c, lw=lw, zorder=2)
    bx(14, 225, 52, 34, "Battery\n13S 48 V nom., 30 Ah\n54.6 V max, 100 A fuse", "#fbe3cc"); bx(80, 225, 50, 34, "E-stop loop + contactor\npre-charge\nbrake resistor clamp 56 V", "#fbe3cc"); bx(144, 225, 50, 34, "48 V distribution\n1 x 25 A fuse per arm,\nlift, waist; 4 x 15 A base", "#fbe3cc")
    ln([(66, 242), (80, 242)], RED, 2); ln([(130, 242), (144, 242)], RED, 2); bx(144, 185, 50, 24, "DC-DC, always on\n24 V 240 W", "#fbe3cc"); ln([(73, 242), (73, 197), (144, 197)], RED, 1.2)
    bx(14, 120, 70, 50, "Jetson AGX Thor\npolicy, vision, planning\n10 to 50 Hz actions out", "#dcebdc", 7); bx(110, 120, 78, 50, "Real-time controller\n500 Hz loop, 7 x CAN 1 Mbit/s\ninterpolation, limits, collision, tipping,\nwatchdog 50 ms", "#dcebdc", 6.6)
    ln([(84, 145), (110, 145)], "#1e8449", 2); ax.text(97, 148, "Ethernet", fontsize=5.6, ha="center"); ln([(169, 185), (169, 177), (49, 177), (49, 170)], RED, 1); ln([(149, 177), (149, 170)], RED, 1)
    bx(14, 70, 70, 34, "D455 head, 2 x D405 wrist: USB 3\nMid-360 lidar: Ethernet", "#eee8f5"); ln([(49, 104), (49, 120)], "#6c3483", 1.5); bx(110, 70, 78, 34, "IMU on chassis, 1 kHz\nE-stop, lift end switches, brake outputs", "#eee8f5"); ln([(149, 104), (149, 120)], "#6c3483", 1.5)
    buses = [("CAN 0", "left J1 RS04, J2 RS04, J3 RS03, J4 RS06"), ("CAN 1", "left J5 RS02, J6 RS02, J7 RS02, grip RS05"), ("CAN 2", "right J1 RS04, J2 RS04, J3 RS03, J4 RS06"), ("CAN 3", "right J5 RS02, J6 RS02, J7 RS02, grip RS05"),
             ("CAN 4", "waist RS04, lift RS06, pan RS05, tilt RS05"), ("CAN 5", "front casters: 2 drive RS06, 2 steer RS02"), ("CAN 6", "rear casters: 2 drive RS06, 2 steer RS02")]
    for i, (n, t) in enumerate(buses): y = 235 - i*28; bx(262, y, 140, 18, f"{n}:  {t}", "#e3eef8", 6.8); ln([(188, 145), (225, 145), (225, y + 9), (262, y + 9)]); ln([(194, 242), (244, 242), (244, y + 5), (262, y + 5)], RED, .7)
    ax.text(14, 52, "Bus load: 4 nodes x (command + reply) x 500 Hz x about 0.15 ms per extended frame = 60 %.\nEach drive closes its own torque, damping and stiffness loop, so a late frame holds the last safe set-point, and the watchdog then damps to a stop.\nArm harness: 48 V pair 14 AWG to the elbow and 18 AWG to the hand, CAN twisted pair, USB 3. Service loops sit at J1, J3 and J5; those joints are limited, so no arm slip rings are needed.\nEach steer axis turns without limit through a slip ring (EL-SLIP). Cable routes, lengths, gauges, fuses and connectors are in reference/harness.csv.", fontsize=6.6, va="top", linespacing=1.7)
    return save(fig, "A17")


if __name__ == "__main__":
    jobs = sys.argv[1:] or [f"a{i:02d}" for i in range(1, 18)]
    with ProcessPoolExecutor(12) as ex:
        for j, r in [(j, ex.submit(globals()[j])) for j in jobs]:
            try: r.result()
            except Exception as e: print(j, "FAILED", type(e).__name__, e)
    print(len(jobs), "assembly sheets")
