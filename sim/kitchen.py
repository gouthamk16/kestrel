"""The home's second version: the store room is a kitchen with a drawer and cupboard that open, a sink, a dish rack, a bin, dishes that get dirty, and a robot vacuum."""
import functools
import mujoco
import numpy as np
import scene
from scene import G, SEEN, SOLID, yaw

TOP, FRONT, WALL = .90, -1.60, -2.20                                    # worktop height, cupboard fronts and the wall behind them, m
SINK = (-4.89, -4.39, -2.06, -1.70); FLOOR = .72                        # basin x and y limits, and its bottom
RACK, SLOT = (-3.85, -1.84), .05                                        # middle of the dish rack, and the gap between its wires
BIN = (-2.42, -1.05, .15, .42)                                          # x, y, radius, height
LARDER = (-4.45, -3.55, 1.84); SHELVES = (.80, 1.12, 1.44, 1.76)        # x limits, front, and shelf heights
DRAWER = (-5.79, -5.09, .775)                                           # x limits and handle height of the drawer that opens
LIP = (.078, .112, .032, .036)                                          # a plate's rim: inner and outer radius, and their heights
SPOTS = np.array([(.0, .0), (.036, .012), (-.020, .034), (-.030, -.022), (.018, -.038)])      # where dirt sticks to a plate
SCANNED = {"milk_can": scene.OBJECTS["milk_can"], "salt_box": (.40, .4), "tin_can": (.06, .4)}      # mass kg, sliding friction
PLACES = {"worktop": "along the wall at y -2.2, top 0.90 high, front edge at y -1.58; from x -6.32 stove, drawers, sink, dish rack, to x -2.59",
          "cutlery drawer": f"top drawer at x {DRAWER[0]} to {DRAWER[1]}; its handle is a level bar at z {DRAWER[2]}, y {FRONT + .04:.2f}; it slides out toward +y",
          "sink": f"basin x {SINK[0]} to {SINK[1]}, y {SINK[2]} to {SINK[3]}, bottom {FLOOR}; the tap stands behind it",
          "dish rack": f"middle ({RACK[0]}, {RACK[1]}) on the worktop; plates stand upright in it, edge-on to someone facing the wall, {SLOT} apart",
          "food cupboard": f"x {LARDER[0]} to {LARDER[1]}, front y {LARDER[2]}, shelves at {SHELVES}; two doors hinged at the outer sides, upright bar handles 0.06 either side of the middle at z 1.05 to 1.25",
          "bin": f"open top, middle ({BIN[0]}, {BIN[1]}), radius {BIN[2]}, {BIN[3]} high"}
SCENERY = [e for e in scene.SCENERY if e[1] > scene.MID and not (.4 < e[1] < 1.3 and .7 < e[3] < .9)] + [
    ("stove", -6.058, -1.885, 0, 180, "box"), ("pot", -5.95, -1.98, TOP, 160, "hull"), ("microwave", -2.88, -1.96, TOP, 180, "box"), ("bananas", -3.33, -1.98, TOP, 35, "hull"), ("jug", -5.35, -2.02, TOP, 200, "hull"), ("cleaner", -4.22, -2.09, TOP, 60, "hull"),
    ("cake", -5.62, -1.93, TOP, 20, "hull"), ("tin", -3.72, 2.02, 1.44, 20, "hull"), ("teapot", -4.20, 2.02, 1.44, 200, "hull"), ("books", -4.05, 2.03, 2.10, 0, "box"), ("plant", -3.68, 2.02, 2.10, 0, "hull"),
    ("cabinet", -6.13, .60, 0, 90, "box"), ("plant", -6.24, 1.45, .68, 10, "hull"), ("books", -6.27, -.15, .68, 90, "box"), ("clock", -6.374, .60, 1.45, 90, None), ("chair", -2.62, 1.75, 0, 40, "box"), ("lamp", -4.2, .1, 1.98, 0, None)]


# ---- shapes ----
def solid(s, name, V, N, T, F):
    if s.mesh(name): return name
    V, N, T, F = (np.asarray(a) for a in (V, N, T, F)); A = V[F]; C = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]); flip = np.einsum("ij,ij->i", C, N[F].mean(1)) < 0; F = np.where(flip[:, None], F[:, ::-1], F)[np.linalg.norm(C, axis=1) > 1e-12].ravel().tolist()
    s.add_mesh(name=name, uservert=V.ravel(), usernormal=N.ravel(), usertexcoord=T.ravel(), userface=F, userfacenormal=F, userfacetexcoord=F, inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL, maxhullvert=60); return name


def block(lo, hi, tile=1., r=.002):
    """A box with softened edges, its texture at true scale."""
    lo, hi = np.array(lo, float), np.array(hi, float); V, N, T, F, at = [], [], [], [], {}; r = min(r, (hi - lo).min()/2.01)
    for ax in range(3):
        u, w = [(1, 2), (0, 2), (0, 1)][ax]
        for sg in (0, 1):
            for su, sw in np.ndindex(2, 2):
                p = np.zeros(3); c = np.zeros(3, int); c[[ax, u, w]] = sg, su, sw; p[ax] = (lo, hi)[sg][ax]
                for k, e in ((u, su), (w, sw)): p[k] = (lo[k] + r, hi[k] - r)[e]
                at[ax, tuple(c)] = len(V); V.append(p); N.append(np.eye(3)[ax]*(2*sg - 1)); T.append((p[u]/tile, -p[w]/tile))
            q = [at[ax, tuple(np.insert([su, sw], ax, sg))] for su, sw in ((0, 0), (1, 0), (1, 1), (0, 1))]; F += [q[:3], [q[0], q[2], q[3]]]
    for a, b, c in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        for sa, sb in np.ndindex(2, 2):
            e = [np.zeros(3, int), np.zeros(3, int)]; e[0][[a, b, c]] = sa, sb, 0; e[1][[a, b, c]] = sa, sb, 1; q = [at[a, tuple(e[0])], at[a, tuple(e[1])], at[b, tuple(e[1])], at[b, tuple(e[0])]]; F += [q[:3], [q[0], q[2], q[3]]]
    F += [[at[ax, c] for ax in range(3)] for c in np.ndindex(2, 2, 2)]; return V, N, T, F


def lathe(profile, n=56):
    """An outline (radius, height) turned about z, drawn from the underside round to the top. Corners sharper than 45 degrees stay crisp."""
    P = np.array(profile, float); d = np.diff(P, axis=0); m = np.stack([d[:, 1], -d[:, 0]], 1)/np.linalg.norm(d, axis=1)[:, None]; V, N, T, F = [], [], [], []; a = np.linspace(0, 2*np.pi, n + 1); c, s = np.cos(a), np.sin(a)
    for i in range(len(d)):
        for p, j in ((P[i], i - 1), (P[i + 1], i + 1)):
            v = m[i] + m[j] if 0 <= j < len(d) and m[i] @ m[j] > .7 else m[i]; v = v/np.linalg.norm(v)
            V += np.stack([p[0]*c, p[0]*s, np.full(n + 1, p[1])], 1).tolist(); N += np.stack([v[0]*c, v[0]*s, np.full(n + 1, v[1])], 1).tolist(); T += np.stack([a, np.full(n + 1, p[1])], 1).tolist()
        o = 2*i*(n + 1); F += [f for k in range(n) for f in ([o + k, o + k + 1, o + n + 1 + k], [o + k + 1, o + n + 2 + k, o + n + 1 + k])]
    return V, N, T, F


def sweep(path, a, b, side=(0, 1, 0), dish=0, n=14):
    """An oval bar along a path that lies flat to `side`. a: half width along side, b: half thickness, dish: how far the edges curl up."""
    P = np.array(path, float); k = len(P); a, b, dish = (np.broadcast_to(np.asarray(v, float), k) for v in (a, b, dish)); t = np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; side = np.array(side, float); up = np.cross(t, side); g = np.linspace(0, 2*np.pi, n + 1); c, s = np.cos(g), np.sin(g)
    P = np.vstack([P[:1], P, P[-1:]]); a, b, dish = (np.r_[v[0]*z, v, v[-1]*z] for v, z in ((a, .01), (b, .01), (dish, 0))); up, t = np.vstack([up[:1], up, up[-1:]]), np.vstack([-t[:1], t*0, t[-1:]])
    V = P[:, None] + (a[:, None]*c)[..., None]*side + (b[:, None]*s + dish[:, None]*c*c)[..., None]*up[:, None]; N = (c/np.maximum(a, 1e-5)[:, None])[..., None]*side + (s/np.maximum(b, 1e-5)[:, None])[..., None]*up[:, None]; N[0], N[-1] = t[0], t[-1]; N /= np.linalg.norm(N, axis=2, keepdims=True)
    T = np.stack(np.broadcast_arrays(g/6, np.arange(k + 2)[:, None]/9), 2); i, j = np.meshgrid(np.arange(k + 1), np.arange(n), indexing="ij"); q = i*(n + 1) + j; F = np.concatenate([np.stack([q, q + 1, q + n + 1], 2), np.stack([q + 1, q + n + 2, q + n + 1], 2)]).reshape(-1, 3); return V.reshape(-1, 3), N.reshape(-1, 3), T.reshape(-1, 2), F


def arc(points, r=.02):
    """A path with its corners rounded."""
    P = np.array(points, float); out = [P[0]]
    for a, b, c in zip(P, P[1:], P[2:]): u, v = b + r*(a - b)/np.linalg.norm(a - b), b + r*(c - b)/np.linalg.norm(c - b); out += [(1 - t)**2*u + 2*t*(1 - t)*b + t*t*v for t in np.linspace(0, 1, 6)]
    return np.array([*out, P[-1]])


# ---- putting it together ----
PLAIN = dict(steel=((.72, .72, .73), .28, 1), brushed=((.86, .86, .87), .42, .75), chrome=((.82, .83, .84), .08, 1), iron=((.10, .10, .11), .45, 1), cream=((.80, .78, .72), .38, 0), shade=((.24, .22, .20), .7, 0), glaze=((.90, .89, .85), .12, 0), rim=((.09, .16, .30), .15, 0), clay=((.16, .33, .36), .22, 0), paper=((.88, .87, .84), .9, 0),
             scourer=((.05, .22, .09), .95, 0), foam=((.86, .66, .12), .95, 0), sauce=((.36, .045, .012), .3, 0), gravy=((.16, .075, .025), .4, 0), white=((.84, .84, .85), .3, 0), black=((.02, .02, .022), .25, 0), light=((.1, .9, .4), .3, 0))      # colour, roughness, metal
TILE = dict(kitchen_wood=.6, terrazzo_tiles=2., long_white_tiles=1.27)      # metres per repeat


class Maker:
    """Adds the looks and the contact shape of a part together. With looks off only the contact shapes are made."""
    def __init__(self, s, looks): self.s, self.looks, self.count = s, looks, 0

    def paint(self, mat):
        if mat in PLAIN and not self.s.material(mat): c, r, m = PLAIN[mat]; self.s.add_material(name=mat, rgba=[*c, 1], roughness=r, metallic=m)
        return mat

    def look(self, body, shape, mat, name=None, pos=(0, 0, 0), quat=(1, 0, 0, 0)):
        if not self.looks: return
        self.count += 1; body.add_geom(type=G.mjGEOM_MESH, meshname=solid(self.s, name or f"kitchen_{self.count}", *shape), material=self.paint(mat), **SEEN, pos=pos, quat=quat)

    def box(self, body, lo, hi, mat, touch=True, r=.002, **k):
        lo, hi = np.array(lo, float), np.array(hi, float); self.look(body, block(lo, hi, TILE.get(mat, 1), r), mat)
        if touch: body.add_geom(type=G.mjGEOM_BOX, size=(hi - lo)/2, pos=(hi + lo)/2, **(SOLID | k))

    def bar(self, body, points, r, mat, side, bend=.02, **k):
        self.look(body, sweep(arc(points, bend), r, r, side), mat)
        for a, b in zip(points, points[1:]): body.add_geom(type=G.mjGEOM_CAPSULE, fromto=[*a, *b], size=[r, 0, 0], **(SOLID | k))


def ring(body, n, r0, r1, z0, z1, thick, mass, **k):
    """Contact slabs round a cone between two radii."""
    run = np.array([r1 - r0, z1 - z0]); t = -np.arctan2(run[1], run[0])/2; r = (r0 + r1)/2
    for i in range(n): a = 2*np.pi*i/n; body.add_geom(type=G.mjGEOM_BOX, size=[np.hypot(*run)/2, np.pi*max(r0, r1)/n*1.02, thick/2], pos=[r*np.cos(a), r*np.sin(a), (z0 + z1)/2], quat=scene.turn(yaw(np.degrees(a)), [np.cos(t), 0, np.sin(t), 0]), mass=mass/n, **(SOLID | k))


def units(mk, w):
    """Cupboards, worktop and splashback along the window wall."""
    x0, x1, back = -5.79, -2.59, WALL + .005; sx0, sx1, sy0, sy1 = SINK; mk.box(w, (x0, back, 0), (x1, FRONT - .06, .10), "shade")
    for x in (x0, DRAWER[1], -4.19, -3.29, x1): mk.box(w, (x - .009, back, .10), (x + .009, FRONT - .02, TOP - .04), "cream")
    mk.box(w, (x0, back, .10), (x1, back + .01, TOP - .04), "cream"); mk.box(w, (x0, back, .67), (DRAWER[1], FRONT - .02, .685), "cream")      # the drawer runs over this board
    fronts = [(x0, DRAWER[1], .10, .38), (x0, DRAWER[1], .385, .675), (-5.09, -4.64, .10, .855), (-4.64, -4.19, .10, .855), (-4.19, -3.74, .10, .855), (-3.74, -3.29, .10, .855), (-3.29, -2.94, .10, .855), (-2.94, x1, .10, .855)]
    for i, (a, b, lo, hi) in enumerate(fronts):
        mk.box(w, (a + .002, FRONT - .02, lo), (b - .002, FRONT, hi), "kitchen_wood"); m = (a + b)/2; z = hi - .09
        if i < 2: handle(mk, w, (m - .10, FRONT, z), (m + .10, FRONT, z), (0, 1, 0))
        else: x = (b - .05, a + .05)[i % 2]; handle(mk, w, (x, FRONT, z - .16), (x, FRONT, z), (0, 1, 0))
    for lo, hi in (((x0, back), (sx0, FRONT + .02)), ((sx1, back), (x1, FRONT + .02)), ((sx0, back), (sx1, sy0)), ((sx0, sy1), (sx1, FRONT + .02))): mk.box(w, (*lo, TOP - .04), (*hi, TOP), "terrazzo_tiles")
    mk.box(w, (-6.40, back - .06, TOP), (-2.12, back + .008, 1.28), "long_white_tiles", r=.001); mk.box(w, (-6.40, back - .06, 1.28), (-2.12, back + .03, 1.30), "cream"); mk.box(w, (-6.40, back, 0), (-6.325, FRONT, TOP), "cream")


def handle(mk, body, a, b, out, **k):
    a, b, out = (np.array(v, float) for v in (a, b, out)); d = (b - a)/np.linalg.norm(b - a); mk.bar(body, [a, a + .04*out, b + .04*out, b], .006, "steel", np.cross(d, out), .012, **k)


def sink(mk, w):
    x0, x1, y0, y1 = SINK; t = .006
    for lo, hi in (((x0 - t, y0 - t, FLOOR - t), (x1 + t, y1 + t, FLOOR)), ((x0 - t, y0, FLOOR), (x0, y1, TOP + .002)), ((x1, y0, FLOOR), (x1 + t, y1, TOP + .002)), ((x0 - t, y0 - t, FLOOR), (x1 + t, y0, TOP + .002)), ((x0 - t, y1, FLOOR), (x1 + t, y1 + t, TOP + .002))): mk.box(w, lo, hi, "brushed")
    x, y = (x0 + x1)/2, (y0 + y1)/2; mk.look(w, lathe([(0, .001), (.026, .001), (.030, .003), (.040, .003), (.042, 0)][::-1]), "chrome", pos=(x, y, FLOOR)); mk.look(w, lathe([(0, .0015), (.018, .0015), (.018, .001)][::-1]), "shade", pos=(x, y, FLOOR))
    mk.look(w, lathe([(.027, 0), (.027, .008), (.018, .014), (.016, .05), (0, .05)]), "chrome", pos=(x, y0 - .05, TOP)); mk.bar(w, [(x, y0 - .05, TOP + .04), (x, y0 - .05, TOP + .30), (x, y0 + .11, TOP + .30), (x, y0 + .11, TOP + .22)], .011, "chrome", (1, 0, 0), .06); mk.bar(w, [(x + .02, y0 - .05, TOP + .035), (x + .075, y0 - .05, TOP + .065)], .005, "chrome", (0, 1, 0))


def rack(mk, w):
    x, y = RACK; n = 8; hx, hy = SLOT*n/2, .15; z = TOP + .008
    for dy in (-hy, -.055, .055, hy): mk.bar(w, [(x - hx, y + dy, z), (x + hx, y + dy, z)], .003, "steel", (0, 1, 0))
    for i in range(n + 1): u = x - hx + i*SLOT; mk.bar(w, [(u, y - hy, z), (u, y - hy + .02, z + .09), (u, y + hy - .06, z + .09), (u, y + hy, z)], .0022, "steel", (1, 0, 0))
    mk.box(w, (x - hx - .02, y - hy - .02, TOP), (x + hx + .02, y + hy + .02, TOP + .004), "white")


def larder(mk, w):
    a, b, y = LARDER; back, m = -WALL - .005, (a + b)/2; mk.box(w, (a, y + .02, 0), (b, back, .08), "shade")
    for x in (a, b - .018): mk.box(w, (x, y, .08), (x + .018, back, 2.10), "cream")
    mk.box(w, (a, back - .01, .08), (b, back, 2.10), "cream"); mk.box(w, (a, y, 2.08), (b, back, 2.10), "cream")
    for z in SHELVES: mk.box(w, (a + .018, y + (.0 if z == SHELVES[0] else .02), z - .018), (b - .018, back, z), "cream")
    for x0, x1, x in ((a, m, m - .06), (m, b, m + .06)): mk.box(w, (x0 + .002, y - .02, .08), (x1 - .002, y, .775), "kitchen_wood"); handle(mk, w, (x, y - .02, .50), (x, y - .02, .70), (0, -1, 0))
    for name, hinge, sg in (("cupboard_left", a, 1), ("cupboard_right", b, -1)):
        d = w.add_body(name=name, pos=[hinge, y, 0]); d.add_joint(name=name, axis=[0, 0, -sg], range=[0, 2.0], limited=1, damping=[.8, 0, 0], frictionloss=.4, armature=.05); lo, hi = sorted((sg*.002, sg*(m - a - .002)))
        mk.box(d, (lo, -.02, .785), (hi, 0, 2.098), "kitchen_wood", mass=4); x = sg*(m - a - .06); handle(mk, d, (x, -.02, 1.05), (x, -.02, 1.25), (0, -1, 0), mass=.05)


def drawer(mk, w):
    a, b, z = DRAWER; m = (b - a)/2; d = w.add_body(name="drawer", pos=[a + m, FRONT, 0]); d.add_joint(name="drawer", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0], range=[0, .36], limited=1, damping=[12, 0, 0], frictionloss=4, armature=.2)
    mk.box(d, (.002 - m, -.02, .68), (m - .002, 0, .855), "kitchen_wood", mass=1.5); handle(mk, d, (-.10, 0, z), (.10, 0, z), (0, 1, 0), mass=.05); w0 = m - .03
    for lo, hi in (((-w0, -.50, .69), (w0, -.02, .70)), ((-w0, -.50, .70), (.012 - w0, -.02, .80)), ((w0 - .012, -.50, .70), (w0, -.02, .80)), ((-w0, -.50, .70), (w0, -.488, .80))): mk.box(d, lo, hi, "cream", mass=.5)


def bin_(mk, w):
    x, y, r, h = BIN; b = w.add_body(name="bin", pos=[x, y, 0]); mk.look(b, lathe([(0, .004), (r - .03, .004), (r - .004, h), (r, h + .003), (r + .003, h), (r - .024, 0), (0, 0)][::-1]), "steel"); b.add_geom(type=G.mjGEOM_CYLINDER, size=[r - .025, .003, 0], pos=[0, 0, .004], **SOLID); ring(b, 16, r - .025, r, 0, h, .006, 1)


def vacuum(mk, w):
    r = .165; v = w.add_body(name="vacuum", pos=[0, 0, 0])
    for n, t, ax in (("vac_x", mujoco.mjtJoint.mjJNT_SLIDE, (1, 0, 0)), ("vac_y", mujoco.mjtJoint.mjJNT_SLIDE, (0, 1, 0)), ("vac_turn", mujoco.mjtJoint.mjJNT_HINGE, (0, 0, 1))): v.add_joint(name=n, type=t, axis=ax, damping=[.5, 0, 0])
    v.add_geom(type=G.mjGEOM_CYLINDER, size=[r, .034, 0], pos=[0, 0, .048], mass=3.4, group=3, friction=[.2, .005, .0001]); mk.look(v, lathe([(0, .012), (r - .012, .012), (r, .020), (r, .058), (r - .003, .060)]), "black"); mk.look(v, lathe([(r - .003, .060), (r - .004, .074), (r - .012, .081), (0, .082)]), "white")
    mk.look(v, lathe([(.040, .081), (.040, .094), (.036, .098), (0, .098)]), "black", pos=(-.04, 0, 0)); mk.look(v, lathe([(.014, .0815), (.014, .0835), (.012, .0845), (0, .0845)]), "chrome", pos=(.07, 0, 0)); mk.look(v, lathe([(.004, .084), (.004, .0852), (0, .0852)]), "light", pos=(.07, 0, 0))


# ---- things to pick up ----
def plate(mk, b):
    r0, r1, z0, z1 = LIP; t = .0045; o = [(0, .006), (.058, .006), (.066, .009), (.074, z0 - .004), (r0 + .002, z0), (r1 - .001, z1), (r1 + .001, z1 - t/2), (r1 - .001, z1 - t), (r0 + .004, z0 - t), (.078, z0 - .009), (.070, .003), (.066, 0), (.050, 0), (.048, .002), (0, .002)]; mk.look(b, lathe(o[::-1], 72), "glaze", "plate"); mk.look(b, lathe([(r1 - .003, z1 + .0004), (r1 - .008, z1 - .0003)], 72), "rim", "plate_line")
    k = dict(friction=[.45, .005, .0001]); b.add_geom(type=G.mjGEOM_CYLINDER, size=[.068, .003, 0], pos=[0, 0, .003], mass=.16, **(SOLID | k)); ring(b, 14, .069, r0, .005, z0 - t/2, t, .10, **k); ring(b, 14, r0, r1, z0 - t/2, z1 - t/2, t, .16, **k)


def mug(mk, b):
    r, h = .040, .095; mk.look(b, lathe([(0, .006), (r - .008, .006), (r - .004, .012), (r - .004, h - .001), (r - .002, h), (r, h - .001), (r, .006), (r - .004, 0), (0, .001)][::-1]), "clay", "mug"); mk.look(b, sweep(arc([(r - .003, 0, h - .018), (r + .028, 0, h - .020), (r + .026, 0, .026), (r - .003, 0, .020)], .014), .006, .0035), "clay", "mug_handle")
    k = dict(friction=[.45, .01, .001], condim=4); b.add_geom(type=G.mjGEOM_CYLINDER, size=[r, h/2, 0], pos=[0, 0, h/2], mass=.28, **(SOLID | k)); b.add_geom(type=G.mjGEOM_BOX, size=[.014, .006, .032], pos=[r + .014, 0, h/2], mass=.02, **(SOLID | k))


def cutlery(mk, b, fork):
    """Lies along x with the handle toward -x. Real spoons and forks touch the table at both ends and arch between them."""
    x = np.linspace(-.095, .035, 24); z = .0035 + .006*np.clip((x + .02)/.055, 0, 1)**2; a = np.interp(x, [-.095, -.088, -.05, .0, .035], [.004, .0095, .008, .0035, .004]); mk.look(b, sweep(np.stack([x, 0*x, z], 1), a, np.interp(x, [-.095, 0, .035], [.0012, .0016, .0016])), "chrome", "cutlery_stem")
    if fork:
        x = np.linspace(.03, .055, 9); mk.look(b, sweep(np.stack([x, 0*x, .0085 - 40*(x - .03)**2*.1], 1), np.interp(x, [.03, .042, .055], [.004, .0115, .0125]), .0012), "chrome", "fork_neck"); x = np.linspace(.052, .098, 10)
        for i in range(4): mk.look(b, sweep(np.stack([x, 0*x + .0072*(i - 1.5), .0062 - .004*np.sin((x - .052)/.046*np.pi*.8)], 1), np.interp(x, [.052, .09, .098], [.0026, .0019, .0008]), .0011), "chrome", f"tine{i}")
    else: u = np.linspace(-.999, 1, 21); mk.look(b, sweep(np.stack([.066 + .033*u, 0*u, .0085 - .0065*np.sqrt(1 - u*u)], 1), .0215*np.sqrt(np.maximum(1 - u*u, .004)), .0011, dish=.0058*np.sqrt(np.maximum(1 - u*u, 0))), "chrome", "spoon_bowl")
    k = dict(friction=[.4, .005, .0001], condim=4, solref=[.004, 1], priority=1)      # so thin that with softer contacts they sink through a drawer floor
    b.add_geom(type=G.mjGEOM_BOX, size=[.062, .007, .0018], pos=[-.034, 0, .0035], mass=.035, **(SOLID | k)); b.add_geom(type=G.mjGEOM_BOX, size=[.034, .012, .0025], pos=[.064, 0, .0045], mass=.020, **(SOLID | k))


def paper(mk, b):
    g = np.random.default_rng(5); n = 85; i = np.arange(n) + .5; p, t = np.arccos(1 - 2*i/n), np.pi*(1 + 5**.5)*i; U = np.stack([np.cos(t)*np.sin(p), np.sin(t)*np.sin(p), np.cos(p)], 1); k = g.normal(size=(9, 3)); r = .035*(1 - .25*np.abs(np.sin(U @ k.T*2.2 + g.uniform(0, 6, 9))).mean(1) + g.normal(0, .085, n))
    from scipy.spatial import ConvexHull
    V = U*r[:, None]; F = ConvexHull(U).simplices; A = V[F]; N = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]); N *= np.sign(np.einsum("ij,ij->i", N, A.mean(1)))[:, None]; N /= np.linalg.norm(N, axis=1)[:, None]; m = len(F)*3
    solid(mk.s, "paper_ball", A.reshape(-1, 3), np.repeat(N, 3, 0), np.zeros((m, 2)), np.arange(m).reshape(-1, 3)); b.add_geom(type=G.mjGEOM_MESH, meshname="paper_ball", mass=.03, pos=[0, 0, .034], **(SOLID | dict(friction=[.7, .01, .002], condim=6)))
    mk.look(b, ([], [], [], []), "paper", "paper_ball", pos=(0, 0, .034))


def sponge(mk, b):
    x, y = .047, .031; mk.look(b, block((-x, -y, .010), (x, y, .045), r=.004), "foam", "sponge"); mk.look(b, block((-x, -y, 0), (x, y, .010), r=.002), "scourer", "scourer"); b.add_geom(name="sponge", type=G.mjGEOM_BOX, size=[x, y, .0225], pos=[0, 0, .0225], mass=.04, solref=[.03, 1], **(SOLID | dict(friction=[.7, .01, .001], condim=4)))


THINGS = {"plate_1": plate, "plate_2": plate, "mug": mug, "fork": functools.partial(cutlery, fork=True), "spoon": functools.partial(cutlery, fork=False), "paper": paper, "sponge": sponge}


def dirt(mk, w, name):
    """Smears that ride on a plate until they are rubbed off. They are only seen, never touched."""
    g = np.random.default_rng(len(name) + ord(name[-1]))
    for i in range(len(SPOTS)):
        b = w.add_body(name=f"dirt_{name}_{i}", mocap=True, pos=[0, 0, -1])
        for _ in range(7 if mk.looks else 0):
            q = g.uniform(-.010, .010, 2); b.add_geom(type=G.mjGEOM_ELLIPSOID, size=[g.uniform(.004, .015), g.uniform(.002, .008), g.uniform(.0003, .0009)], pos=[*q, 0], quat=yaw(g.uniform(0, 180)), material=mk.paint("sauce" if i % 2 else "gravy"), **SEEN)


def build(objects, looks=True):
    s = scene.shell(looks); w = s.worldbody; mk = Maker(s, looks)
    if looks: [scene.material(s, n, scene.index()["surfaces"][n]) for n in TILE]
    scene.table(s, "dining table", looks); scene.furnish(s, SCENERY, (), looks)
    for part in (units, sink, rack, larder, drawer, bin_, vacuum): part(mk, w)
    for o in objects:
        if o in SCANNED: scene.add_object(s, o, looks, *SCANNED[o]); continue
        b = w.add_body(name=o); b.add_freejoint(name=o); THINGS[o](mk, b)
        if THINGS[o] is plate: dirt(mk, w, o)
    for n in ("cupboard_left", "cupboard_right", "drawer"):      # a group of their own: finding the robot's place has to see past them
        for g in s.body(n).geoms:
            if g.group == 2: g.group = 1
    w.add_camera(name="kitchen", pos=[-2.30, 1.98, 2.05], xyaxes=scene.aim((-2.30, 1.98, 2.05), (-4.45, -1.50, .75)), fovy=54); return s
