"""The two-room home Kestrel works in: scanned furniture, objects and surfaces at real size, with simple shapes underneath for contact."""
import functools, json, os
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); G = mujoco.mjtGeom; ROLES = {r: getattr(mujoco.mjtTextureRole, f"mjTEXROLE_{r.upper()}") for r in ("rgb", "normal", "orm")}
ROOMS = {"dining": (-2.0, 2.6, -2.2, 2.2), "store": (-6.4, -2.12, -2.2, 2.2)}      # x and y limits of each floor, m
WINDOWS = [(.35, 2.15), (-5.2, -3.4)]                              # x limits of the openings in the right-hand wall
DOOR = (-.6, .6, 2.1)                                              # y limits and height of the doorway between the rooms
_x0, _x1, _y0, _y1 = ROOMS["store"][0], *ROOMS["dining"][1:]; _m = ROOMS["store"][1], ROOMS["dining"][0]; _c, _d = .85, 2.25; _t = .12
_ends = [_x0 - _t, *(x for w in sorted(WINDOWS) for x in w), _x1 + _t]
WALLS = [((_x1, _y0 - _t, 0), (_x1 + _t, _y1 + _t, 3)), ((_x0 - _t, _y0 - _t, 0), (_x0, _y1 + _t, 3)), ((_x0, _y1, 0), (_x1, _y1 + _t, 3)),
         ((_m[0], _y0, 0), (_m[1], DOOR[0], 3)), ((_m[0], DOOR[1], 0), (_m[1], _y1, 3)), ((_m[0], DOOR[0], DOOR[2]), (_m[1], DOOR[1], 3)),
         *(((a, _y0 - _t, 0), (b, _y0, 4.8)) for a, b in zip(_ends[::2], _ends[1::2])),      # the window wall runs high so the sun enters only through the glass
         *(((a, _y0 - _t, z0), (b, _y0, z1)) for a, b in WINDOWS for z0, z1 in ((0, _c), (_d, 4.8)))]
# Work surfaces: middle, height, half depth and half width, and the heading the robot faces them with. REACH: how far in from the near edge, and how far to each side, things are put down.
SURFACES = {"dining table": dict(pos=(.86, 0), top=.799, half=(.353, .567), heading=0), "bench": dict(pos=(-4.0, 1.84), top=.799, half=(.353, .567), heading=90), "sideboard": dict(pos=(-6.13, -.45), top=.680, half=(.26, 1.22), heading=180)}
STAND = .507                                                    # how far short of a surface's near edge the base stands to work, m
REACH = (.083, .303), .36
PLACES = {n: f"middle ({f['pos'][0]}, {f['pos'][1]}), top {f['top']} high, {2*f['half'][0]:.2f} deep, {2*f['half'][1]:.2f} wide, work facing {f['heading']} deg" for n, f in SURFACES.items()}
MID = (ROOMS["store"][1] + ROOMS["dining"][0])/2                   # x of the doorway
SOLID, SEEN = dict(group=3, friction=[.5, .005, .0001]), dict(contype=0, conaffinity=0, mass=0, group=2)      # shapes that touch, and shapes that only show
VIEWS = {"room": (MID, 9), "store": (-9, MID)}                 # cameras that watch the robot from outside, and the stretch of x each one covers
OBJECTS = {"apple": (.18, .5), "lemon": (.22, .5), "lime": (.14, .5), "onion": (.18, .5), "baseball": (.145, .5), "croissant": (.07, .5), "spray_can": (.38, .4), "milk_can": (.45, .4)}      # mass kg, sliding friction
# scan, x, y, z, turn in degrees, contact shape
SCENERY = [("board", 1.06, .02, .799, 96, "hull"), ("croissant", 1.05, .10, .840, 60, "hull"), ("spoon", 1.09, -.06, .840, 80, None), ("teapot", 1.06, -.42, .799, 30, "hull"), ("saucer", 1.05, .42, .799, 0, "hull"), ("cup", 1.05, .42, .806, 130, "hull"),
           ("cabinet", 2.32, .30, 0, -90, "box"), ("plant", 2.33, 1.25, .68, 40, "hull"), ("books", 2.34, .62, .68, -90, "box"), ("tin", 2.30, -.45, .68, 200, "hull"), ("baseball", 2.22, -.70, .68, 0, "hull"), ("clock", 2.574, .15, 1.28, -90, None),
           ("chair", .95, 1.02, 0, -14, "box"), ("shelves", -.85, 1.92, 0, 0, "box"), ("carton", -1.62, 1.35, 0, 25, "box"), ("carton", -1.08, 1.93, 1.63, 88, "box"), ("books", -.72, 1.95, 1.125, 0, "box"), ("plant", -1.22, 1.92, 1.125, 100, "hull"),
           ("salt_box", -1.18, 1.84, .625, 20, "hull"), ("milk_can", -1.02, 1.86, .625, 70, "hull"), ("milk_can", -.93, 1.96, .625, 200, "hull"), ("fish_can", -.80, 1.84, .625, 0, "hull"), ("tin", -.62, 1.90, .625, 150, "hull"), ("teapot", -.75, 1.92, .115, 60, "hull"), ("lamp", 1.05, .05, 1.98, 0, None),
           ("cabinet", -6.13, -.45, 0, 90, "box"), ("books", -6.27, -1.30, .68, 90, "box"), ("plant", -6.24, .55, .68, 10, "hull"), ("tin", -6.25, .25, .68, 40, "hull"), ("clock", -6.374, -.45, 1.45, 90, None),
           ("salt_box", -4.38, 2.07, .799, 15, "hull"), ("tin", -3.60, 2.06, .799, 80, "hull"), ("teapot", -3.80, 2.04, .799, 200, "hull"), ("carton", -2.52, 1.80, 0, 5, "box"), ("carton", -2.50, 1.83, .342, 50, "box"), ("carton", -5.95, 1.75, 0, 80, "box"),
           ("chair", -2.62, -1.70, 0, 130, "box"), ("plant", -5.95, 1.72, .342, 0, "hull"), ("lamp", -4.2, .1, 1.98, 0, None)]


@functools.cache
def index(): return json.load(open(os.path.join(HERE, "assets", "scans", "index.json")))

def size(name): return np.array(index()["parts"][name]["size"])

def spot(surface, deep, side):
    """World x, y of a point `deep` metres in from a surface's near edge and `side` metres to the left, as seen by a robot facing it. Negative depths are in front."""
    f = SURFACES[surface]; a = np.radians(f["heading"]); c, s = np.cos(a), np.sin(a); d = deep - f["half"][0]; return np.array([f["pos"][0] + c*d - s*side, f["pos"][1] + s*d + c*side])

def local(surface, p):
    """The inverse of spot, measured from the surface's middle: metres beyond it and to its left."""
    f = SURFACES[surface]; a = np.radians(f["heading"]); c, s = np.cos(a), np.sin(a); d = np.asarray(p)[:2] - f["pos"]; return np.array([c*d[0] + s*d[1], c*d[1] - s*d[0]])

def quat(R): w = np.zeros(4); mujoco.mju_mat2Quat(w, np.ravel(R)); return w

def turn(a, b): w = np.zeros(4); mujoco.mju_mulQuat(w, np.array(a, float), np.array(b, float)); return w

def aim(eye, at):
    """Camera axes for looking from one point at another."""
    z = np.subtract(eye, at); z = z/np.linalg.norm(z); x = np.cross((0, 0, 1), z); x = x/np.linalg.norm(x); return [*x, *np.cross(z, x)]

def yaw(deg): a = np.radians(deg)/2; return [np.cos(a), 0, 0, np.sin(a)]


def material(s, name, maps):
    if s.material(name): return
    m = s.add_material(name=name, rgba=[1, 1, 1, 1], roughness=1, metallic=1)
    for role, (png, _) in maps.items():
        if not s.texture(png): s.add_texture(name=png, type=mujoco.mjtTexture.mjTEXTURE_2D, file=f"scans/{png}", colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR)      # the shader itself decodes colour; sRGB here would decode twice
        m.textures[ROLES[role]] = png


def mesh(s, name): 
    if not s.mesh(name): s.add_mesh(name=name, file=f"../scans/{name}.obj", inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL, maxhullvert=80)
    return name


def add_scan(s, body, name, looks, contact="hull", pos=(0, 0, 0), quat=(1, 0, 0, 0), **phys):
    """Scanned visual meshes on a body, with an invisible contact shape."""
    for part in index()["parts"][name]["meshes"]:
        n = part["obj"][:-4]
        if looks and not part["glass"]: material(s, n, part["maps"]); body.add_geom(type=G.mjGEOM_MESH, meshname=mesh(s, n), material=n, **SEEN, pos=pos, quat=quat)
        if contact == "hull" and not part["glass"]: body.add_geom(type=G.mjGEOM_MESH, meshname=mesh(s, n), group=3, pos=pos, quat=quat, **phys)
    if contact == "box": z = size(name); body.add_geom(type=G.mjGEOM_BOX, size=z/2, pos=np.array(pos) + (0, 0, z[2]/2), quat=quat, group=3, **phys)


def add_bowl(s, looks):
    """The scan is hollow but a contact hull is not, so contact uses a floor and a ring of slabs fitted to the scan's inner and outer walls."""
    b = s.worldbody.add_body(name="bowl"); b.add_freejoint(name="bowl"); add_scan(s, b, "bowl", looks, None); rim, k = index()["parts"]["bowl"]["rim"], SOLID; height = .073; lo, slope = np.array([.046, .004]), (.0625 - .046)/(height - .004); tilt = np.arctan(slope)/2
    b.add_geom(type=G.mjGEOM_CYLINDER, size=[.044, .007, 0], pos=[0, 0, .007], mass=.08, **k)
    for i, top in enumerate(rim):
        a = 2*np.pi*i/len(rim); run = np.array([slope, 1])*(top - .004); mid = lo + run/2
        b.add_geom(type=G.mjGEOM_BOX, size=[.006, np.pi*.0625/len(rim)*1.02, np.hypot(*run)/2], pos=[mid[0]*np.cos(a), mid[0]*np.sin(a), mid[1]], quat=turn(yaw(np.degrees(a)), [np.cos(tilt), 0, np.sin(tilt), 0]), mass=.12/len(rim), **k)


def add_room(s, looks):
    w = s.worldbody; w.add_geom(name="floor", type=G.mjGEOM_PLANE, size=[8, 4, .1], friction=[.8, .005, .0001], group=3)
    for lo, hi in WALLS: w.add_geom(type=G.mjGEOM_BOX, size=(np.array(hi) - lo)/2, pos=(np.array(hi) + lo)/2, group=3)
    if not looks: return
    white = s.add_material(name="paint", rgba=[.86, .85, .82, 1], roughness=.45, metallic=0).name; put = lambda lo, hi, **k: w.add_geom(type=G.mjGEOM_BOX, size=(np.array(hi) - lo)/2, pos=(np.array(hi) + lo)/2, contype=0, conaffinity=0, group=2, **k)
    for n in ("floor", "wall"): material(s, n, index()["surfaces"][n])
    for n in ("floor", *(f"wall{i}" for i in range(len(WALLS)))): w.add_geom(type=G.mjGEOM_MESH, meshname=mesh(s, n), material=n.rstrip("0123456789"), contype=0, conaffinity=0, group=2)
    for x0, x1, y0, y1 in ROOMS.values():      # skirting, broken at the doorway
        for lo, hi in (((x0, y1 - .014), (x1, y1)), ((x0, y0), (x1, y0 + .014)), *(((x, a), (x + .014, b)) for x in (x0, x1 - .014) for a, b in (((y0, DOOR[0]), (DOOR[1], y1)) if x + .007 > _m[0] - .02 and x < _m[1] + .02 else ((y0, y1),)))): put((*lo, 0), (*hi, .09), material=white)
    for y0, y1, z0, z1 in ((DOOR[0] - .07, DOOR[0], 0, DOOR[2]), (DOOR[1], DOOR[1] + .07, 0, DOOR[2]), (DOOR[0] - .07, DOOR[1] + .07, DOOR[2], DOOR[2] + .07)): put((_m[0] - .015, y0, z0), (_m[1] + .015, y1, z1), material=white)
    mz, y = (_c + _d)/2, _y0 - .06
    for a, b in WINDOWS:
        mx = (a + b)/2; put((a - .06, _y0 - _t, _c - .03), (b + .06, _y0 + .05, _c), material=white)
        for lo, hi in (((a, _d - .05), (b, _d)), ((a, _c), (b, _c + .05)), ((a, _c), (a + .05, _d)), ((b - .05, _c), (b, _d)), ((mx - .025, _c), (mx + .025, _d)), ((a, mz - .015), (b, mz + .015))): put((lo[0], y - .03, lo[1]), (hi[0], y + .03, hi[1]), material=white)


def light_room(s):
    s.add_texture(name="room", type=mujoco.mjtTexture.mjTEXTURE_2D, file="room.ktx", content_type="image/ktx"); w = s.worldbody
    w.add_light(name="room", type=mujoco.mjtLightType.mjLIGHT_IMAGE, texture="room", intensity=15000)
    w.add_light(name="sun", pos=[1.6, -2.6, 1.9], dir=[-.34, 1, -.46], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, intensity=120000, diffuse=[1, .93, .82], bulbradius=.03, castshadow=True)
    for n, v in {"ao.enabled": 1, "ao.bent_normals": 1, "bloom.enabled": 1, "bloom.strength": .06, "cg.exposure": .15}.items(): s.add_numeric(name=f"filament.{n}", data=[v])
    s.add_text(name="filament.shadows.type", data="pcss"); s.add_text(name="filament.cg.tone_mapping", data="filmic")


def shell(looks=True):
    """The robot in the empty rooms. looks=False leaves out everything that only cameras need, which loads faster and behaves identically."""
    s = mujoco.MjSpec.from_file(os.path.join(HERE, "assets", "kestrel.xml")); s.meshdir = os.path.join(HERE, "assets", "robot"); s.texturedir = os.path.join(HERE, "assets"); w = s.worldbody
    s.visual.quality.shadowsize = 4096
    s.stat.extent, s.visual.map.znear, s.visual.map.zfar = 5, .001, 10      # cameras see from 5 mm to 50 m, so a held object stays visible to the wrist
    add_room(s, looks)
    if looks: light_room(s)
    w.add_camera(name="room", pos=[2.35, -1.75, 1.75], xyaxes=[.66, .75, 0, -.27, .24, .93], fovy=48); w.add_camera(name="store", pos=[-2.4, -1.75, 1.9], xyaxes=aim((-2.4, -1.75, 1.9), (-4.5, 1.2, .85)), fovy=52); return s


def table(s, name, looks):
    f = SURFACES[name]; (hx, hy), top = f["half"], f["top"]; t = s.worldbody.add_body(name=name, pos=[*f["pos"], 0], quat=yaw(f["heading"])); add_scan(s, t, "table", looks, None, quat=yaw(90)); k = dict(type=G.mjGEOM_BOX, **SOLID)
    t.add_geom(size=[hx, hy, .013], pos=[0, 0, top - .013], **k); t.add_geom(size=[.271, .486, .021], pos=[0, 0, top - .047], **k)
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)): t.add_geom(size=[.027, .027, .387], pos=[sx*.271, sy*.486, .387], **k)


def furnish(s, scenery, objects, looks):
    for i, (n, px, py, pz, turn, contact) in enumerate(scenery):
        if n not in objects: add_scan(s, s.worldbody.add_body(name=f"{n}_scenery{i}", pos=[px, py, pz], quat=yaw(turn)), n, looks, contact)


def add_object(s, name, looks, mass, mu):
    b = s.worldbody.add_body(name=name); b.add_freejoint(name=name); add_scan(s, b, name, looks, "hull", pos=(0, 0, -size(name)[2]/2), mass=mass, friction=[mu, .01, .002], condim=6)


def build(objects, looks=True):
    """Dining room and store room."""
    s = shell(looks); [table(s, n, looks) for n in ("dining table", "bench")]; furnish(s, SCENERY, objects, looks)
    for o in objects: add_object(s, o, looks, *OBJECTS[o])
    add_bowl(s, looks); return s
