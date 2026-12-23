"""Turns the Poly Haven scans in ../vendor/polyhaven into meshes and textures for MuJoCo, plus an index that scene.py and photo.py read."""
import glob, json, os
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import kitchen, light

HERE = os.path.dirname(os.path.abspath(__file__)); SRC, OUT = os.path.join(HERE, "..", "vendor", "polyhaven"), os.path.join(HERE, "assets", "scans")
LAY = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])      # glTF's y-up to z-up; applied twice, it also tips a scan onto its side
# name: (scan, which nodes, scale, tip over, texture size). Scales fix export errors or, for the apple, fit the 90 mm gripper.
PARTS = {"apple": ("food_apple_01", None, .82, False, 2048), "lemon": ("lemon", None, 1, True, 2048), "lime": ("food_lime_01", None, 1, True, 2048), "onion": ("yellow_onion", None, 1, False, 2048), "baseball": ("baseball_01", None, 1, False, 2048),
         "croissant": ("croissant", None, 1, False, 2048), "spray_can": ("lubricant_spray", None, 1, False, 2048), "milk_can": ("russian_food_cans_01", "can_cond", 1.9, False, 2048), "fish_can": ("russian_food_cans_01", "can_fish", 1.9, False, 2048), "salt_box": ("russian_food_cans_01", "salt_box", 1.9, False, 2048),
         "bowl": ("wooden_bowl_02", None, 1, False, 2048), "table": ("wooden_table_02", None, 1, False, 2048), "board": ("wooden_cutting_board", None, 1, False, 2048), "spoon": ("wooden_spoon", None, 1, False, 1024), "tin": ("cleaner_tin_01", None, 1, False, 1024),
         "teapot": ("tea_set_01", "teapot", 1, False, 2048), "cup": ("tea_set_01", "cup_small_01", 1, False, 2048), "saucer": ("tea_set_01", "saucer_circular_03", 1, False, 2048), "cabinet": ("modern_wooden_cabinet", None, 1, False, 2048), "chair": ("dining_chair_02", None, 1, False, 1024), "plant": ("potted_plant_04", None, 1, False, 1024),
         "clock": ("wall_clock", None, 1, False, 1024), "books": ("book_encyclopedia_set_01", None, 1, False, 1024), "lamp": ("modern_ceiling_lamp_01", None, 1, False, 1024), "shelves": ("steel_frame_shelves_01", None, .1, False, 1024), "carton": ("cardboard_box_01", None, 1, False, 1024),
         "stove": ("electric_stove", None, 1.047, False, 2048), "microwave": ("vintage_microwave", None, .456, False, 1024), "pot": ("pot_enamel_01", None, 1, False, 1024), "jug": ("jug_01", None, 1, False, 1024), "bananas": ("bananas", "bunch", 1, False, 1024), "cake": ("carrot_cake", None, 1, False, 1024), "cleaner": ("all_purpose_cleaner", None, .85, False, 1024), "tin_can": ("russian_food_cans_01", "can_fish", 1.55, False, 2048)}
SURFACES = {"floor": ("laminate_floor_02", 1.7, 2048), "wall": ("white_plaster_02", 1.0, 2048), **{n: (n, t, 2048) for n, t in kitchen.TILE.items()}}         # scan, metres per tile, texture size
SUN_SIDE = -40                                                                                          # degrees the panorama is turned so its windows match the room's


def convert_maps(files, size, metal):
    """Colour, normal and occlusion-roughness-metal maps as PNG. Returns {role: [png, original]}."""
    out = {}
    for role, src in files.items():
        img = cv2.imread(src, cv2.IMREAD_COLOR); png = f"{os.path.splitext(os.path.basename(src))[0].replace('_4k', '').replace('_2k', '')}{'' if metal else '_dull'}_{size}.png"
        if role == "orm":
            if "_arm" not in src: img = np.stack([img[..., 0], img[..., 1], np.full(img.shape[:2], 255, np.uint8)], 2)      # roughness only: no occlusion map
            img[..., 0] = (img[..., 0]*metal).astype(np.uint8)
        if img.shape[0] != size: img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        if not os.path.exists(os.path.join(OUT, png)): cv2.imwrite(os.path.join(OUT, png), img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        out[role] = [png, os.path.relpath(src, HERE).replace("\\", "/")]
    return out


def write_obj(path, v, n, t, f):
    with open(path, "w", newline="\n") as o:
        o.writelines("v %.6f %.6f %.6f\n" % tuple(x) for x in v); o.writelines("vt %.6f %.6f\n" % (x[0], 1 - x[1]) for x in t); o.writelines("vn %.5f %.5f %.5f\n" % tuple(x) for x in n); o.writelines("f %d/%d/%d %d/%d/%d %d/%d/%d\n" % tuple(np.repeat(x + 1, 3)) for x in f)


def convert(name):
    scan, keep, scale, lay, size = PARTS[name]; d = os.path.join(SRC, scan); g = json.load(open(glob.glob(os.path.join(d, scan + "_?k.gltf"))[0], encoding="utf-8")); blob = open(os.path.join(d, scan + ".bin"), "rb").read(); groups = {}
    def read(i):
        a = g["accessors"][i]; b = g["bufferViews"][a["bufferView"]]; w = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]; dt = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
        assert b.get("byteStride", w*np.dtype(dt).itemsize) == w*np.dtype(dt).itemsize; return np.frombuffer(blob, dt, a["count"]*w, b.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, w)
    turn = LAY @ LAY if lay else LAY
    for node in g["nodes"]:
        if "mesh" not in node or (keep and keep not in node["name"]): continue
        R = turn @ Rotation.from_quat(node.get("rotation", (0, 0, 0, 1))).as_matrix(); shift = turn @ np.array(node.get("translation", (0, 0, 0)))
        for p in g["meshes"][node["mesh"]]["primitives"]: a = p["attributes"]; groups.setdefault(p["material"], []).append((scale*(read(a["POSITION"]) @ R.T + shift), read(a["NORMAL"]) @ R.T, read(a["TEXCOORD_0"]), read(p["indices"]).reshape(-1, 3).astype(int)))
    allv = np.vstack([v for ps in groups.values() for v, *_ in ps]); lo, hi = allv.min(0), allv.max(0); mid = np.array([*(lo + hi)[:2]/2, lo[2]]); meshes = []       # origin: middle of the footprint, on the ground
    for i, ps in groups.items():
        base = np.cumsum([0] + [len(p[0]) for p in ps]); v, n, t = (np.vstack([p[k] for p in ps]) for k in range(3)); f = np.vstack([p[3] + b for p, b in zip(ps, base)]); obj = f"{name}_{i}.obj"; write_obj(os.path.join(OUT, obj), v - mid, n, t, f)
        m = g["materials"][i]; q = m["pbrMetallicRoughness"]; tex = {r: s for r, s in (("rgb", q.get("baseColorTexture")), ("orm", q.get("metallicRoughnessTexture")), ("normal", m.get("normalTexture"))) if s}; glass = m.get("alphaMode") == "BLEND"
        files = {} if glass else {r: os.path.join(d, g["images"][g["textures"][s["index"]]["source"]]["uri"]) for r, s in tex.items()}; meshes.append(dict(obj=obj, glass=glass, maps=convert_maps(files, size, q.get("metallicFactor", 1))))
    out = dict(size=(hi - lo).tolist(), meshes=meshes)
    if name == "bowl": c = allv - mid; k = np.round(np.arctan2(c[:, 1], c[:, 0])/(2*np.pi)*16).astype(int) % 16; out["rim"] = [float(c[k == i, 2].max()) for i in range(16)]      # the carved rim dips on one side
    return name, out


def box_obj(name, lo, hi, tile):
    """A box whose texture runs at true scale on every face."""
    lo, hi = np.array(lo, float), np.array(hi, float); V, N, T, F = [], [], [], []
    for ax in range(3):
        u, w = [(1, 2), (0, 2), (0, 1)][ax]
        for s, at in ((-1, lo), (1, hi)):
            c = np.zeros((4, 3)); c[:, ax] = at[ax]; c[:, u] = [lo[u], hi[u], hi[u], lo[u]]; c[:, w] = [lo[w], lo[w], hi[w], hi[w]]; n = np.zeros(3); n[ax] = s; f = [[0, 1, 2], [0, 2, 3]]
            if np.cross(c[1] - c[0], c[2] - c[0]) @ n < 0: f = [[0, 2, 1], [0, 3, 2]]
            F += (np.array(f) + len(V)*4).tolist(); V.append(c); N.append(np.repeat(n[None], 4, 0)); T.append(np.stack([c[:, u], -c[:, w]], 1)/tile)
    write_obj(os.path.join(OUT, name), np.vstack(V), np.vstack(N), np.vstack(T), np.array(F))


def paint(entry):
    """The bare plaster scan is stained. Paint it: keep the fine texture, drop the stains."""
    a = cv2.resize(cv2.imread(os.path.join(HERE, entry[1])), (2048, 2048), interpolation=cv2.INTER_AREA).astype(np.float32); grey = a.mean(2); fine = grey - cv2.GaussianBlur(grey, (0, 0), 40)
    f = os.path.join(OUT, entry[0]); cv2.imwrite(f, np.clip(np.array([206, 217, 222]) + .35*fine[..., None] + .06*(a - a.mean((0, 1))), 0, 255).astype(np.uint8)); entry[1] = os.path.relpath(f, HERE).replace("\\", "/")


if __name__ == "__main__":
    from scene import ROOMS, WALLS
    os.makedirs(OUT, exist_ok=True)
    with ThreadPoolExecutor(8) as ex: parts = dict(ex.map(convert, PARTS))
    find = lambda s, *kinds: next(f for k in kinds for f in glob.glob(os.path.join(SRC, s, "**", f"{s}_{k}_?k.jpg"), recursive=True))
    surfaces = {n: convert_maps(dict(rgb=find(s, "diff"), normal=find(s, "nor_gl"), orm=find(s, "arm", "rough")), z, 0) for n, (s, _, z) in SURFACES.items()}
    paint(surfaces["wall"]["rgb"])
    x0, x1, y0, y1 = zip(*ROOMS.values()); box_obj("floor.obj", (min(x0), min(y0), -.05), (max(x1), max(y1), 0), SURFACES["floor"][1]); [box_obj(f"wall{i}.obj", a, b, SURFACES["wall"][1]) for i, (a, b) in enumerate(WALLS)]
    hdr = os.path.join(SRC, "wooden_lounge", "wooden_lounge_8k.hdr"); pano = cv2.resize(cv2.imread(hdr, cv2.IMREAD_UNCHANGED), (2048, 1024), interpolation=cv2.INTER_AREA)[..., ::-1]; lit = pano[pano.mean(2) < 20].mean(0); gain = (lit.mean()/lit)**.4      # part white balance: the wood-lined room is very yellow
    light.write_ktx(np.minimum(np.roll(pano*gain, round(-SUN_SIDE/360*2048), 1), 400), os.path.join(HERE, "assets", "room.ktx"), 512)
    json.dump(dict(parts=parts, surfaces=surfaces, room=dict(hdr=os.path.relpath(hdr, HERE).replace("\\", "/"), turn=SUN_SIDE, gain=gain.tolist())), open(os.path.join(OUT, "index.json"), "w"), indent=1); print({n: np.round(p["size"], 3).tolist() for n, p in parts.items()})
