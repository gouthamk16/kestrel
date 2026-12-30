"""Turns the Poly Haven scans in ../vendor/polyhaven into meshes and textures for MuJoCo, plus an index that scene.py and photo.py read."""

import glob
import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import kitchen
import light
from scene import ROOMS, WALLS

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "..", "vendor", "polyhaven")
OUT = os.path.join(HERE, "assets", "scans")

# glTF's y-up to z-up; applied twice, it also tips a scan onto its side.
Z_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
SUN_SIDE = -40  # degrees the panorama is turned so its windows match the room's


class Scan(NamedTuple):
    folder: str
    node: str = None  # use only the nodes whose name contains this
    scale: float = 1  # fixes export errors or, for the apple, fits the 90 mm gripper
    on_side: bool = False
    texture_size: int = 2048


CANS = "russian_food_cans_01"
TEA_SET = "tea_set_01"
SCANS = {
    "apple": Scan("food_apple_01", scale=0.82),
    "lemon": Scan("lemon", on_side=True),
    "lime": Scan("food_lime_01", on_side=True),
    "onion": Scan("yellow_onion"),
    "baseball": Scan("baseball_01"),
    "croissant": Scan("croissant"),
    "spray_can": Scan("lubricant_spray"),
    "milk_can": Scan(CANS, "can_cond", scale=1.9),
    "fish_can": Scan(CANS, "can_fish", scale=1.9),
    "salt_box": Scan(CANS, "salt_box", scale=1.9),
    "bowl": Scan("wooden_bowl_02"),
    "table": Scan("wooden_table_02"),
    "board": Scan("wooden_cutting_board"),
    "spoon": Scan("wooden_spoon", texture_size=1024),
    "tin": Scan("cleaner_tin_01", texture_size=1024),
    "teapot": Scan(TEA_SET, "teapot"),
    "cup": Scan(TEA_SET, "cup_small_01"),
    "saucer": Scan(TEA_SET, "saucer_circular_03"),
    "cabinet": Scan("modern_wooden_cabinet"),
    "chair": Scan("dining_chair_02", texture_size=1024),
    "plant": Scan("potted_plant_04", texture_size=1024),
    "clock": Scan("wall_clock", texture_size=1024),
    "books": Scan("book_encyclopedia_set_01", texture_size=1024),
    "lamp": Scan("modern_ceiling_lamp_01", texture_size=1024),
    "shelves": Scan("steel_frame_shelves_01", scale=0.1, texture_size=1024),
    "carton": Scan("cardboard_box_01", texture_size=1024),
    "stove": Scan("electric_stove", scale=1.047),
    "microwave": Scan("vintage_microwave", scale=0.456, texture_size=1024),
    "pot": Scan("pot_enamel_01", texture_size=1024),
    "jug": Scan("jug_01", texture_size=1024),
    "bananas": Scan("bananas", "bunch", texture_size=1024),
    "cake": Scan("carrot_cake", texture_size=1024),
    "cleaner": Scan("all_purpose_cleaner", scale=0.85, texture_size=1024),
    "tin_can": Scan(CANS, "can_fish", scale=1.55),
}


class Surface(NamedTuple):
    folder: str
    tile: float  # metres that one repeat of the texture covers


SURFACES = {
    "floor": Surface("laminate_floor_02", 1.7),
    "wall": Surface("white_plaster_02", 1.0),
    **{name: Surface(name, tile) for name, tile in kitchen.TILE.items()},
}
SURFACE_TEXTURE_SIZE = 2048


def relative(path):
    """A path as the index stores it."""
    return os.path.relpath(path, HERE).replace("\\", "/")


# ---- textures ----
def convert_maps(files, size, metal):
    """Colour, normal and occlusion-roughness-metal maps as PNG. Returns {role: [png, original]}."""
    converted = {}
    for role, source in files.items():
        image = cv2.imread(source, cv2.IMREAD_COLOR)
        name = os.path.splitext(os.path.basename(source))[0].replace("_4k", "").replace("_2k", "")
        png = f"{name}{'' if metal else '_dull'}_{size}.png"
        if role == "orm":
            if "_arm" not in source:  # roughness only: no occlusion map
                no_occlusion = np.full(image.shape[:2], 255, np.uint8)
                image = np.stack([image[..., 0], image[..., 1], no_occlusion], 2)
            image[..., 0] = (image[..., 0] * metal).astype(np.uint8)
        if image.shape[0] != size:
            image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        path = os.path.join(OUT, png)
        if not os.path.exists(path):
            cv2.imwrite(path, image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        converted[role] = [png, relative(source)]
    return converted


def paint(entry):
    """The bare plaster scan is stained. Paint it: keep the fine texture, drop the stains.

    entry: the [png, original] of convert_maps(), which then points at the painted picture."""
    png, original = entry
    plaster = cv2.resize(
        cv2.imread(os.path.join(HERE, original)), (2048, 2048), interpolation=cv2.INTER_AREA
    ).astype(np.float32)
    grey = plaster.mean(2)
    fine_texture = grey - cv2.GaussianBlur(grey, (0, 0), 40)
    white = np.array([206, 217, 222])  # blue, green, red
    painted = white + 0.35 * fine_texture[..., None] + 0.06 * (plaster - plaster.mean((0, 1)))
    path = os.path.join(OUT, png)
    cv2.imwrite(path, np.clip(painted, 0, 255).astype(np.uint8))
    entry[1] = relative(path)


# ---- meshes ----
class Mesh(NamedTuple):
    points: np.ndarray
    normals: np.ndarray
    texcoords: np.ndarray
    triangles: np.ndarray


def merged(meshes):
    """Several meshes as one."""
    first = np.cumsum([0] + [len(mesh.points) for mesh in meshes])
    return Mesh(
        np.vstack([mesh.points for mesh in meshes]),
        np.vstack([mesh.normals for mesh in meshes]),
        np.vstack([mesh.texcoords for mesh in meshes]),
        np.vstack([mesh.triangles + start for mesh, start in zip(meshes, first)]),
    )


def write_obj(path, mesh):
    with open(path, "w", newline="\n") as file:
        file.writelines("v %.6f %.6f %.6f\n" % tuple(point) for point in mesh.points)
        file.writelines("vt %.6f %.6f\n" % (u, 1 - v) for u, v in mesh.texcoords)
        file.writelines("vn %.5f %.5f %.5f\n" % tuple(normal) for normal in mesh.normals)
        for a, b, c in mesh.triangles + 1:  # OBJ counts from 1
            file.write(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")


def box_mesh(low, high, tile):
    """A box whose texture runs at true scale on every face."""
    low, high = np.array(low, float), np.array(high, float)
    faces = []
    for axis in range(3):
        u, v = [(1, 2), (0, 2), (0, 1)][axis]
        for sign, end in ((-1, low), (1, high)):
            corners = np.zeros((4, 3))
            corners[:, axis] = end[axis]
            corners[:, u] = [low[u], high[u], high[u], low[u]]
            corners[:, v] = [low[v], low[v], high[v], high[v]]
            normal = np.zeros(3)
            normal[axis] = sign
            triangles = np.array([[0, 1, 2], [0, 2, 3]])
            if np.cross(corners[1] - corners[0], corners[2] - corners[0]) @ normal < 0:
                triangles = np.array([[0, 2, 1], [0, 3, 2]])
            texcoords = np.stack([corners[:, u], -corners[:, v]], 1) / tile
            faces.append(Mesh(corners, np.repeat(normal[None], 4, 0), texcoords, triangles))
    return merged(faces)


# ---- scans ----
COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}
COMPONENT_TYPES = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}  # codes of the glTF standard


class GltfFile:
    """A Poly Haven scan: a .gltf file with its .bin and textures beside it."""

    def __init__(self, name):
        self.folder = os.path.join(SOURCE, name)
        with open(
            glob.glob(os.path.join(self.folder, name + "_?k.gltf"))[0], encoding="utf-8"
        ) as file:
            self.gltf = json.load(file)
        with open(os.path.join(self.folder, name + ".bin"), "rb") as file:
            self.data = file.read()

    def array(self, index):
        accessor = self.gltf["accessors"][index]
        view = self.gltf["bufferViews"][accessor["bufferView"]]
        width = COMPONENTS[accessor["type"]]
        dtype = np.dtype(COMPONENT_TYPES[accessor["componentType"]])
        row_bytes = width * dtype.itemsize
        assert view.get("byteStride", row_bytes) == row_bytes
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        return np.frombuffer(self.data, dtype, accessor["count"] * width, start).reshape(-1, width)

    def meshes(self, node_name, turn, scale):
        """{material number: [Mesh]} of the nodes that contain a name, or of all of them."""
        found = {}
        for node in self.gltf["nodes"]:
            if "mesh" not in node or (node_name and node_name not in node["name"]):
                continue
            rotation = turn @ Rotation.from_quat(node.get("rotation", (0, 0, 0, 1))).as_matrix()
            shift = turn @ np.array(node.get("translation", (0, 0, 0)))
            for primitive in self.gltf["meshes"][node["mesh"]]["primitives"]:
                attributes = primitive["attributes"]
                mesh = Mesh(
                    scale * (self.array(attributes["POSITION"]) @ rotation.T + shift),
                    self.array(attributes["NORMAL"]) @ rotation.T,
                    self.array(attributes["TEXCOORD_0"]),
                    self.array(primitive["indices"]).reshape(-1, 3).astype(int),
                )
                found.setdefault(primitive["material"], []).append(mesh)
        return found

    def is_glass(self, material):
        return self.gltf["materials"][material].get("alphaMode") == "BLEND"

    def metallic_factor(self, material):
        look = self.gltf["materials"][material]["pbrMetallicRoughness"]
        return look.get("metallicFactor", 1)

    def texture_files(self, material):
        """{role: path} of the textures a material has."""
        material = self.gltf["materials"][material]
        look = material["pbrMetallicRoughness"]
        textures = {
            "rgb": look.get("baseColorTexture"),
            "orm": look.get("metallicRoughnessTexture"),
            "normal": material.get("normalTexture"),
        }
        files = {}
        for role, texture in textures.items():
            if texture:
                image = self.gltf["textures"][texture["index"]]["source"]
                files[role] = os.path.join(self.folder, self.gltf["images"][image]["uri"])
        return files


def rim_heights(points):
    """Height of a round dish's rim in 16 directions: the carved rim dips on one side."""
    direction = np.round(np.arctan2(points[:, 1], points[:, 0]) / (2 * np.pi) * 16).astype(int) % 16
    return [float(points[direction == i, 2].max()) for i in range(16)]


def convert(name):
    """Write a scan's meshes and textures. Returns its name and its entry in the index."""
    scan = SCANS[name]
    file = GltfFile(scan.folder)
    turn = Z_UP @ Z_UP if scan.on_side else Z_UP
    by_material = file.meshes(scan.node, turn, scan.scale)

    points = np.vstack([mesh.points for meshes in by_material.values() for mesh in meshes])
    low, high = points.min(0), points.max(0)
    origin = np.array([*(low + high)[:2] / 2, low[2]])  # middle of the footprint, on the ground

    entries = []
    for material, meshes in by_material.items():
        obj = f"{name}_{material}.obj"
        mesh = merged(meshes)
        write_obj(os.path.join(OUT, obj), mesh._replace(points=mesh.points - origin))
        is_glass = file.is_glass(material)
        textures = {} if is_glass else file.texture_files(material)
        maps = convert_maps(textures, scan.texture_size, file.metallic_factor(material))
        entries.append(dict(obj=obj, glass=is_glass, maps=maps))

    part = dict(size=(high - low).tolist(), meshes=entries)
    if name == "bowl":
        part["rim"] = rim_heights(points - origin)
    return name, part


# ---- room ----
def surface_texture(folder, *kinds):
    """The first picture there is of these kinds."""
    for kind in kinds:
        pattern = os.path.join(SOURCE, folder, "**", f"{folder}_{kind}_?k.jpg")
        for path in glob.glob(pattern, recursive=True):
            return path
    raise FileNotFoundError(f"no {' or '.join(kinds)} texture for {folder}")


def convert_surfaces():
    surfaces = {}
    for name, (folder, _) in SURFACES.items():
        files = dict(
            rgb=surface_texture(folder, "diff"),
            normal=surface_texture(folder, "nor_gl"),
            orm=surface_texture(folder, "arm", "rough"),
        )
        surfaces[name] = convert_maps(files, SURFACE_TEXTURE_SIZE, metal=0)
    paint(surfaces["wall"]["rgb"])
    return surfaces


def write_floor_and_walls():
    x_low, x_high, y_low, y_high = zip(*ROOMS.values())
    floor = box_mesh(
        (min(x_low), min(y_low), -0.05), (max(x_high), max(y_high), 0), SURFACES["floor"].tile
    )
    write_obj(os.path.join(OUT, "floor.obj"), floor)
    for i, (low, high) in enumerate(WALLS):
        write_obj(os.path.join(OUT, f"wall{i}.obj"), box_mesh(low, high, SURFACES["wall"].tile))


def convert_light():
    """Write the room's light. Returns the index entry for it."""
    path = os.path.join(SOURCE, "wooden_lounge", "wooden_lounge_8k.hdr")
    panorama = cv2.resize(
        cv2.imread(path, cv2.IMREAD_UNCHANGED), (2048, 1024), interpolation=cv2.INTER_AREA
    )[..., ::-1]
    # Part white balance: the wood-lined room is very yellow.
    average = panorama[panorama.mean(2) < 20].mean(0)
    gain = (average.mean() / average) ** 0.4
    turned = np.roll(panorama * gain, round(-SUN_SIDE / 360 * 2048), 1)
    light.write_ktx(np.minimum(turned, 400), os.path.join(HERE, "assets", "room.ktx"), 512)
    return dict(hdr=relative(path), turn=SUN_SIDE, gain=gain.tolist())


def main():
    os.makedirs(OUT, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        parts = dict(pool.map(convert, SCANS))
    surfaces = convert_surfaces()
    write_floor_and_walls()
    index = dict(parts=parts, surfaces=surfaces, room=convert_light())
    with open(os.path.join(OUT, "index.json"), "w") as file:
        json.dump(index, file, indent=1)
    print({name: np.round(part["size"], 3).tolist() for name, part in parts.items()})


if __name__ == "__main__":
    main()
