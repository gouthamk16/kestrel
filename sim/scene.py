"""The two-room home Kestrel works in: scanned furniture, objects and surfaces at real size, with simple shapes underneath for contact."""

import functools
import json
import os
from typing import NamedTuple

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
Geom = mujoco.mjtGeom
TEXTURE_ROLES = {
    role: getattr(mujoco.mjtTextureRole, f"mjTEXROLE_{role.upper()}")
    for role in ("rgb", "normal", "orm")
}

# ---- the building, in metres ----
# x and y limits of each floor.
ROOMS = {"dining": (-2.0, 2.6, -2.2, 2.2), "store": (-6.4, -2.12, -2.2, 2.2)}
WINDOWS = [(0.35, 2.15), (-5.2, -3.4)]  # x limits of the openings in the right-hand wall
DOOR = (-0.6, 0.6, 2.1)  # y limits and height of the doorway between the rooms

HOUSE_X0 = ROOMS["store"][0]
HOUSE_X1, HOUSE_Y0, HOUSE_Y1 = ROOMS["dining"][1:]
DIVIDER = ROOMS["store"][1], ROOMS["dining"][0]  # x limits of the wall between the rooms
DOORWAY_X = (ROOMS["store"][1] + ROOMS["dining"][0]) / 2
SILL, LINTEL = 0.85, 2.25  # bottom and top of the windows
WALL_THICKNESS = 0.12
WALL_HEIGHT = 3
WINDOW_WALL_HEIGHT = 4.8  # so the sun enters only through the glass


def _walls():
    """(low corner, high corner) of every block of wall."""
    t = WALL_THICKNESS
    outer = [
        ((HOUSE_X1, HOUSE_Y0 - t, 0), (HOUSE_X1 + t, HOUSE_Y1 + t, WALL_HEIGHT)),
        ((HOUSE_X0 - t, HOUSE_Y0 - t, 0), (HOUSE_X0, HOUSE_Y1 + t, WALL_HEIGHT)),
        ((HOUSE_X0, HOUSE_Y1, 0), (HOUSE_X1, HOUSE_Y1 + t, WALL_HEIGHT)),
    ]
    door_y0, door_y1, door_height = DOOR
    divider = [
        ((DIVIDER[0], HOUSE_Y0, 0), (DIVIDER[1], door_y0, WALL_HEIGHT)),
        ((DIVIDER[0], door_y1, 0), (DIVIDER[1], HOUSE_Y1, WALL_HEIGHT)),
        ((DIVIDER[0], door_y0, door_height), (DIVIDER[1], door_y1, WALL_HEIGHT)),
    ]
    # The window wall: full-height piers between the windows, then the wall below and above each.
    window_edges = [x for window in sorted(WINDOWS) for x in window]
    pier_edges = [HOUSE_X0 - t, *window_edges, HOUSE_X1 + t]
    piers = [
        ((x0, HOUSE_Y0 - t, 0), (x1, HOUSE_Y0, WINDOW_WALL_HEIGHT))
        for x0, x1 in zip(pier_edges[::2], pier_edges[1::2])
    ]
    around_windows = [
        ((x0, HOUSE_Y0 - t, z0), (x1, HOUSE_Y0, z1))
        for x0, x1 in WINDOWS
        for z0, z1 in ((0, SILL), (LINTEL, WINDOW_WALL_HEIGHT))
    ]
    return outer + divider + piers + around_windows


WALLS = _walls()

# ---- work surfaces ----
# pos: middle; top: height; half: half depth and half width; heading: the way the robot faces to work there, degrees.
SURFACES = {
    "dining table": dict(pos=(0.86, 0), top=0.799, half=(0.353, 0.567), heading=0),
    "bench": dict(pos=(-4.0, 1.84), top=0.799, half=(0.353, 0.567), heading=90),
    "sideboard": dict(pos=(-6.13, -0.45), top=0.680, half=(0.26, 1.22), heading=180),
}
STAND_BACK = 0.507  # how far short of a surface's near edge the base stands to work, m
REACH_IN = (0.083, 0.303)  # things are put down this far in from the near edge, m
REACH_SIDEWAYS = 0.36  # and at most this far to each side, m


def _describe_surface(surface):
    x, y = surface["pos"]
    half_depth, half_width = surface["half"]
    return (
        f"middle ({x}, {y}), top {surface['top']} high, "
        f"{2 * half_depth:.2f} deep, {2 * half_width:.2f} wide, work facing {surface['heading']} deg"
    )


PLACES = {name: _describe_surface(surface) for name, surface in SURFACES.items()}

# ---- things in the rooms ----
# Shapes that touch, and shapes that only show.
SOLID = dict(group=3, friction=[0.5, 0.005, 0.0001])
VISUAL = dict(contype=0, conaffinity=0, mass=0, group=2)

# Cameras that watch the robot from outside, and the stretch of x each one covers.
VIEWS = {"room": (DOORWAY_X, 9), "store": (-9, DOORWAY_X)}

# Loose objects: (mass in kg, sliding friction).
OBJECTS = {
    "apple": (0.18, 0.5),
    "lemon": (0.22, 0.5),
    "lime": (0.14, 0.5),
    "onion": (0.18, 0.5),
    "baseball": (0.145, 0.5),
    "croissant": (0.07, 0.5),
    "spray_can": (0.38, 0.4),
    "milk_can": (0.45, 0.4),
}


class Scenery(NamedTuple):
    """A scan that never moves."""

    scan: str
    x: float
    y: float
    z: float
    turn: float  # degrees
    contact: str | None  # contact shape: "hull", "box", or None if nothing can touch it


SCENERY = [
    # Dining table.
    Scenery("board", 1.06, 0.02, 0.799, 96, "hull"),
    Scenery("croissant", 1.05, 0.10, 0.840, 60, "hull"),
    Scenery("spoon", 1.09, -0.06, 0.840, 80, None),
    Scenery("teapot", 1.06, -0.42, 0.799, 30, "hull"),
    Scenery("saucer", 1.05, 0.42, 0.799, 0, "hull"),
    Scenery("cup", 1.05, 0.42, 0.806, 130, "hull"),
    # Dining room: cabinet and what stands on it.
    Scenery("cabinet", 2.32, 0.30, 0, -90, "box"),
    Scenery("plant", 2.33, 1.25, 0.68, 40, "hull"),
    Scenery("books", 2.34, 0.62, 0.68, -90, "box"),
    Scenery("tin", 2.30, -0.45, 0.68, 200, "hull"),
    Scenery("baseball", 2.22, -0.70, 0.68, 0, "hull"),
    Scenery("clock", 2.574, 0.15, 1.28, -90, None),
    # Dining room: chair, shelves and what stands on them.
    Scenery("chair", 0.95, 1.02, 0, -14, "box"),
    Scenery("shelves", -0.85, 1.92, 0, 0, "box"),
    Scenery("carton", -1.62, 1.35, 0, 25, "box"),
    Scenery("carton", -1.08, 1.93, 1.63, 88, "box"),
    Scenery("books", -0.72, 1.95, 1.125, 0, "box"),
    Scenery("plant", -1.22, 1.92, 1.125, 100, "hull"),
    Scenery("salt_box", -1.18, 1.84, 0.625, 20, "hull"),
    Scenery("milk_can", -1.02, 1.86, 0.625, 70, "hull"),
    Scenery("milk_can", -0.93, 1.96, 0.625, 200, "hull"),
    Scenery("fish_can", -0.80, 1.84, 0.625, 0, "hull"),
    Scenery("tin", -0.62, 1.90, 0.625, 150, "hull"),
    Scenery("teapot", -0.75, 1.92, 0.115, 60, "hull"),
    Scenery("lamp", 1.05, 0.05, 1.98, 0, None),
    # Store room: sideboard.
    Scenery("cabinet", -6.13, -0.45, 0, 90, "box"),
    Scenery("books", -6.27, -1.30, 0.68, 90, "box"),
    Scenery("plant", -6.24, 0.55, 0.68, 10, "hull"),
    Scenery("tin", -6.25, 0.25, 0.68, 40, "hull"),
    Scenery("clock", -6.374, -0.45, 1.45, 90, None),
    # Store room: bench and floor.
    Scenery("salt_box", -4.38, 2.07, 0.799, 15, "hull"),
    Scenery("tin", -3.60, 2.06, 0.799, 80, "hull"),
    Scenery("teapot", -3.80, 2.04, 0.799, 200, "hull"),
    Scenery("carton", -2.52, 1.80, 0, 5, "box"),
    Scenery("carton", -2.50, 1.83, 0.342, 50, "box"),
    Scenery("carton", -5.95, 1.75, 0, 80, "box"),
    Scenery("chair", -2.62, -1.70, 0, 130, "box"),
    Scenery("plant", -5.95, 1.72, 0.342, 0, "hull"),
    Scenery("lamp", -4.2, 0.1, 1.98, 0, None),
]


@functools.cache
def index():
    """What make_room.py wrote about each scan: its size, meshes and textures."""
    with open(os.path.join(HERE, "assets", "scans", "index.json")) as file:
        return json.load(file)


def size(name):
    """Length, width and height of a scan, m."""
    return np.array(index()["parts"][name]["size"])


# ---- geometry ----
def spot(surface, depth, sideways):
    """World x, y of a point `depth` metres in from a surface's near edge and `sideways` metres to the left, as seen by a robot facing it. Negative depths are in front."""
    surface = SURFACES[surface]
    x, y = surface["pos"]
    heading = np.radians(surface["heading"])
    cos, sin = np.cos(heading), np.sin(heading)
    ahead = depth - surface["half"][0]
    return np.array([x + cos * ahead - sin * sideways, y + sin * ahead + cos * sideways])


def local(surface, point):
    """The inverse of spot, measured from the surface's middle: metres beyond it and to its left."""
    surface = SURFACES[surface]
    heading = np.radians(surface["heading"])
    cos, sin = np.cos(heading), np.sin(heading)
    dx, dy = np.asarray(point)[:2] - surface["pos"]
    return np.array([cos * dx + sin * dy, cos * dy - sin * dx])


def quat(rotation):
    """The quaternion of a rotation matrix."""
    result = np.zeros(4)
    mujoco.mju_mat2Quat(result, np.ravel(rotation))
    return result


def multiply_quats(first, second):
    result = np.zeros(4)
    mujoco.mju_mulQuat(result, np.array(first, float), np.array(second, float))
    return result


def yaw(degrees):
    """The quaternion of a turn about the vertical."""
    half = np.radians(degrees) / 2
    return [np.cos(half), 0, 0, np.sin(half)]


def aim(eye, target):
    """Camera axes for looking from one point at another."""
    backward = np.subtract(eye, target)
    backward = backward / np.linalg.norm(backward)
    right = np.cross((0, 0, 1), backward)
    right = right / np.linalg.norm(right)
    return [*right, *np.cross(backward, right)]


def box_between(low, high):
    """MuJoCo's half size and middle for a box between two corners."""
    return dict(size=(np.array(high) - low) / 2, pos=(np.array(high) + low) / 2)


# ---- scans ----
def add_material(spec, name, maps):
    """Add a textured material, unless the model has it already."""
    if spec.material(name):
        return
    material = spec.add_material(name=name, rgba=[1, 1, 1, 1], roughness=1, metallic=1)
    for role, (png, _) in maps.items():
        if not spec.texture(png):
            # The shader itself decodes colour; marking the file sRGB here would decode it twice.
            spec.add_texture(
                name=png,
                type=mujoco.mjtTexture.mjTEXTURE_2D,
                file=f"scans/{png}",
                colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR,
            )
        material.textures[TEXTURE_ROLES[role]] = png


def add_mesh(spec, name):
    """Add a scanned mesh, unless the model has it already. Returns its name."""
    if not spec.mesh(name):
        spec.add_mesh(
            name=name,
            file=f"../scans/{name}.obj",
            inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
            maxhullvert=80,
        )
    return name


def add_scan(
    spec, body, name, looks, contact="hull", pos=(0, 0, 0), quat=(1, 0, 0, 0), **contact_options
):
    """Put a scan's visual meshes on a body, with an invisible contact shape: "hull", "box" or None."""
    for part in index()["parts"][name]["meshes"]:
        if part["glass"]:
            continue
        mesh = part["obj"][:-4]
        if looks:
            add_material(spec, mesh, part["maps"])
            body.add_geom(
                type=Geom.mjGEOM_MESH,
                meshname=add_mesh(spec, mesh),
                material=mesh,
                **VISUAL,
                pos=pos,
                quat=quat,
            )
        if contact == "hull":
            body.add_geom(
                type=Geom.mjGEOM_MESH,
                meshname=add_mesh(spec, mesh),
                group=3,
                pos=pos,
                quat=quat,
                **contact_options,
            )
    if contact == "box":
        scan_size = size(name)
        body.add_geom(
            type=Geom.mjGEOM_BOX,
            size=scan_size / 2,
            pos=np.array(pos) + (0, 0, scan_size[2] / 2),
            quat=quat,
            group=3,
            **contact_options,
        )


def add_bowl(spec, looks):
    """The scan is hollow but a contact hull is not, so contact uses a floor and a ring of slabs fitted to the scan's inner and outer walls."""
    bowl = spec.worldbody.add_body(name="bowl")
    bowl.add_freejoint(name="bowl")
    add_scan(spec, bowl, "bowl", looks, None)
    bowl.add_geom(
        type=Geom.mjGEOM_CYLINDER, size=[0.044, 0.007, 0], pos=[0, 0, 0.007], mass=0.08, **SOLID
    )

    # The wall leans outward from (radius, height) `foot` up to `rim_radius` at `rim_height`.
    foot = np.array([0.046, 0.004])
    rim_radius, rim_height = 0.0625, 0.073
    slope = (rim_radius - foot[0]) / (rim_height - foot[1])
    half_tilt = np.arctan(slope) / 2
    rim_heights = index()["parts"]["bowl"]["rim"]  # the carved rim dips on one side
    slabs = len(rim_heights)
    for i, top in enumerate(rim_heights):
        angle = 2 * np.pi * i / slabs
        wall = np.array([slope, 1]) * (top - foot[1])
        radius, height = foot + wall / 2
        bowl.add_geom(
            type=Geom.mjGEOM_BOX,
            size=[0.006, np.pi * rim_radius / slabs * 1.02, np.hypot(*wall) / 2],
            pos=[radius * np.cos(angle), radius * np.sin(angle), height],
            quat=multiply_quats(
                yaw(np.degrees(angle)), [np.cos(half_tilt), 0, np.sin(half_tilt), 0]
            ),
            mass=0.12 / slabs,
            **SOLID,
        )


# ---- the rooms ----
def add_room(spec, looks):
    """Floor and walls, with skirting, door frame and windows when looks matter."""
    world = spec.worldbody
    world.add_geom(
        name="floor",
        type=Geom.mjGEOM_PLANE,
        size=[8, 4, 0.1],
        friction=[0.8, 0.005, 0.0001],
        group=3,
    )
    for low, high in WALLS:
        world.add_geom(type=Geom.mjGEOM_BOX, **box_between(low, high), group=3)
    if not looks:
        return

    paint = spec.add_material(name="paint", rgba=[0.86, 0.85, 0.82, 1], roughness=0.45, metallic=0)
    for name in ("floor", "wall"):
        add_material(spec, name, index()["surfaces"][name])
    for name in ("floor", *(f"wall{i}" for i in range(len(WALLS)))):
        world.add_geom(
            type=Geom.mjGEOM_MESH,
            meshname=add_mesh(spec, name),
            material=name.rstrip("0123456789"),
            contype=0,
            conaffinity=0,
            group=2,
        )
    for low, high in [*_skirting_boards(), *_door_frame(), *_window_frames()]:
        world.add_geom(
            type=Geom.mjGEOM_BOX,
            **box_between(low, high),
            contype=0,
            conaffinity=0,
            group=2,
            material=paint.name,
        )


def _skirting_boards():
    """(low corner, high corner) of the boards round each room, broken at the doorway."""
    thickness, height = 0.014, 0.09
    door_y0, door_y1, _ = DOOR
    for x0, x1, y0, y1 in ROOMS.values():
        yield (x0, y1 - thickness, 0), (x1, y1, height)
        yield (x0, y0, 0), (x1, y0 + thickness, height)
        for x in (x0, x1 - thickness):
            on_divider = x + thickness / 2 > DIVIDER[0] - 0.02 and x < DIVIDER[1] + 0.02
            runs = ((y0, door_y0), (door_y1, y1)) if on_divider else ((y0, y1),)
            for start, end in runs:
                yield (x, start, 0), (x + thickness, end, height)


def _door_frame():
    width, overhang = 0.07, 0.015
    y0, y1, height = DOOR
    x0, x1 = DIVIDER[0] - overhang, DIVIDER[1] + overhang
    yield (x0, y0 - width, 0), (x1, y0, height)
    yield (x0, y1, 0), (x1, y1 + width, height)
    yield (x0, y0 - width, height), (x1, y1 + width, height + width)


def _window_frames():
    """A sill, four edges and a cross of glazing bars for each window."""
    y = HOUSE_Y0 - 0.06
    middle_z = (SILL + LINTEL) / 2
    for x0, x1 in WINDOWS:
        yield (x0 - 0.06, HOUSE_Y0 - WALL_THICKNESS, SILL - 0.03), (
            x1 + 0.06,
            HOUSE_Y0 + 0.05,
            SILL,
        )
        middle_x = (x0 + x1) / 2
        bars = (
            ((x0, LINTEL - 0.05), (x1, LINTEL)),
            ((x0, SILL), (x1, SILL + 0.05)),
            ((x0, SILL), (x0 + 0.05, LINTEL)),
            ((x1 - 0.05, SILL), (x1, LINTEL)),
            ((middle_x - 0.025, SILL), (middle_x + 0.025, LINTEL)),
            ((x0, middle_z - 0.015), (x1, middle_z + 0.015)),
        )
        for (low_x, low_z), (high_x, high_z) in bars:
            yield (low_x, y - 0.03, low_z), (high_x, y + 0.03, high_z)


def light_room(spec):
    """Light from a photographed room, a sun through the windows, and the renderer's own settings."""
    world = spec.worldbody
    spec.add_texture(
        name="room",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        file="room.ktx",
        content_type="image/ktx",
    )
    world.add_light(
        name="room", type=mujoco.mjtLightType.mjLIGHT_IMAGE, texture="room", intensity=15000
    )
    world.add_light(
        name="sun",
        pos=[1.6, -2.6, 1.9],
        dir=[-0.34, 1, -0.46],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        intensity=120000,
        diffuse=[1, 0.93, 0.82],
        bulbradius=0.03,
        castshadow=True,
    )
    renderer_settings = {
        "ao.enabled": 1,
        "ao.bent_normals": 1,
        "bloom.enabled": 1,
        "bloom.strength": 0.06,
        "cg.exposure": 0.15,
    }
    for name, value in renderer_settings.items():
        spec.add_numeric(name=f"filament.{name}", data=[value])
    spec.add_text(name="filament.shadows.type", data="pcss")
    spec.add_text(name="filament.cg.tone_mapping", data="filmic")


def empty_rooms(looks=True):
    """The robot in the empty rooms. looks=False leaves out everything that only cameras need, which loads faster and behaves identically."""
    spec = mujoco.MjSpec.from_file(os.path.join(HERE, "assets", "kestrel.xml"))
    spec.meshdir = os.path.join(HERE, "assets", "robot")
    spec.texturedir = os.path.join(HERE, "assets")
    spec.visual.quality.shadowsize = 4096
    # Cameras see from 5 mm to 50 m, so a held object stays visible to the wrist.
    spec.stat.extent = 5
    spec.visual.map.znear = 0.001
    spec.visual.map.zfar = 10

    add_room(spec, looks)
    if looks:
        light_room(spec)

    spec.worldbody.add_camera(
        name="room", pos=[2.35, -1.75, 1.75], xyaxes=[0.66, 0.75, 0, -0.27, 0.24, 0.93], fovy=48
    )
    store_eye = (-2.4, -1.75, 1.9)
    spec.worldbody.add_camera(
        name="store", pos=[*store_eye], xyaxes=aim(store_eye, (-4.5, 1.2, 0.85)), fovy=52
    )
    return spec


def add_table(spec, name, looks):
    """One of the two tables, at its place in SURFACES."""
    surface = SURFACES[name]
    (half_depth, half_width), top = surface["half"], surface["top"]
    table = spec.worldbody.add_body(
        name=name, pos=[*surface["pos"], 0], quat=yaw(surface["heading"])
    )
    add_scan(spec, table, "table", looks, None, quat=yaw(90))

    def add_block(half_size, middle):
        table.add_geom(size=half_size, pos=middle, type=Geom.mjGEOM_BOX, **SOLID)

    add_block([half_depth, half_width, 0.013], [0, 0, top - 0.013])  # top
    add_block([0.271, 0.486, 0.021], [0, 0, top - 0.047])  # frame
    for x_sign, y_sign in ((1, 1), (1, -1), (-1, 1), (-1, -1)):  # legs
        add_block([0.027, 0.027, 0.387], [x_sign * 0.271, y_sign * 0.486, 0.387])


def add_scenery(spec, scenery, loose_objects, looks):
    """Place the scans that never move, except those that this task has as loose objects."""
    for i, item in enumerate(scenery):
        if item.scan in loose_objects:
            continue
        body = spec.worldbody.add_body(
            name=f"{item.scan}_scenery{i}", pos=[item.x, item.y, item.z], quat=yaw(item.turn)
        )
        add_scan(spec, body, item.scan, looks, item.contact)


def add_object(spec, name, looks, mass, friction):
    """A loose scanned object, its origin in its middle."""
    body = spec.worldbody.add_body(name=name)
    body.add_freejoint(name=name)
    add_scan(
        spec,
        body,
        name,
        looks,
        "hull",
        pos=(0, 0, -size(name)[2] / 2),
        mass=mass,
        friction=[friction, 0.01, 0.002],
        condim=6,
    )


def build(objects, looks=True):
    """Dining room and store room."""
    spec = empty_rooms(looks)
    for name in ("dining table", "bench"):
        add_table(spec, name, looks)
    add_scenery(spec, SCENERY, objects, looks)
    for name in objects:
        add_object(spec, name, looks, *OBJECTS[name])
    add_bowl(spec, looks)
    return spec
