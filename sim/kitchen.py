"""The home's second version: the store room is a kitchen with a drawer and cupboard that open, a sink, a dish rack, a bin, dishes that get dirty, and a robot vacuum."""

import functools

import mujoco
import numpy as np

import scene
import shapes
from scene import SOLID, VISUAL, Geom, Scenery, yaw

# ---- where things are, in metres ----
WORKTOP = 0.90  # height
FRONT = -1.60  # y of the cupboard fronts
WALL = -2.20  # y of the wall behind them
SINK = (-4.89, -4.39, -2.06, -1.70)  # basin x and y limits
SINK_FLOOR = 0.72
RACK = (-3.85, -1.84)  # middle of the dish rack
RACK_SLOT = 0.05  # gap between its wires
BIN = (-2.42, -1.05, 0.15, 0.42)  # x, y, radius, height
LARDER = (-4.45, -3.55, 1.84)  # x limits and front
LARDER_SHELVES = (0.80, 1.12, 1.44, 1.76)  # heights
DRAWER = (-5.79, -5.09, 0.775)  # x limits and handle height of the drawer that opens

# A plate's rim: inner and outer radius, and their heights.
RIM = (0.078, 0.112, 0.032, 0.036)
# Where dirt sticks to a plate.
SMEAR_SPOTS = np.array(
    [(0.0, 0.0), (0.036, 0.012), (-0.020, 0.034), (-0.030, -0.022), (0.018, -0.038)]
)

# Scanned loose objects: (mass in kg, sliding friction).
SCANNED = {
    "milk_can": scene.OBJECTS["milk_can"],
    "salt_box": (0.40, 0.4),
    "tin_can": (0.06, 0.4),
}

# The furniture, in words.
PLACES = {
    "worktop": "along the wall at y -2.2, top 0.90 high, front edge at y -1.58; "
    "from x -6.32 stove, drawers, sink, dish rack, to x -2.59",
    "cutlery drawer": f"top drawer at x {DRAWER[0]} to {DRAWER[1]}; "
    f"its handle is a level bar at z {DRAWER[2]}, y {FRONT + 0.04:.2f}; it slides out toward +y",
    "sink": f"basin x {SINK[0]} to {SINK[1]}, y {SINK[2]} to {SINK[3]}, bottom {SINK_FLOOR}; "
    "the tap stands behind it",
    "dish rack": f"middle ({RACK[0]}, {RACK[1]}) on the worktop; "
    f"plates stand upright in it, edge-on to someone facing the wall, {RACK_SLOT} apart",
    "food cupboard": f"x {LARDER[0]} to {LARDER[1]}, front y {LARDER[2]}, "
    f"shelves at {LARDER_SHELVES}; two doors hinged at the outer sides, "
    "upright bar handles 0.06 either side of the middle at z 1.05 to 1.25",
    "bin": f"open top, middle ({BIN[0]}, {BIN[1]}), radius {BIN[2]}, {BIN[3]} high",
}


def _is_kept(item):
    """Keep the dining room's scenery, but not what stands on the dining table."""
    on_table = 0.4 < item.x < 1.3 and 0.7 < item.z < 0.9
    return item.x > scene.DOORWAY_X and not on_table


SCENERY = [item for item in scene.SCENERY if _is_kept(item)] + [
    # On and beside the worktop.
    Scenery("stove", -6.058, -1.885, 0, 180, "box"),
    Scenery("pot", -5.95, -1.98, WORKTOP, 160, "hull"),
    Scenery("microwave", -2.88, -1.96, WORKTOP, 180, "box"),
    Scenery("bananas", -3.33, -1.98, WORKTOP, 35, "hull"),
    Scenery("jug", -5.35, -2.02, WORKTOP, 200, "hull"),
    Scenery("cleaner", -4.22, -2.09, WORKTOP, 60, "hull"),
    Scenery("cake", -5.62, -1.93, WORKTOP, 20, "hull"),
    # In and on the food cupboard.
    Scenery("tin", -3.72, 2.02, 1.44, 20, "hull"),
    Scenery("teapot", -4.20, 2.02, 1.44, 200, "hull"),
    Scenery("books", -4.05, 2.03, 2.10, 0, "box"),
    Scenery("plant", -3.68, 2.02, 2.10, 0, "hull"),
    # The rest of the room.
    Scenery("cabinet", -6.13, 0.60, 0, 90, "box"),
    Scenery("plant", -6.24, 1.45, 0.68, 10, "hull"),
    Scenery("books", -6.27, -0.15, 0.68, 90, "box"),
    Scenery("clock", -6.374, 0.60, 1.45, 90, None),
    Scenery("chair", -2.62, 1.75, 0, 40, "box"),
    Scenery("lamp", -4.2, 0.1, 1.98, 0, None),
]

# ---- looks ----
# Plain finishes: (colour, roughness, metal).
PLAIN = {
    "steel": ((0.72, 0.72, 0.73), 0.28, 1),
    "brushed": ((0.86, 0.86, 0.87), 0.42, 0.75),
    "chrome": ((0.82, 0.83, 0.84), 0.08, 1),
    "iron": ((0.10, 0.10, 0.11), 0.45, 1),
    "cream": ((0.80, 0.78, 0.72), 0.38, 0),
    "shade": ((0.24, 0.22, 0.20), 0.7, 0),
    "glaze": ((0.90, 0.89, 0.85), 0.12, 0),
    "rim": ((0.09, 0.16, 0.30), 0.15, 0),
    "clay": ((0.16, 0.33, 0.36), 0.22, 0),
    "paper": ((0.88, 0.87, 0.84), 0.9, 0),
    "scourer": ((0.05, 0.22, 0.09), 0.95, 0),
    "foam": ((0.86, 0.66, 0.12), 0.95, 0),
    "sauce": ((0.36, 0.045, 0.012), 0.3, 0),
    "gravy": ((0.16, 0.075, 0.025), 0.4, 0),
    "white": ((0.84, 0.84, 0.85), 0.3, 0),
    "black": ((0.02, 0.02, 0.022), 0.25, 0),
    "light": ((0.1, 0.9, 0.4), 0.3, 0),
}
# Scanned finishes: metres per repeat.
TILE = {"kitchen_wood": 0.6, "terrazzo_tiles": 2.0, "long_white_tiles": 1.27}


class Maker:
    """Adds the looks and the contact shape of a part together. With looks off only the contact shapes are made."""

    def __init__(self, spec, looks):
        self.spec = spec
        self.looks = looks
        self.unnamed_meshes = 0

    def paint(self, finish):
        """Make sure a finish exists as a material. Returns its name."""
        if finish in PLAIN and not self.spec.material(finish):
            colour, roughness, metallic = PLAIN[finish]
            self.spec.add_material(
                name=finish, rgba=[*colour, 1], roughness=roughness, metallic=metallic
            )
        return finish

    def show(self, body, shape, finish, name=None, pos=(0, 0, 0)):
        """Add a shape that is only seen."""
        if not self.looks:
            return
        self.unnamed_meshes += 1
        mesh = shapes.add_to_spec(self.spec, name or f"kitchen_{self.unnamed_meshes}", *shape)
        body.add_geom(
            type=Geom.mjGEOM_MESH,
            meshname=mesh,
            material=self.paint(finish),
            **VISUAL,
            pos=pos,
            quat=(1, 0, 0, 0),
        )

    def box(self, body, low, high, finish, edge=0.002, **contact_options):
        """A box between two corners, seen and solid."""
        low, high = np.array(low, float), np.array(high, float)
        self.show(body, shapes.block(low, high, TILE.get(finish, 1), edge), finish)
        body.add_geom(
            type=Geom.mjGEOM_BOX, **scene.box_between(low, high), **(SOLID | contact_options)
        )

    def bar(self, body, points, radius, finish, side, bend=0.02, **contact_options):
        """A round bar through some points with rounded bends, seen and solid. side: a direction square to the whole bar."""
        path = shapes.round_corners(points, bend)
        self.show(body, shapes.sweep(path, radius, radius, side), finish)
        for start, end in zip(points, points[1:]):
            body.add_geom(
                type=Geom.mjGEOM_CAPSULE,
                fromto=[*start, *end],
                size=[radius, 0, 0],
                **(SOLID | contact_options),
            )

    def handle(self, body, start, end, outward, **contact_options):
        """A steel bar handle that stands 4 cm off a door or drawer."""
        start, end, outward = (np.array(v, float) for v in (start, end, outward))
        along = (end - start) / np.linalg.norm(end - start)
        points = [start, start + 0.04 * outward, end + 0.04 * outward, end]
        side = np.cross(along, outward)
        self.bar(body, points, 0.006, "steel", side, bend=0.012, **contact_options)


def add_contact_ring(body, slabs, inner, outer, thickness, mass, **contact_options):
    """Contact slabs round a cone between two (radius, height) circles."""
    (r0, z0), (r1, z1) = inner, outer
    run = np.array([r1 - r0, z1 - z0])
    half_tilt = -np.arctan2(run[1], run[0]) / 2
    radius = (r0 + r1) / 2
    for i in range(slabs):
        angle = 2 * np.pi * i / slabs
        body.add_geom(
            type=Geom.mjGEOM_BOX,
            size=[np.hypot(*run) / 2, np.pi * max(r0, r1) / slabs * 1.02, thickness / 2],
            pos=[radius * np.cos(angle), radius * np.sin(angle), (z0 + z1) / 2],
            quat=scene.multiply_quats(
                yaw(np.degrees(angle)), [np.cos(half_tilt), 0, np.sin(half_tilt), 0]
            ),
            mass=mass / slabs,
            **(SOLID | contact_options),
        )


# ---- fixed furniture ----
def add_units(maker, world):
    """Cupboards, worktop and splashback along the window wall."""
    left, right, back = DRAWER[0], -2.59, WALL + 0.005
    maker.box(world, (left, back, 0), (right, FRONT - 0.06, 0.10), "shade")  # plinth
    for x in (left, DRAWER[1], -4.19, -3.29, right):  # uprights
        maker.box(
            world, (x - 0.009, back, 0.10), (x + 0.009, FRONT - 0.02, WORKTOP - 0.04), "cream"
        )
    maker.box(world, (left, back, 0.10), (right, back + 0.01, WORKTOP - 0.04), "cream")  # back
    # The drawer runs over this board.
    maker.box(world, (left, back, 0.67), (DRAWER[1], FRONT - 0.02, 0.685), "cream")

    _add_unit_fronts(maker, world, left, right)

    # The worktop, in four pieces round the sink.
    sink_x0, sink_x1, sink_y0, sink_y1 = SINK
    overhang = FRONT + 0.02
    for low, high in (
        ((left, back), (sink_x0, overhang)),
        ((sink_x1, back), (right, overhang)),
        ((sink_x0, back), (sink_x1, sink_y0)),
        ((sink_x0, sink_y1), (sink_x1, overhang)),
    ):
        maker.box(world, (*low, WORKTOP - 0.04), (*high, WORKTOP), "terrazzo_tiles")

    # Splashback, its top edge, and the panel between the wall and the stove.
    maker.box(
        world,
        (-6.40, back - 0.06, WORKTOP),
        (-2.12, back + 0.008, 1.28),
        "long_white_tiles",
        edge=0.001,
    )
    maker.box(world, (-6.40, back - 0.06, 1.28), (-2.12, back + 0.03, 1.30), "cream")
    maker.box(world, (-6.40, back, 0), (-6.325, FRONT, WORKTOP), "cream")


def _add_unit_fronts(maker, world, left, right):
    """Two fixed drawer fronts with level handles, then six cupboard doors with upright ones."""
    drawers = [(left, DRAWER[1], 0.10, 0.38), (left, DRAWER[1], 0.385, 0.675)]
    door_edges = [-5.09, -4.64, -4.19, -3.74, -3.29, -2.94, right]
    doors = [(x0, x1, 0.10, 0.855) for x0, x1 in zip(door_edges, door_edges[1:])]
    outward = (0, 1, 0)

    for x0, x1, bottom, top in drawers:
        maker.box(
            world, (x0 + 0.002, FRONT - 0.02, bottom), (x1 - 0.002, FRONT, top), "kitchen_wood"
        )
        middle, z = (x0 + x1) / 2, top - 0.09
        maker.handle(world, (middle - 0.10, FRONT, z), (middle + 0.10, FRONT, z), outward)

    for i, (x0, x1, bottom, top) in enumerate(doors):
        maker.box(
            world, (x0 + 0.002, FRONT - 0.02, bottom), (x1 - 0.002, FRONT, top), "kitchen_wood"
        )
        x = x1 - 0.05 if i % 2 == 0 else x0 + 0.05  # handles of a pair meet in the middle
        z = top - 0.09
        maker.handle(world, (x, FRONT, z - 0.16), (x, FRONT, z), outward)


def add_sink(maker, world):
    """A steel basin let into the worktop, with a drain and a tap."""
    x0, x1, y0, y1 = SINK
    t = 0.006  # sheet thickness
    rim = WORKTOP + 0.002
    for low, high in (
        ((x0 - t, y0 - t, SINK_FLOOR - t), (x1 + t, y1 + t, SINK_FLOOR)),
        ((x0 - t, y0, SINK_FLOOR), (x0, y1, rim)),
        ((x1, y0, SINK_FLOOR), (x1 + t, y1, rim)),
        ((x0 - t, y0 - t, SINK_FLOOR), (x1 + t, y0, rim)),
        ((x0 - t, y1, SINK_FLOOR), (x1 + t, y1 + t, rim)),
    ):
        maker.box(world, low, high, "brushed")

    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    drain = [(0.042, 0), (0.040, 0.003), (0.030, 0.003), (0.026, 0.001), (0, 0.001)]
    drain_hole = [(0.018, 0.001), (0.018, 0.0015), (0, 0.0015)]
    maker.show(world, shapes.lathe(drain), "chrome", pos=(x, y, SINK_FLOOR))
    maker.show(world, shapes.lathe(drain_hole), "shade", pos=(x, y, SINK_FLOOR))

    tap_y = y0 - 0.05
    tap_base = [(0.027, 0), (0.027, 0.008), (0.018, 0.014), (0.016, 0.05), (0, 0.05)]
    maker.show(world, shapes.lathe(tap_base), "chrome", pos=(x, tap_y, WORKTOP))
    spout = [
        (x, tap_y, WORKTOP + 0.04),
        (x, tap_y, WORKTOP + 0.30),
        (x, y0 + 0.11, WORKTOP + 0.30),
        (x, y0 + 0.11, WORKTOP + 0.22),
    ]
    maker.bar(world, spout, 0.011, "chrome", (1, 0, 0), bend=0.06)
    lever = [(x + 0.02, tap_y, WORKTOP + 0.035), (x + 0.075, tap_y, WORKTOP + 0.065)]
    maker.bar(world, lever, 0.005, "chrome", (0, 1, 0))


def add_rack(maker, world):
    """A wire dish rack on a tray: long wires underneath, and hoops that plates stand between."""
    x, y = RACK
    slots = 8
    half_length, half_depth = RACK_SLOT * slots / 2, 0.15
    z = WORKTOP + 0.008
    for dy in (-half_depth, -0.055, 0.055, half_depth):
        wire = [(x - half_length, y + dy, z), (x + half_length, y + dy, z)]
        maker.bar(world, wire, 0.003, "steel", (0, 1, 0))
    for i in range(slots + 1):
        hoop_x = x - half_length + i * RACK_SLOT
        hoop = [
            (hoop_x, y - half_depth, z),
            (hoop_x, y - half_depth + 0.02, z + 0.09),
            (hoop_x, y + half_depth - 0.06, z + 0.09),
            (hoop_x, y + half_depth, z),
        ]
        maker.bar(world, hoop, 0.0022, "steel", (1, 0, 0))
    maker.box(
        world,
        (x - half_length - 0.02, y - half_depth - 0.02, WORKTOP),
        (x + half_length + 0.02, y + half_depth + 0.02, WORKTOP + 0.004),
        "white",
    )


# ---- furniture that moves ----
def add_larder(maker, world):
    """The food cupboard: fixed fronts below, and two hinged doors above."""
    left, right, front = LARDER
    back = -WALL - 0.005
    middle = (left + right) / 2

    # The case.
    maker.box(world, (left, front + 0.02, 0), (right, back, 0.08), "shade")
    for x in (left, right - 0.018):
        maker.box(world, (x, front, 0.08), (x + 0.018, back, 2.10), "cream")
    maker.box(world, (left, back - 0.01, 0.08), (right, back, 2.10), "cream")
    maker.box(world, (left, front, 2.08), (right, back, 2.10), "cream")
    for z in LARDER_SHELVES:
        setback = 0.0 if z == LARDER_SHELVES[0] else 0.02
        maker.box(
            world, (left + 0.018, front + setback, z - 0.018), (right - 0.018, back, z), "cream"
        )

    # Fixed fronts below.
    for x0, x1, x in ((left, middle, middle - 0.06), (middle, right, middle + 0.06)):
        maker.box(
            world, (x0 + 0.002, front - 0.02, 0.08), (x1 - 0.002, front, 0.775), "kitchen_wood"
        )
        maker.handle(world, (x, front - 0.02, 0.50), (x, front - 0.02, 0.70), (0, -1, 0))

    # Doors. inward: the way from the hinge to the middle.
    for name, hinge, inward in (("cupboard_left", left, 1), ("cupboard_right", right, -1)):
        door = world.add_body(name=name, pos=[hinge, front, 0])
        door.add_joint(
            name=name,
            axis=[0, 0, -inward],
            range=[0, 2.0],
            limited=1,
            damping=[0.8, 0, 0],
            frictionloss=0.4,
            armature=0.05,
        )
        x0, x1 = sorted((inward * 0.002, inward * (middle - left - 0.002)))
        maker.box(door, (x0, -0.02, 0.785), (x1, 0, 2.098), "kitchen_wood", mass=4)
        x = inward * (middle - left - 0.06)
        maker.handle(door, (x, -0.02, 1.05), (x, -0.02, 1.25), (0, -1, 0), mass=0.05)


def add_drawer(maker, world):
    """The cutlery drawer, which slides out."""
    left, right, handle_z = DRAWER
    half_width = (right - left) / 2
    drawer = world.add_body(name="drawer", pos=[left + half_width, FRONT, 0])
    drawer.add_joint(
        name="drawer",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[0, 1, 0],
        range=[0, 0.36],
        limited=1,
        damping=[12, 0, 0],
        frictionloss=4,
        armature=0.2,
    )
    maker.box(
        drawer,
        (0.002 - half_width, -0.02, 0.68),
        (half_width - 0.002, 0, 0.855),
        "kitchen_wood",
        mass=1.5,
    )
    maker.handle(drawer, (-0.10, 0, handle_z), (0.10, 0, handle_z), (0, 1, 0), mass=0.05)

    inside = half_width - 0.03
    for low, high in (
        ((-inside, -0.50, 0.69), (inside, -0.02, 0.70)),  # floor
        ((-inside, -0.50, 0.70), (0.012 - inside, -0.02, 0.80)),  # left side
        ((inside - 0.012, -0.50, 0.70), (inside, -0.02, 0.80)),  # right side
        ((-inside, -0.50, 0.70), (inside, -0.488, 0.80)),  # back
    ):
        maker.box(drawer, low, high, "cream", mass=0.5)


def add_bin(maker, world):
    """An open steel bin."""
    x, y, radius, height = BIN
    bin_body = world.add_body(name="bin", pos=[x, y, 0])
    profile = [
        (0, 0),
        (radius - 0.024, 0),
        (radius + 0.003, height),
        (radius, height + 0.003),
        (radius - 0.004, height),
        (radius - 0.03, 0.004),
        (0, 0.004),
    ]
    maker.show(bin_body, shapes.lathe(profile), "steel")
    bin_body.add_geom(
        type=Geom.mjGEOM_CYLINDER, size=[radius - 0.025, 0.003, 0], pos=[0, 0, 0.004], **SOLID
    )
    add_contact_ring(
        bin_body, 16, inner=(radius - 0.025, 0), outer=(radius, height), thickness=0.006, mass=1
    )


def add_vacuum(maker, world):
    """A round robot vacuum that slides and turns on the floor."""
    radius = 0.165
    vacuum = world.add_body(name="vacuum", pos=[0, 0, 0])
    slide, hinge = mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE
    for name, kind, axis in (
        ("vac_x", slide, (1, 0, 0)),
        ("vac_y", slide, (0, 1, 0)),
        ("vac_turn", hinge, (0, 0, 1)),
    ):
        vacuum.add_joint(name=name, type=kind, axis=axis, damping=[0.5, 0, 0])
    vacuum.add_geom(
        type=Geom.mjGEOM_CYLINDER,
        size=[radius, 0.034, 0],
        pos=[0, 0, 0.048],
        mass=3.4,
        group=3,
        friction=[0.2, 0.005, 0.0001],
    )

    shell = [
        (0, 0.012),
        (radius - 0.012, 0.012),
        (radius, 0.020),
        (radius, 0.058),
        (radius - 0.003, 0.060),
    ]
    lid = [(radius - 0.003, 0.060), (radius - 0.004, 0.074), (radius - 0.012, 0.081), (0, 0.082)]
    turret = [(0.040, 0.081), (0.040, 0.094), (0.036, 0.098), (0, 0.098)]
    button = [(0.014, 0.0815), (0.014, 0.0835), (0.012, 0.0845), (0, 0.0845)]
    lamp = [(0.004, 0.084), (0.004, 0.0852), (0, 0.0852)]
    maker.show(vacuum, shapes.lathe(shell), "black")
    maker.show(vacuum, shapes.lathe(lid), "white")
    maker.show(vacuum, shapes.lathe(turret), "black", pos=(-0.04, 0, 0))
    maker.show(vacuum, shapes.lathe(button), "chrome", pos=(0.07, 0, 0))
    maker.show(vacuum, shapes.lathe(lamp), "light", pos=(0.07, 0, 0))


# ---- things to pick up ----
def add_plate(maker, body):
    r0, r1, z0, z1 = RIM
    t = 0.0045  # thickness
    outline = [
        (0, 0.002),
        (0.048, 0.002),
        (0.050, 0),
        (0.066, 0),
        (0.070, 0.003),
        (0.078, z0 - 0.009),
        (r0 + 0.004, z0 - t),
        (r1 - 0.001, z1 - t),
        (r1 + 0.001, z1 - t / 2),
        (r1 - 0.001, z1),
        (r0 + 0.002, z0),
        (0.074, z0 - 0.004),
        (0.066, 0.009),
        (0.058, 0.006),
        (0, 0.006),
    ]
    maker.show(body, shapes.lathe(outline, 72), "glaze", "plate")
    painted_line = [(r1 - 0.003, z1 + 0.0004), (r1 - 0.008, z1 - 0.0003)]
    maker.show(body, shapes.lathe(painted_line, 72), "rim", "plate_line")

    slippery = dict(friction=[0.45, 0.005, 0.0001])
    body.add_geom(
        type=Geom.mjGEOM_CYLINDER,
        size=[0.068, 0.003, 0],
        pos=[0, 0, 0.003],
        mass=0.16,
        **(SOLID | slippery),
    )
    rim_inner, rim_outer = (r0, z0 - t / 2), (r1, z1 - t / 2)
    add_contact_ring(body, 14, (0.069, 0.005), rim_inner, t, mass=0.10, **slippery)
    add_contact_ring(body, 14, rim_inner, rim_outer, t, mass=0.16, **slippery)


def add_mug(maker, body):
    radius, height = 0.040, 0.095
    outline = [
        (0, 0.001),
        (radius - 0.004, 0),
        (radius, 0.006),
        (radius, height - 0.001),
        (radius - 0.002, height),
        (radius - 0.004, height - 0.001),
        (radius - 0.004, 0.012),
        (radius - 0.008, 0.006),
        (0, 0.006),
    ]
    maker.show(body, shapes.lathe(outline), "clay", "mug")
    handle = [
        (radius - 0.003, 0, height - 0.018),
        (radius + 0.028, 0, height - 0.020),
        (radius + 0.026, 0, 0.026),
        (radius - 0.003, 0, 0.020),
    ]
    handle_shape = shapes.sweep(shapes.round_corners(handle, 0.014), 0.006, 0.0035)
    maker.show(body, handle_shape, "clay", "mug_handle")

    contact = SOLID | dict(friction=[0.45, 0.01, 0.001], condim=4)
    body.add_geom(
        type=Geom.mjGEOM_CYLINDER,
        size=[radius, height / 2, 0],
        pos=[0, 0, height / 2],
        mass=0.28,
        **contact,
    )
    body.add_geom(
        type=Geom.mjGEOM_BOX,
        size=[0.014, 0.006, 0.032],
        pos=[radius + 0.014, 0, height / 2],
        mass=0.02,
        **contact,
    )


def add_cutlery(maker, body, fork):
    """Lies along x with the handle toward -x. Real spoons and forks touch the table at both ends and arch between them."""
    x = np.linspace(-0.095, 0.035, 24)
    height = 0.0035 + 0.006 * np.clip((x + 0.02) / 0.055, 0, 1) ** 2
    half_width = np.interp(
        x, [-0.095, -0.088, -0.05, 0.0, 0.035], [0.004, 0.0095, 0.008, 0.0035, 0.004]
    )
    half_thickness = np.interp(x, [-0.095, 0, 0.035], [0.0012, 0.0016, 0.0016])
    stem = shapes.sweep(np.stack([x, 0 * x, height], 1), half_width, half_thickness)
    maker.show(body, stem, "chrome", "cutlery_stem")
    if fork:
        _show_fork_head(maker, body)
    else:
        _show_spoon_bowl(maker, body)

    # So thin that with softer contacts they sink through a drawer floor.
    contact = SOLID | dict(friction=[0.4, 0.005, 0.0001], condim=4, solref=[0.004, 1], priority=1)
    body.add_geom(
        type=Geom.mjGEOM_BOX,
        size=[0.062, 0.007, 0.0018],
        pos=[-0.034, 0, 0.0035],
        mass=0.035,
        **contact,
    )
    body.add_geom(
        type=Geom.mjGEOM_BOX,
        size=[0.034, 0.012, 0.0025],
        pos=[0.064, 0, 0.0045],
        mass=0.020,
        **contact,
    )


def _show_fork_head(maker, body):
    x = np.linspace(0.03, 0.055, 9)
    height = 0.0085 - 40 * (x - 0.03) ** 2 * 0.1
    half_width = np.interp(x, [0.03, 0.042, 0.055], [0.004, 0.0115, 0.0125])
    neck = shapes.sweep(np.stack([x, 0 * x, height], 1), half_width, 0.0012)
    maker.show(body, neck, "chrome", "fork_neck")

    x = np.linspace(0.052, 0.098, 10)
    height = 0.0062 - 0.004 * np.sin((x - 0.052) / 0.046 * np.pi * 0.8)
    half_width = np.interp(x, [0.052, 0.09, 0.098], [0.0026, 0.0019, 0.0008])
    for i in range(4):
        y = 0 * x + 0.0072 * (i - 1.5)
        tine = shapes.sweep(np.stack([x, y, height], 1), half_width, 0.0011)
        maker.show(body, tine, "chrome", f"tine{i}")


def _show_spoon_bowl(maker, body):
    u = np.linspace(-0.999, 1, 21)  # from the back of the bowl to its tip
    roundness = 1 - u * u
    path = np.stack([0.066 + 0.033 * u, 0 * u, 0.0085 - 0.0065 * np.sqrt(roundness)], 1)
    bowl = shapes.sweep(
        path,
        half_width=0.0215 * np.sqrt(np.maximum(roundness, 0.004)),
        half_thickness=0.0011,
        dish=0.0058 * np.sqrt(np.maximum(roundness, 0)),
    )
    maker.show(body, bowl, "chrome", "spoon_bowl")


def add_paper(maker, body):
    """A crumpled ball: points spread evenly over a sphere, creased by random ridges."""
    from scipy.spatial import ConvexHull

    rng = np.random.default_rng(5)
    count = 85
    i = np.arange(count) + 0.5
    polar, around = np.arccos(1 - 2 * i / count), np.pi * (1 + 5**0.5) * i
    directions = np.stack(
        [np.cos(around) * np.sin(polar), np.sin(around) * np.sin(polar), np.cos(polar)], 1
    )
    ridges = rng.normal(size=(9, 3))
    creases = np.abs(np.sin(directions @ ridges.T * 2.2 + rng.uniform(0, 6, 9))).mean(1)
    radius = 0.035 * (1 - 0.25 * creases + rng.normal(0, 0.085, count))
    vertices = directions * radius[:, None]

    # Flat facets: every triangle gets its own three corners and one outward normal.
    corners = vertices[ConvexHull(directions).simplices]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals *= np.sign(np.einsum("ij,ij->i", normals, corners.mean(1)))[:, None]
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    corner_count = len(corners) * 3
    shapes.add_to_spec(
        maker.spec,
        "paper_ball",
        corners.reshape(-1, 3),
        np.repeat(normals, 3, 0),
        np.zeros((corner_count, 2)),
        np.arange(corner_count).reshape(-1, 3),
    )
    body.add_geom(
        type=Geom.mjGEOM_MESH,
        meshname="paper_ball",
        mass=0.03,
        pos=[0, 0, 0.034],
        **(SOLID | dict(friction=[0.7, 0.01, 0.002], condim=6)),
    )
    already_made = ([], [], [], [])  # the mesh above is shown too
    maker.show(body, already_made, "paper", "paper_ball", pos=(0, 0, 0.034))


def add_sponge(maker, body):
    x, y = 0.047, 0.031
    foam = shapes.block((-x, -y, 0.010), (x, y, 0.045), edge=0.004)
    scourer = shapes.block((-x, -y, 0), (x, y, 0.010), edge=0.002)
    maker.show(body, foam, "foam", "sponge")
    maker.show(body, scourer, "scourer", "scourer")
    body.add_geom(
        name="sponge",
        type=Geom.mjGEOM_BOX,
        size=[x, y, 0.0225],
        pos=[0, 0, 0.0225],
        mass=0.04,
        solref=[0.03, 1],
        **(SOLID | dict(friction=[0.7, 0.01, 0.001], condim=4)),
    )


# Loose things made here, and how to make each one.
THINGS = {
    "plate_1": add_plate,
    "plate_2": add_plate,
    "mug": add_mug,
    "fork": functools.partial(add_cutlery, fork=True),
    "spoon": functools.partial(add_cutlery, fork=False),
    "paper": add_paper,
    "sponge": add_sponge,
}


def add_smears(maker, world, plate):
    """Smears that ride on a plate until they are rubbed off. They are only seen, never touched."""
    rng = np.random.default_rng(len(plate) + ord(plate[-1]))
    for i in range(len(SMEAR_SPOTS)):
        smear = world.add_body(name=f"dirt_{plate}_{i}", mocap=True, pos=[0, 0, -1])
        if not maker.looks:
            continue
        for _ in range(7):
            x, y = rng.uniform(-0.010, 0.010, 2)
            smear.add_geom(
                type=Geom.mjGEOM_ELLIPSOID,
                size=[
                    rng.uniform(0.004, 0.015),
                    rng.uniform(0.002, 0.008),
                    rng.uniform(0.0003, 0.0009),
                ],
                pos=[x, y, 0],
                quat=yaw(rng.uniform(0, 180)),
                material=maker.paint("sauce" if i % 2 else "gravy"),
                **VISUAL,
            )


def build(objects, looks=True):
    """Dining room and kitchen, with these loose objects."""
    spec = scene.empty_rooms(looks)
    world = spec.worldbody
    maker = Maker(spec, looks)
    if looks:
        for name in TILE:
            scene.add_material(spec, name, scene.index()["surfaces"][name])
    scene.add_table(spec, "dining table", looks)
    scene.add_scenery(spec, SCENERY, (), looks)
    for add_part in (
        add_units,
        add_sink,
        add_rack,
        add_larder,
        add_drawer,
        add_bin,
        add_vacuum,
    ):
        add_part(maker, world)

    for name in objects:
        if name in SCANNED:
            scene.add_object(spec, name, looks, *SCANNED[name])
            continue
        body = world.add_body(name=name)
        body.add_freejoint(name=name)
        THINGS[name](maker, body)
        if name.startswith("plate"):
            add_smears(maker, world, name)

    # Doors and drawers get a group of their own: finding the robot's place has to see past them.
    for name in ("cupboard_left", "cupboard_right", "drawer"):
        for geom in spec.body(name).geoms:
            if geom.group == 2:
                geom.group = 1

    eye = (-2.30, 1.98, 2.05)
    world.add_camera(
        name="kitchen", pos=[*eye], xyaxes=scene.aim(eye, (-4.45, -1.50, 0.75)), fovy=54
    )
    return spec
