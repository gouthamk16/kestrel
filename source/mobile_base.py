"""The base: an open frame on four powered casters. Base frame origin is on the floor under the waist; x is forward.

Every motor, connector and fastener can be reached without taking a cover off. Each wheel module is one corner:

    steer motor (RS02) stands on the deck, output up, beside the steer axis
      -> 40T:40T belt -> hollow stem, which leaves the steer axis free for a stock 22 mm slip ring
      -> bolted fork -> drive motor (RS06) inside the wheel, with a second bearing outboard of the tyre
"""

import math

from components import MOTORS, bearing, belt, buy, holes, motor, mount, output, part, pulley
from dsl import box, cut, cyl, plate

# ───────────────────────── DIMENSIONS ─────────────────────────
CASTER = 205  # steer axes at (+-205, +-205)
TRAIL = 30  # wheel behind its steer axis
WHEEL_R = 75
QUADRANTS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]  # signs of x and y
STEER_AXES = [(sx * CASTER, sy * CASTER) for sx, sy in QUADRANTS]

DECK_TOP = 208  # of the chassis plate
DECK_UNDERSIDE = DECK_TOP - 12  # 12 mm thick keeps rocking stiff, see plate_check.py
SHELF_TOP = DECK_TOP + 4  # of the electronics shelves

# The modules are drawn for the front left corner and turned about z for the others, in the order of STEER_AXES.
CORNER_TURNS = (0, -90, 90, 180)  # deg
FIXED_LINKS = [
    f"mount{i}" for i in range(4)
]  # bolted to the deck; origin on the floor, on the steer axis
STEER_LINKS = [f"steer{i}" for i in range(4)]  # same origin; the wheel trails towards -x
WHEEL_LINKS = [f"wheel{i}" for i in range(4)]

BELT_CENTRES = 100  # steer motor to steer axis: 5MGT-400 belt on two 40T pulleys
MOTOR_OFFSET = BELT_CENTRES / math.sqrt(2)  # the steer motor stands at (-offset, -offset)
STEER_OUTPUT = 254  # height of the steer motor's output face
POST_CIRCLE, POST_ANGLES = 57, (45, 165, 285)  # guard posts round the steer axis
BOLT_ANGLES = tuple(angle for angle in range(5, 360, 40) if angle not in POST_ANGLES)
FORK_BOLTS = (-10, -30, -50)  # x


def turned(x, y, degrees):
    """The point (x, y) turned about z."""
    cos, sin = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return round(cos * x - sin * y, 3), round(sin * x + cos * y, 3)


def on_circle(radius, degrees):
    return radius * math.cos(math.radians(degrees)), radius * math.sin(math.radians(degrees))


def both_sides(side, near, far):
    """The range from near to far on one side of the middle: side is 1 or -1."""
    return sorted((side * near, side * far))


# Where the steer motors stand, in the base frame.
STEER_MOTORS = [
    (x + dx, y + dy)
    for (x, y), turn in zip(STEER_AXES, CORNER_TURNS)
    for dx, dy in [turned(-MOTOR_OFFSET, -MOTOR_OFFSET, turn)]
]


# ───────────────────────── PLACING PARTS ─────────────────────────
def at_every_corner(links, turns=(0, 0, 0, 0)):
    """Options for part() that place it on one link of each corner."""
    first, *others = [(link, (0, 0, 0), (0, 0, turn)) for link, turn in zip(links, turns)]
    return dict(loc=first[1], rot=first[2], more=others)


def fixed_part(id, name, mat, ops, **options):
    """Add a part that is bolted to the deck, at all four corners."""
    places = at_every_corner(FIXED_LINKS, CORNER_TURNS)
    part(id, name, mat, FIXED_LINKS[0], ops, **places, **options)


def steering_part(id, name, mat, ops, **options):
    """Add a part that turns with the steer axis, at all four corners."""
    part(id, name, mat, STEER_LINKS[0], ops, **at_every_corner(STEER_LINKS), **options)


def wheel_part(id, name, mat, ops, **options):
    """Add a part that rolls with the wheel, at all four corners."""
    part(id, name, mat, WHEEL_LINKS[0], ops, **at_every_corner(WHEEL_LINKS), **options)


def bought_for_corners(id, name, ops, mass, color, **options):
    """Add a bought-in part that is fixed to the deck, at all four corners."""
    places = at_every_corner(FIXED_LINKS, CORNER_TURNS)
    buy(id, name, FIXED_LINKS[0], ops, mass, color, **places, **options)


# The side panels under the side shelves, for the left one.
PANEL_BACK, PANEL_FACE = 182, 185  # y
RAIL_FRONT = PANEL_FACE + 7.5  # y of the DIN rail's outer face
RAIL_Z = 131  # height of the DIN rails' middle
SWITCH_Y, SWITCH_Z = -91, 242  # main switch at the rear
CHARGE_Z = 284  # height of the charge socket

TURNED_COPY = ("base", (0, 0, 0), (0, 0, 180))  # a second one on the opposite side


def add_parts():
    """Add the whole base to the robot."""
    add_frame()
    add_fork_and_stem()
    add_wheel()
    add_steer_drive()
    add_corner_components()
    add_electronics()


# ───────────────────────── FRAME ─────────────────────────
SIDE_SHELF_SCREWS = [(sx * x, sy * y) for x, y in ((120, 188), (22, 152)) for sx, sy in QUADRANTS]
END_SHELF_SCREWS = [(sx * x, sy * y) for x, y in ((194, 108), (196, 25)) for sx, sy in QUADRANTS]
STRAPS = (-170, 10)  # x of the battery cradle's straps
STRAP_BOLTS = [(x + dx, side * 101) for x in STRAPS for dx in (-12, 12) for side in (1, -1)]


def steer_motor_slots():
    """Slots in the deck for the screws under each steer motor, along the belt."""
    circle = MOTORS["RS02"].rear.circle
    angles = holes("RS02", "steer", "rear", 0, 0, 1, 0, 1, "").at
    label = "steer motor, M3 clear, slot for 3 mm of belt tension"
    slots = []
    for (axis_x, axis_y), turn in zip(STEER_AXES, CORNER_TURNS):
        motor_x, motor_y = turned(-MOTOR_OFFSET, -MOTOR_OFFSET, turn)
        along_x, along_y = turned(math.sqrt(0.5), math.sqrt(0.5), turn)
        for angle in angles:
            screw_x, screw_y = turned(*on_circle(circle, angle), turn)
            ends = [
                (
                    axis_x + motor_x + screw_x + end * 1.5 * along_x,
                    axis_y + motor_y + screw_y + end * 1.5 * along_y,
                    1.75,
                )
                for end in (-1, 1)
            ]
            slots.append(cut(plate("z", ends, 180, 220, label)))
    return slots


def add_frame():
    add_chassis_plate()
    add_battery_cradle()
    add_shelves()
    add_sensor_stand()
    add_side_panel()
    add_brackets()
    add_bumper()


def add_chassis_plate():
    def slab(circles, label):
        return plate("z", circles, DECK_UNDERSIDE, DECK_TOP, label)

    def drilled(x, y, r, label, **options):
        return cut(cyl("z", x, y, r, 180, 220, label, **options))

    part(
        "BS-01",
        "Chassis plate",
        "AL6061",
        "base",
        [
            slab([(x, y, 12) for x in (-205, 60) for y in (100, -100)], "spine over the battery"),
            slab([(x, y, 12) for x in (40, 200) for y in (40, -40)], "front tongue"),
            *[
                slab([(sx * 50, sy * 50, 50), (sx * CASTER, sy * CASTER, 66)], "corner arm")
                for sx, sy in QUADRANTS
            ],
            *[
                slab([(sx * 134, sy * 134, 50), (sx * 194, sy * 108, 14)], "end shelf pad")
                for sx, sy in QUADRANTS
            ],
            *[
                slab([(sx * 134, sy * 134, 50), (sx * 120, sy * 188, 14)], "side shelf pad")
                for sx, sy in QUADRANTS
            ],
            *[
                slab([(-22, side * 152, 14), (22, side * 152, 14), (0, 0, 60)], "side tab")
                for side in (1, -1)
            ],
            *[drilled(x, y, 29, "steer stem clearance") for x, y in STEER_AXES],
            *[
                drilled(x, y, 2.1, "steer housing, M5 tapped", n=9, bc=57, a0=5 + turn)
                for (x, y), turn in zip(STEER_AXES, CORNER_TURNS)
            ],
            *steer_motor_slots(),
            *[drilled(x, y, 24, "steer motor cooling") for x, y in STEER_MOTORS],
            drilled(0, 0, 59, "waist motor access and wiring port"),
            drilled(0, 0, 2.55, "waist housing, M6 tapped", n=8, bc=90),
            *[
                drilled(x, y, 2.1, "shelf, M5 tapped")
                for x, y in SIDE_SHELF_SCREWS + END_SHELF_SCREWS
            ],
            *[drilled(x, y, 2.1, "battery cradle, M5 tapped") for x, y in STRAP_BOLTS],
            *[
                cut(
                    plate(
                        "z",
                        [
                            (-150, side * 20, 8),
                            (-150, side * 70, 8),
                            (-125, side * 20, 8),
                            (-125, side * 60, 8),
                        ],
                        180,
                        220,
                        "cable window over the battery",
                    )
                )
                for side in (1, -1)
            ],
            cut(plate("z", [(130, 0, 15), (165, 0, 15)], 180, 220, "front cable window")),
        ],
        color="alu",
        make="waterjet + drill",
        sec="y",
        note="One flat plate. The corner arms carry the wheels; everything else hangs from or stands on it.",
    )


def add_battery_cradle():
    windows = [
        cut(box((x, x + 75), both_sides(side, 12, 76), (60, 70), "window"))
        for x in (-135, -50, 35)
        for side in (1, -1)
    ]
    straps = [
        box((x - 20, x + 20), both_sides(side, 89, 92), (62, DECK_UNDERSIDE), "side strap")
        for x in STRAPS
        for side in (1, -1)
    ]
    feet = [
        box(
            (x - 20, x + 20),
            both_sides(side, 89, 112),
            (DECK_UNDERSIDE - 3, DECK_UNDERSIDE),
            "strap foot",
        )
        for x in STRAPS
        for side in (1, -1)
    ]
    part(
        "BS-02",
        "Battery cradle",
        "AL6061",
        "base",
        [
            box((-249, 125), (-92, 92), (62, 65), "floor"),
            *windows,
            box((-249, -246), (-92, 92), (62, 100), "rear lip"),
            box((122, 125), (-92, 92), (62, 100), "front lip"),
            *straps,
            *feet,
            *[
                cut(cyl("z", x, y, 2.75, 188, 200, "chassis bolt, M5 clear"))
                for x, y in STRAP_BOLTS
            ],
        ],
        color="dark",
        make="sheet, bent + welded",
        sec="y",
        note="Open on all sides, so both packs, their labels and their leads stay in view. "
        "Undo eight bolts and the packs drop out.",
    )


def shelf_screws(positions):
    """Countersunk holes for the screws that hold a shelf down."""
    return [
        *[cut(cyl("z", x, y, 2.75, 200, 220, "M5 clear, countersunk")) for x, y in positions],
        *[cut(cyl("z", x, y, 5, 209.4, 220, "M5 countersink D10")) for x, y in positions],
    ]


def device_grid(xs, ys):
    label = "device grid, M4 tapped, 28 pitch"
    return [cut(cyl("z", x, y, 1.65, 200, 220, label)) for x in xs for y in ys]


def add_shelves():
    part(
        "BS-03",
        "Side shelf",
        "AL6061",
        "base",
        [
            plate("z", [(x, y, 12) for x in (127, -127) for y in (190, 288)], 208, 212, "shelf"),
            plate(
                "z",
                [(24, 150, 12), (-24, 150, 12), (70, 190, 12), (-70, 190, 12)],
                208,
                212,
                "inner tab",
            ),
            *shelf_screws([(x, y) for x, y in SIDE_SHELF_SCREWS if y > 0]),
            *device_grid(range(-112, 113, 28), (200, 228, 256, 284)),
            *[
                cut(cyl("z", x, 291, 2.1, 200, 220, "bumper bracket, M5 tapped"))
                for x in (52, 68, -52, -68)
            ],
        ],
        more=[TURNED_COPY],
        color="dark",
        make="laser cut",
        sec="x",
        note="Left: computer. Right: CAN adapter. A side panel hangs under each. Same part both sides.",
    )
    part(
        "BS-04",
        "End shelf",
        "AL6061",
        "base",
        [
            plate("z", [(x, y, 12) for x in (192, 288) for y in (118, -118)], 208, 212, "shelf"),
            *shelf_screws([(x, y) for x, y in END_SHELF_SCREWS if x > 0]),
            *device_grid((206, 234, 262), (70, 98, -70, -98)),
            *[
                cut(
                    plate("z", [(224, side * 42, 7), (224, side * 54, 7)], 200, 220, "cable window")
                )
                for side in (1, -1)
            ],
            *[
                cut(cyl("z", x, side * 46, 2.1, 200, 220, "stand, M5 tapped"))
                for x in (250, 288)
                for side in (1, -1)
            ],
            *[
                cut(cyl("z", 291, y, 2.1, 200, 220, "bumper bracket, M5 tapped"))
                for y in (72, 88, -72, -88)
            ],
        ],
        more=[TURNED_COPY],
        color="dark",
        make="laser cut",
        sec="y",
        note="Front: lidar, brake resistor and IMU. Rear: main switch, contactor and stop receiver. Same part both ends.",
    )


def add_sensor_stand():
    part(
        "BS-05",
        "Sensor stand",
        "AL6061",
        "base",
        [
            box((236, 304), (-38, 38), (292, 296), "top"),
            *[box((240, 298), both_sides(side, 34, 38), (212, 296), "leg") for side in (1, -1)],
            *[box((240, 298), both_sides(side, 34, 54), (212, 216), "foot") for side in (1, -1)],
            *[
                cut(cyl("z", x, side * 46, 2.75, 205, 220, "shelf bolt, M5 clear"))
                for x in (250, 288)
                for side in (1, -1)
            ],
            *[
                cut(box((254, 284), both_sides(side, 30, 42), (228, 286), "cable window"))
                for side in (1, -1)
            ],
            cut(cyl("z", 270, 0, 12, 285, 300, "cable hole")),
        ],
        more=[TURNED_COPY],
        color="alu",
        make="bent sheet",
        sec="y",
        note="Front one carries the lidar, rear one the emergency stop. "
        "Drill the top to the device's own hole pattern.",
    )


def add_side_panel():
    """The plate under each side shelf that carries what hangs between the wheels."""
    part(
        "BS-09",
        "Side panel",
        "AL6061",
        "base",
        [
            box((-94, 94), (PANEL_BACK, PANEL_FACE), (66, 208), "panel"),
            box((-94, 94), (PANEL_BACK, 212), (205, 208), "top flange"),
            *[
                box(both_sides(side, 91, 94), (160, PANEL_BACK), (66, 192), "stiffening return")
                for side in (1, -1)
            ],
            *[
                cut(cyl("z", x, 200, 2.25, 203, 212, "device grid from below, M4 clear"))
                for x in (-84, -28, 28, 84)
            ],
            *[
                cut(cyl("y", x, RAIL_Z, 1.65, 175, 190, "DIN rail, M4 tapped through"))
                for x in (-75, 75)
            ],
            *[
                cut(
                    plate("y", [(side * 48, 193, 7), (side * 66, 193, 7)], 175, 190, "cable window")
                )
                for side in (1, -1)
            ],
        ],
        more=[TURNED_COPY],
        color="dark",
        make="bent sheet",
        sec="x",
        note="Left: stop relay, precharge and 24 V terminals outside, brake chopper inside. "
        "Right: DC-DC converter and fuses. Undo four screws from below to take a panel off. "
        "Same part both sides.",
    )


def add_brackets():
    """The two brackets at the rear, for the main switch and for the wireless stop receiver."""
    part(
        "BS-10",
        "Main switch bracket",
        "AL6061",
        "base",
        [
            box((-291, -288), (-122, -60), (212, 304), "panel"),
            box((-291, -225), (-122, -60), (212, 215), "foot"),
            cut(cyl("x", SWITCH_Y, SWITCH_Z, 12.5, -295, -280, "main switch D25")),
            *[
                cut(cyl("x", SWITCH_Y + dy, SWITCH_Z, 2.75, -295, -280, "main switch, M5 clear"))
                for dy in (-24, 24)
            ],
            cut(
                box(
                    (-295, -280),
                    (SWITCH_Y - 8, SWITCH_Y + 8),
                    (CHARGE_Z - 4.2, CHARGE_Z + 4.2),
                    "charge socket XT60E",
                )
            ),
            *[
                cut(cyl("x", SWITCH_Y + dy, CHARGE_Z, 1.25, -295, -280, "charge socket, M3 tapped"))
                for dy in (-12.5, 12.5)
            ],
            *[
                cut(cyl("z", -234, y, 2.25, 205, 220, "device grid, M4 clear, low head"))
                for y in (-70, -98)
            ],
        ],
        color="dark",
        make="bent sheet",
        sec="y",
        sec_at=SWITCH_Y,
        note="The switch key and the charge socket face the rear.",
    )
    part(
        "BS-11",
        "Stop receiver bracket",
        "AL6061",
        "base",
        [
            box((-203, -200), (56, 121), (212, 340), "back"),
            box((-291, -200), (56, 121), (212, 215), "foot"),
            *[
                cut(cyl("z", x, y, 2.25, 205, 220, "device grid, M4 clear, low head"))
                for x in (-206 - 28, -206 - 56)
                for y in (70, 98)
            ],
            *[
                cut(box((-210, -190), (y, y + 4), (z, z + 22), "strap slot"))
                for y in (59, 114)
                for z in (238, 298)
            ],
        ],
        color="dark",
        make="bent sheet",
        sec="y",
        sec_at=88,
        note="Two straps hold the receiver upright, so that its antenna is clear of the metal.",
    )


def add_bumper():
    def outline(corner_radius):
        return [(sx * 270, sy * 270, corner_radius) for sx, sy in QUADRANTS]

    part(
        "BS-06",
        "Bumper rail",
        "AL6061",
        "base",
        [
            plate("z", outline(60), 40, 60, "outer line, 660 square, R60"),
            cut(plate("z", outline(50), 30, 70, "inner line, 10 wall")),
            *[
                cut(cyl(axis, side * across, 50, 2.75, *ends, "bracket bolt, M5 clear"))
                for axis, across in (("x", 80), ("y", 60))
                for side in (1, -1)
                for ends in ((315, 335), (-335, -315))
            ],
        ],
        color="accent",
        make="20 x 10 flat bar, two halves, joined behind the brackets",
        sec="y",
        note="40 mm above the floor, so a shoe meets the rail before it can reach a wheel.",
    )

    front_and_rear = [((0, side * 80, 0), (0, 0, turn)) for turn in (0, 180) for side in (1, -1)]
    left_and_right = [((side * 60, 0, 0), (0, 0, turn)) for turn in (90, 270) for side in (1, -1)]
    first, *others = front_and_rear + left_and_right
    part(
        "BS-07",
        "Bumper bracket",
        "AL6061",
        "base",
        [
            box((312, 320), (-15, 15), (40, 208), "drop leg"),
            box((276, 320), (-15, 15), (200, 208), "top flange"),
            *[
                cut(cyl("z", 291, y, 2.75, 195, 212, "shelf bolt from below, M5 clear"))
                for y in (8, -8)
            ],
            cut(cyl("x", 0, 50, 2.1, 305, 325, "bumper rail, M5 tapped")),
        ],
        loc=first[0],
        rot=first[1],
        more=[("base", loc, rot) for loc, rot in others],
        color="dark",
        make="bent sheet",
        sec="y",
    )


# ───────────────────────── WHEEL MODULES: TURNING PARTS ─────────────────────────
def fork_cheek(wheel_circle, lo, hi):
    """A plate from the wheel's axle up to the crown."""
    axle = (-TRAIL, WHEEL_R, wheel_circle)
    return plate("y", [axle, (-8, 150, 8), (-52, 150, 8)], lo, hi, "cheek")


def crown_bolts(y):
    label = "crown bolt, M5 tapped 15 deep"
    return [cut(cyl("z", x, y, 2.1, 143, 160, label)) for x in FORK_BOLTS]


def add_fork_and_stem():
    steering_part(
        "CM-01",
        "Fork crown",
        "AL7075",
        [
            plate(
                "z",
                [(0, 0, 30), (-8, -47, 10), (-8, 23, 10), (-52, -47, 10), (-52, 23, 10)],
                158,
                168,
                "crown",
            ),
            *[
                cut(cyl("z", x, y, 2.75, 150, 175, "cheek bolt, M5 clear"))
                for x in FORK_BOLTS
                for y in (-52, 28)
            ],
            cut(
                cyl(
                    "z",
                    0,
                    0,
                    2.75,
                    150,
                    170,
                    "stem bolt from below, M5 clear, low head",
                    n=6,
                    bc=16,
                    a0=30,
                )
            ),
            cut(
                cyl("z", 0, 0, 4.7, 150, 162, "M5 low-head counterbore, 4 deep", n=6, bc=16, a0=30)
            ),
            cut(plate("z", [(-22, -39, 4), (-38, -39, 4)], 150, 175, "motor lead slot")),
        ],
        color="dark",
        sec="x",
        note="The crown and two cheeks are flat plates bolted together, in place of one deep-milled fork.",
    )
    steering_part(
        "CM-10",
        "Fork cheek, motor side",
        "AL7075",
        [
            fork_cheek(46, -57, -47),
            *mount("RS06", "drive", -TRAIL, WHEEL_R, 2, 10),
            cut(cyl("y", -TRAIL, WHEEL_R, 28, -60, -45, "cooling bore")),
            *crown_bolts(-52),
        ],
        color="dark",
        sec="x",
        sec_at=-TRAIL,
        note="30 mm trail makes the base truly holonomic.",
    )
    steering_part(
        "CM-11",
        "Fork cheek, outer",
        "AL7075",
        [
            fork_cheek(22, 23, 33),
            cut(cyl("y", -TRAIL, WHEEL_R, 14, 24.5, 40, "6902 bearing bore, D28 H7")),
            cut(cyl("y", -TRAIL, WHEEL_R, 12, 20, 40, "lip bore, 1.5 mm lip")),
            *crown_bolts(28),
        ],
        color="dark",
        sec="x",
        sec_at=-TRAIL,
        note="The wheel now runs between two bearings. "
        "Before, the motor's own output bearing carried the wheel alone.",
    )
    steering_part(
        "CM-02",
        "Steer stem",
        "STEEL",
        [
            cyl("z", 0, 0, 20, 168, 250, "tube D40"),
            cyl("z", 0, 0, 25, 202, 224, "bearing journal D50 h6"),
            cyl("z", 0, 0, 27.5, 204, 211, "thrust shoulder, carries the wheel load"),
            cut(cyl("z", 0, 0, 12, 214, 255, "slip ring bore D24")),
            cut(cyl("z", 0, 0, 6.5, 172, 220, "lead bore")),
            cut(cyl("z", 0, 0, 2.1, 160, 182, "fork bolt, M5 tapped", n=6, bc=16, a0=30)),
            cut(cyl("z", 0, 0, 1.65, 238, 255, "pulley bolt, M4 tapped 12 deep", n=6, bc=16)),
            cut(cyl("y", 0, 190, 6, -30, 0, "lead exit")),
        ],
        color="steel",
        make="turned",
        sec="y",
        note="Goes in from below. The pulley hub clamps the bearing's inner ring against the shoulder.",
    )
    steering_part(
        "CM-08",
        "Stem pulley 40T",
        "AL7075",
        [
            cyl("z", 0, 0, 27.5, 224, 256, "hub, clamps the bearing"),
            pulley("z", 0, 0, 40, 256, 272, "40T 5MGT teeth, PD 63.66"),
            cut(cyl("z", 0, 0, 20, 220, 250, "stem bore D40 H7")),
            cut(cyl("z", 0, 0, 12, 245, 275, "slip ring bore")),
            cut(cyl("z", 0, 0, 2.25, 245, 275, "stem bolt, M4 clear", n=6, bc=16)),
            cut(cyl("z", 0, 0, 3.7, 256, 275, "bolt-head counterbore", n=6, bc=16)),
        ],
        color="steel",
        make="turned + hobbed",
        sec="y",
    )


def add_wheel():
    wheel_part(
        "CM-05",
        "Wheel rim",
        "AL6061",
        [
            cyl("y", 0, 0, 61, -20, 20, "rim"),
            cut(cyl("y", 0, 0, 55, -25, 2, "motor side bore")),
            cut(cyl("y", 0, 0, 55, 10, 25, "outer bore")),
            *output("RS06", "drive", 0, 0, 2, 8, relief=50),
            cut(cyl("y", 0, 0, 10, 0, 12, "lightening holes", n=6, bc=36)),
        ],
        color="alu",
        make="turned",
        sec="x",
    )
    wheel_part(
        "CM-12",
        "Stub axle",
        "STEEL",
        [
            cyl("y", 0, 0, 18, 10, 14, "flange, bolted through the rim"),
            cyl("y", 0, 0, 10, 14, 24.5, "bearing shoulder"),
            cyl("y", 0, 0, 7.5, 14, 33, "journal D15 h6"),
            cut(holes("RS06", "drive", "out", 0, 0, 2.25, 5, 15, "rim and motor bolt, M4 clear")),
            cut(holes("RS06", "drive", "out", 0, 0, 3.7, 14, 26, "driver clearance")),
        ],
        color="steel",
        make="turned",
        sec="x",
        note="Six M4 x 16 screws go through this flange and the rim into the drive motor.",
    )
    wheel_part(
        "CM-06",
        "Tyre",
        "PU",
        [
            cyl("y", 0, 0, 75, -20, 20, "tread D150"),
            cut(cyl("y", 0, 0, 61, -25, 25, "rim bore")),
        ],
        color="rubber",
        make="cast PU 90A",
        sec="x",
    )


# ───────────────────────── WHEEL MODULES: PARTS FIXED TO THE DECK ─────────────────────────
def add_steer_drive():
    motor_x = motor_y = -MOTOR_OFFSET
    fixed_part(
        "CM-03",
        "Steer housing",
        "AL6061",
        [
            cyl("z", 0, 0, 62, 208, 214, "deck flange"),
            cyl("z", 0, 0, 48, 208, 230, "barrel"),
            cut(cyl("z", 0, 0, 40, 200, 224, "RB5013 seat D80 H7, open below")),
            cut(cyl("z", 0, 0, 35, 222, 232, "lip bore")),
            cut(cyl("z", 0, 0, 2.75, 200, 220, "deck bolt, M5 clear", n=6, bc=57, at=BOLT_ANGLES)),
            cut(cyl("z", 0, 0, 2.75, 200, 220, "guard post stud D5.5", n=3, bc=57, at=POST_ANGLES)),
            cut(cyl("z", motor_x, motor_y, 43, 200, 216, "room for the steer motor foot to slide")),
        ],
        color="dark",
        make="turned",
        sec="y",
        note="Bearing goes in from below, up to the 6 mm lip. The deck and CM-07 trap it.",
    )
    fixed_part(
        "CM-07",
        "Bearing spacer ring",
        "AL6061",
        [
            cyl("z", 0, 0, 39.9, 208, 211, "ring"),
            cut(cyl("z", 0, 0, 33, 200, 215, "bore D66")),
        ],
        color="alu",
        make="turned",
        sec="y",
    )
    fixed_part(
        "CM-04",
        "Steer motor foot",
        "AL6061",
        [
            cyl("z", motor_x, motor_y, 41, 208, 222, "ring"),
            cut(cyl("z", motor_x, motor_y, 33, 200, 230, "end cover clearance")),
            cut(
                box(
                    (motor_x - 60, motor_x + 60),
                    (motor_y - 9, motor_y + 9),
                    (211.5, 230),
                    "connector slot",
                    turn=("z", 45, (motor_x, motor_y, 0)),
                )
            ),
            cut(
                holes(
                    "RS02",
                    "steer",
                    "rear",
                    motor_x,
                    motor_y,
                    1.75,
                    200,
                    230,
                    "RS02 body mount, M3 clear",
                )
            ),
        ],
        color="alu",
        sec="x",
        sec_at=motor_x,
        note="Six M3 x 35 screws go up through the deck slots and this ring into the motor. "
        "Slide the motor to tension the belt, then tighten.",
    )
    add_belt_guard()
    fixed_part(
        "CM-09",
        "Steer motor pulley 40T",
        "AL7075",
        [
            cyl("z", motor_x, motor_y, 33.5, 254, 256, "belt flange"),
            pulley("z", motor_x, motor_y, 40, 256, 272, "40T 5MGT teeth, PD 63.66"),
            *output("RS02", "steer", motor_x, motor_y, STEER_OUTPUT, 18, relief=False),
            cut(
                holes(
                    "RS02",
                    "steer",
                    "out",
                    motor_x,
                    motor_y,
                    3.7,
                    260,
                    275,
                    "bolt-head counterbore",
                )
            ),
            cut(cyl("z", motor_x, motor_y, 6, 250, 275, "lightening bore")),
        ],
        color="steel",
        make="turned + hobbed",
        sec="x",
        sec_at=motor_x,
        note="Turns with the steer motor; drawn on the fixed module because it turns in place.",
    )


def add_belt_guard():
    fixed_part(
        "CM-13",
        "Belt guard",
        "PC",
        [
            plate("z", [(0, 0, 36), (-MOTOR_OFFSET, -MOTOR_OFFSET, 37)], 279, 283, "guard"),
            plate(
                "z",
                [(*on_circle(POST_CIRCLE, angle), 8) for angle in POST_ANGLES],
                279,
                283,
                "post lugs",
            ),
            cut(cyl("z", 0, 0, 11.3, 270, 290, "slip ring body")),
            cut(
                cyl("z", 0, 0, 1.25, 270, 290, "slip ring flange, M3 tapped", n=3, bc=17.7, a0=105)
            ),
            *[
                cut(cyl("z", *on_circle(POST_CIRCLE, angle), 2.75, 270, 290, "post bolt, M5 clear"))
                for angle in POST_ANGLES
            ],
        ],
        color="clear",
        make="laser cut",
        sec="x",
        note="Clear polycarbonate: the belt and pulleys stay in view, fingers stay out. "
        "Also holds the slip ring's fixed half.",
    )

    posts = [turned(POST_CIRCLE, 0, angle) for angle in POST_ANGLES]
    first, *others = [
        (link, (*turned(x, y, turn), 0), (0, 0, 0))
        for link, turn in zip(FIXED_LINKS, CORNER_TURNS)
        for x, y in posts
    ]
    part(
        "CM-14",
        "Guard post",
        "AL6061",
        first[0],
        [
            cyl("z", 0, 0, 5, 214, 279, "post D10"),
            cyl("z", 0, 0, 2.05, 202, 214, "stud, M5 male thread, drawn at root size"),
            cut(cyl("z", 0, 0, 2.1, 266, 285, "M5 tapped")),
        ],
        loc=first[1],
        more=others,
        make="turned",
        sec="y",
        note="Screws in place of three of the nine housing bolts.",
    )


# ───────────────────────── BOUGHT-IN PARTS ─────────────────────────
def add_corner_components():
    """Motors, bearings, belt and slip ring of the wheel modules."""
    for link in STEER_LINKS:
        motor("RS06", link, (-TRAIL, 2, WHEEL_R), "drive")
    for link, turn in zip(FIXED_LINKS, CORNER_TURNS):
        x, y = turned(-MOTOR_OFFSET, -MOTOR_OFFSET, turn)
        motor("RS02", link, (x, y, STEER_OUTPUT), "steer", turn)

    first, *others = [(link, (0, 0, 211), (0, 0, 0)) for link in FIXED_LINKS]
    bearing("BR-RB5013", "Crossed roller RB5013", 25, 40, 13, 0.27, *first, others)
    first, *others = [(link, (-TRAIL, 24.5, WHEEL_R), (-90, 0, 0)) for link in STEER_LINKS]
    bearing("BR-6902", "Bearing 6902-2RS 15x28x7", 7.5, 14, 7, 0.016, *first, others)

    steer_pulley, motor_pulley = (0, 0, 40), (-MOTOR_OFFSET, -MOTOR_OFFSET, 40)
    bought_for_corners(
        "BL-STEER",
        "Belt 5MGT-400-15, steer",
        belt("z", steer_pulley, motor_pulley, 256.5, 271.5, "belt outside line"),
        0.020,
        "rubber",
        sec="x",
    )
    bought_for_corners(
        "EL-SLIP",
        "Capsule slip ring D22",
        [
            cyl("z", 0, 0, 11, 240, 283, "body D22"),
            cyl("z", 0, 0, 22, 283, 285.5, "flange D44"),
            cyl("z", 0, 0, 4, 236, 240, "lead gland"),
            cut(cyl("z", 0, 0, 1.75, 280, 290, "flange screw, M3 clear", n=3, bc=17.7, a0=105)),
        ],
        0.06,
        "accent",
        note="Stock 22 mm capsule type: 2 x 10 A for the drive motor, 2 to 4 signal rings for CAN. "
        "Rated 250 to 300 rpm, so software caps steering at 25 rad/s.",
    )


def add_electronics():
    add_batteries()
    add_computer()
    add_right_panel_devices()
    add_left_panel_devices()
    add_power_switching()
    add_sensors()


def on_rail(side, left, width, height, depth, z=RAIL_Z):
    """The box of a device on a DIN rail. side: 1 for the left panel, -1 for the right."""
    return box(
        (left, left + width),
        both_sides(side, RAIL_FRONT, RAIL_FRONT + depth),
        (z - height / 2, z + height / 2),
        f"{width} x {height} x {depth}",
    )


def add_batteries():
    buy(
        "EL-BAT",
        "Battery EM3ev Jumbo Shark 48 V",
        "base",
        [box((-246, 122), (-44, 44), (66, 179), "pack 368 x 88 x 113")],
        4.0,
        "accent",
        loc=(0, 44.5, 0),
        more=[("base", (0, -44.5, 0), (0, 0, 0))],
        note="The 13S5P version, 14.8 Ah and 40 A. Two packs in parallel. Charge both fully before joining them. "
        "A 50 A, 58 V MIDI fuse sits in each pack's lead.",
    )


def add_computer():
    bottom = SHELF_TOP + 5  # leaves room under the computer for the clip screws
    buy(
        "EL-THOR",
        "Jetson AGX Thor dev kit",
        "base",
        [
            box(
                (-121.6, 121.6),
                (180, 292.4),
                (bottom, bottom + 56.9),
                "243.2 x 112.4 x 56.9",
            ),
            *[
                cut(box((x, x + 3), (187, 285), (bottom + 50, bottom + 60), "fin gap"))
                for x in range(-110, 110, 10)
            ],
        ],
        1.86,
        "motor",
        note="Runs from the 24 V rail (its input takes 9 to 28 V, 8 A at most). "
        "It also runs the 500 Hz motor loop, through the CAN adapter.",
    )
    part(
        "EL-CLIP",
        "Computer corner clip",
        "AL6061",
        "base",
        [
            box((122, 125), (262, 292.4), (212, 236), "side wall"),
            box((95, 125), (292.7, 295.7), (212, 236), "end wall"),
            box((122, 125), (285, 295.7), (212, 236), "corner"),
            box((104, 125), (262, 295.7), (212, 214), "foot"),
            cut(cyl("z", 112, 284, 2.25, 205, 220, "shelf bolt, M4 clear, low head")),
            cut(box((118, 130), (266, 280), (222, 230), "strap slot")),
        ],
        more=[("base", (0, 0, 0), (0, 0, 180), "mirror")],
        color="dark",
        make="bent sheet",
        sec="x",
        note="Two outer clips and a strap hold the computer. The kit has no published mounting holes.",
    )
    buy(
        "EL-CAN",
        "CAN adapter PEAK PCAN-USB X6",
        "base",
        [
            box((-60, 110), (-291, -198), (212, 277), "170 x 93 x 65"),
            *[
                box((x, x + 18), (-198, -182), (z, z + 12), "CAN plug D-Sub 9")
                for x in (-42, 16, 74)
                for z in (224, 252)
            ],
        ],
        0.55,
        "accent",
        note="The isolated version, IPEH-004064. Six CAN buses on one USB port, with a driver in the Linux kernel. "
        "Four brackets come with it; drill them to the shelf's M4 grid.",
    )


def add_right_panel_devices():
    """The 24 V supply and the fuses."""
    buy(
        "EL-DIN",
        "DIN rail TS35 x 180",
        "base",
        [
            box((-90, 90), (PANEL_FACE, RAIL_FRONT), (RAIL_Z - 17.5, RAIL_Z + 17.5), "35 x 7.5"),
            cut(
                box(
                    (-91, 91),
                    (PANEL_FACE + 1, RAIL_FRONT + 1),
                    (RAIL_Z - 12.5, RAIL_Z + 12.5),
                    "channel",
                )
            ),
            *[cut(cyl("y", x, RAIL_Z, 2.25, 180, 190, "panel, M4 clear")) for x in (-75, 75)],
        ],
        0.055,
        "steel",
        more=[TURNED_COPY],
        sec="x",
    )
    buy(
        "EL-DCDC",
        "DC-DC Mean Well DDR-240C-24",
        "base",
        [on_rail(-1, 48, 40, 125.2, 113.5)],
        0.75,
        "accent",
        note="48 V to 24 V, 240 W. One 24 V rail feeds the computer, lidar, CAN adapter and stop circuit. "
        "9 A below 43 V in, 10 A above.",
    )
    buy(
        "EL-FUSE",
        "Fuse terminal Phoenix PT 6-FSI/C (3212166)",
        "base",
        [on_rail(-1, 0, 8.2, 74.1, 45.5)],
        0.03,
        "accent",
        loc=(-62, 0, 0),
        more=[("base", (-62 + 8.2 * i, 0, 0), (0, 0, 0)) for i in range(1, 9)],
        note="Nine: two arms, lift, waist, four wheel corners, DC-DC. "
        "Littelfuse FKS blade fuses rated 80 V DC; car fuses are rated 32 V only.",
    )


def add_left_panel_devices():
    """The stop relay, the precharge parts, the 24 V terminals and the brake chopper."""
    buy(
        "EL-RELAY",
        "Safety relay Pilz PNOZ s5 (750105)",
        "base",
        [on_rail(1, -11, 22.5, 98, 120)],
        0.22,
        "accent",
        note="Its two instant contacts ask the computer to brake. "
        "Its two delayed contacts, set to 2 s, then drop the contactor and the lift brake.",
    )
    buy(
        "EL-TIMER",
        "On-delay timer Finder 80.11",
        "base",
        [on_rail(1, 16, 17.5, 90, 62)],
        0.09,
        "accent",
        note="Closes the main contactor 1 s after the precharge contactor.",
    )
    buy(
        "EL-PRE",
        "Precharge contactor Finder 22.32.0.024",
        "base",
        [on_rail(1, 34, 17.5, 85, 60)],
        0.13,
        "accent",
        note="Fills the motors' capacitors through 22 ohm before the main contactor closes.",
    )
    buy(
        "EL-24V",
        "24 V terminals, Phoenix PT 2,5 x 8",
        "base",
        [on_rail(1, -60, 41.6, 48.5, 35)],
        0.06,
        "alu",
    )
    buy(
        "EL-CHOP",
        "Brake chopper maxon DSR 70/30 (235811)",
        "base",
        [box((-90, 90), (156, PANEL_BACK), (80, 183), "180 x 103 x 26")],
        0.50,
        "accent",
        note="Set to 56 V: it burns off what the motors feed back when they brake, "
        "before they trip at 60 V. Drill the panel to its flange, M4.",
    )
    buy(
        "EL-NEG",
        "Negative busbar Blue Sea 2301, 150 A",
        "base",
        [box((-71.5, 71.5), (-PANEL_BACK, -PANEL_BACK + 35), (84, 116), "143 x 32 x 35")],
        0.20,
        "steel",
        note="On the inside of the right panel. Every return wire ends here; it is not joined to the frame. "
        "Fit its cover.",
    )


def add_power_switching():
    buy(
        "EL-CONT",
        "Contactor GX14, 24 V coil",
        "base",
        [
            box((-291, -176), (-30, 30), (212, 270), "115 x 60 x 58"),
            *[cyl("z", x, 0, 5, 270, 284, "M8 terminal") for x in (-262, -205)],
        ],
        0.43,
        "motor",
        note="Takes 48 V off every motor, two seconds after a stop button is pressed.",
    )
    buy(
        "EL-SWITCH",
        "Main switch Albright ED125LB-4, key lock",
        "base",
        [
            box(
                (-288, -245),
                (SWITCH_Y - 27.5, SWITCH_Y + 27.5),
                (SWITCH_Z - 21.5, SWITCH_Z + 21.5),
                "body 55 x 43 x 43",
            ),
            *[cyl("x", SWITCH_Y + dy, SWITCH_Z, 4, -245, -226, "terminal M8") for dy in (-16, 16)],
            *[
                cut(cyl("x", SWITCH_Y + dy, SWITCH_Z, 2.1, -289, -276, "bracket, M5 tapped"))
                for dy in (-24, 24)
            ],
            cyl("x", SWITCH_Y, SWITCH_Z, 12, -298, -288, "neck D24"),
            cyl("x", SWITCH_Y, SWITCH_Z, 20, -328, -298, "key D40"),
        ],
        0.377,
        "red",
        note="125 A at up to 96 V DC. A padlock holds it off while you work on the robot.",
    )
    buy(
        "EL-CHARGE",
        "Charge socket XT60E, panel mount",
        "base",
        [
            box((-294, -291), (SWITCH_Y - 16, SWITCH_Y + 16), (CHARGE_Z - 6, CHARGE_Z + 6), "face"),
            box((-291, -272), (SWITCH_Y - 8, SWITCH_Y + 8), (CHARGE_Z - 4, CHARGE_Z + 4), "body"),
            *[
                cut(cyl("x", SWITCH_Y + dy, CHARGE_Z, 1.75, -296, -290, "bracket, M3 clear"))
                for dy in (-12.5, 12.5)
            ],
        ],
        0.01,
        "accent",
        note="For the packs' own 54.6 V charger. Wired to the charge leads of both packs, "
        "so buy the female one, XT60E-F: no live pin is then in reach.",
    )
    buy(
        "EL-PRERES",
        "Precharge resistor 22 ohm 50 W",
        "base",
        [box((-214, -186), (-116, -66), (212, 228), "50 x 28 x 16")],
        0.035,
        "alu",
    )
    buy(
        "EL-RES",
        "Brake resistor 5 ohm 100 W",
        "base",
        [
            box((195, 290), (-24, 24), (212, 238), "95 x 48 x 26"),
            *[cut(box((x, x + 4), (-30, 30), (230, 240), "fin gap")) for x in range(200, 286, 10)],
        ],
        0.30,
        "alu",
        note="Takes the heat of long braking off the chopper. Gets hot: put a mesh cover over it.",
    )
    buy(
        "EL-WSTOP",
        "Wireless stop receiver FORT VSC-006",
        "base",
        [
            box((-284, -203), (57, 121), (218, 368), "150 x 81 x 64"),
            cyl("z", -244, 88, 5, 368, 458, "antenna"),
        ],
        0.454,
        "motor",
        note="Its two contacts sit in the same loop as the stop button on the robot. "
        "The hand-held button comes with it.",
    )


def add_sensors():
    """The IMU, and what stands on the two sensor stands."""
    buy(
        "EL-IMU",
        "IMU VectorNav VN-100 Rugged",
        "base",
        [box((217, 253), (-114.5, -81.5), (212, 221), "36 x 33 x 9")],
        0.015,
        "motor",
        note="Drill the shelf for its two 4-40 screws, 30.8 mm apart, once you hold the part.",
    )
    buy(
        "EL-ESTOP",
        "Emergency stop",
        "base",
        [
            box((-34, 34), (-34, 34), (296, 336), "box 68 x 68 x 40"),
            cyl("z", 0, 0, 12, 336, 348, "neck"),
            cyl("z", 0, 0, 20, 348, 358, "mushroom D40"),
        ],
        0.2,
        "red",
        loc=(-270, 0, 0),
    )
    buy(
        "SN-MID360",
        "Lidar Livox Mid-360",
        "base",
        [
            box((-32.5, 32.5), (-32.5, 32.5), (296, 326), "body 65 x 65"),
            cyl("z", 0, 0, 27, 326, 348, "dome"),
            cyl("z", 0, 0, 19, 348, 356, "dome cap"),
        ],
        0.265,
        "motor",
        loc=(270, 0, 0),
    )
