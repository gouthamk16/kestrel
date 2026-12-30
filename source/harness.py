"""The wiring: every cable route, joint loop, clamp point and connector, in the frame of the link that carries it.

All five motor types are solid through the middle, so no cable can pass along a joint axis. Each bundle therefore wraps
around the outside of the joint like the spring of a tape measure: clamped on both links, with enough length for the
whole joint range. LOOPS holds those wraps, RUNS the lengths clipped to a link, and CIRCUITS says what is in them.
"""

import math
from typing import NamedTuple

import numpy as np

from components import buy, part
from dsl import box, cut, cyl, plate, tube
from mobile_base import CORNER_TURNS, FIXED_LINKS, STEER_LINKS

# Bundle radii, mm.
TRUNK = 8.0  # waist and lift
UPPER = 5.5  # upper arm
FORE = 5.0  # forearm
HAND = 4.0
HEAD = 2.6
SPARE = 1.10  # loop length over the shortest that reaches


# ───────────────────────── JOINT LOOPS ─────────────────────────
class Loop(NamedTuple):
    """A bundle wrapped round a joint. Angles are in degrees, right-handed about the axis."""

    link: str  # carries the drawn loop
    centre: tuple  # a point on the joint axis
    axis: tuple
    zero: tuple  # direction of 0 deg
    offset: float  # of the loop's plane along the axis
    radius: float
    parent_clamp: float  # deg
    child_clamp: float  # deg, with the joint at zero
    bundle: float  # radius


LOOPS = {
    "waist": Loop(
        link="base",
        centre=(0, 0, 0),
        axis=(0, 0, 1),
        zero=(1, 0, 0),
        offset=284,
        radius=106,
        parent_clamp=-90,
        child_clamp=-180,
        bundle=TRUNK,
    ),
    "j1": Loop(
        link="shoulder",
        centre=(0, 0, 0),
        axis=(0, -1, 0),
        zero=(0, 0, 1),
        offset=101,
        radius=71,
        parent_clamp=0,
        child_clamp=90,
        bundle=UPPER,
    ),
    "j2": Loop(
        link="arm1",
        centre=(0, 0, 0),
        axis=(1, 0, 0),
        zero=(0, 0, 1),
        offset=-17,
        radius=59,
        parent_clamp=0,
        child_clamp=-125,
        bundle=UPPER,
    ),
    "j3": Loop(
        link="arm2",
        centre=(0, 0, 0),
        axis=(0, 0, 1),
        zero=(0, 1, 0),
        offset=-119,
        radius=62,
        parent_clamp=0,
        child_clamp=180,
        bundle=UPPER,
    ),
    "j4": Loop(
        link="arm3",
        centre=(0, 0, -310),
        axis=(0, -1, 0),
        zero=(0, 0, 1),
        offset=48,
        radius=54,
        parent_clamp=0,
        child_clamp=-180,
        bundle=FORE,
    ),
    "j5": Loop(
        link="arm4",
        centre=(0, 0, 0),
        axis=(0, 0, 1),
        zero=(0, 1, 0),
        offset=-101,
        radius=49,
        parent_clamp=0,
        child_clamp=180,
        bundle=FORE,
    ),
    "j6": Loop(
        link="arm5",
        centre=(0, 0, -280),
        axis=(0, -1, 0),
        zero=(0, 0, 1),
        offset=65,
        radius=36,
        parent_clamp=0,
        child_clamp=180,
        bundle=FORE,
    ),
    "j7": Loop(
        link="arm6",
        centre=(0, 0, 0),
        axis=(1, 0, 0),
        zero=(0, -1, 0),
        offset=-39,
        radius=50,
        parent_clamp=15,
        child_clamp=90,
        bundle=HAND,
    ),
    "head_pan": Loop(
        link="carriage",
        centre=(66, 0, 0),
        axis=(0, 0, 1),
        zero=(-1, 0, 0),
        offset=257,
        radius=33,
        parent_clamp=0,
        child_clamp=180,
        bundle=HEAD,
    ),
    "head_tilt": Loop(
        link="pan",
        centre=(48, 0, 297),
        axis=(0, 1, 0),
        zero=(0, 0, -1),
        offset=38,
        radius=26,
        parent_clamp=0,
        child_clamp=-90,
        bundle=HEAD,
    ),
}


def point_on(loop, degrees):
    """Point on a loop's circle, in the frame of the link that carries it."""
    centre, axis, zero = (np.array(v, float) for v in (loop.centre, loop.axis, loop.zero))
    quarter = np.cross(axis, zero)
    angle = math.radians(degrees)
    around = loop.radius * (math.cos(angle) * zero + math.sin(angle) * quarter)
    return tuple(np.round(centre + axis * loop.offset + around, 3))


def on_loop(joint, degrees):
    return point_on(LOOPS[joint], degrees)


def loop_path(joint):
    """The loop as drawn at joint zero."""
    loop = LOOPS[joint]
    start, end = loop.parent_clamp, loop.child_clamp
    count = max(3, int(abs(end - start) / 15) + 1)
    return [point_on(loop, angle) for angle in np.linspace(start, end, count)]


def widest_wrap(joint, lowest, highest):
    """The largest angle a loop covers between these joint limits, all in degrees."""
    loop = LOOPS[joint]
    return max(abs(loop.child_clamp + q - loop.parent_clamp) for q in (lowest, highest))


def loop_length(joint, lowest, highest):
    """Length to cut for a loop, for joint limits in degrees."""
    return SPARE * LOOPS[joint].radius * math.radians(widest_wrap(joint, lowest, highest))


# ───────────────────────── CABLE CHAIN ─────────────────────────
# On the back of the column, from the column to the carriage.
CHAIN_X = -126
CHAIN_Y = 38  # one end runs at +y, the other at -y
CHAIN_BEND = 38  # radius
CHAIN_FIXED_END = 985  # height on the column
CHAIN_RADIUS = 12.5
LIFT_LOWEST, LIFT_TRAVEL = 720, 520  # as in robot.py
CHAIN_LENGTH = LIFT_TRAVEL / 2 + math.pi * CHAIN_BEND + 70


def chain_path(lift=0):
    """Centre line of the cable chain, in the torso frame, for a carriage height."""
    moving_end = LIFT_LOWEST + lift
    straight = CHAIN_LENGTH - math.pi * CHAIN_BEND
    bend_z = (CHAIN_FIXED_END + moving_end - straight) / 2
    bend = [
        (CHAIN_X, CHAIN_BEND * math.cos(angle), bend_z - CHAIN_BEND * math.sin(angle))
        for angle in np.linspace(0, math.pi, 13)
    ]
    return [
        (CHAIN_X, CHAIN_Y, CHAIN_FIXED_END),
        (CHAIN_X, CHAIN_Y, (CHAIN_FIXED_END + bend_z) / 2),
        *bend,
        (CHAIN_X, -CHAIN_Y, (moving_end + bend_z) / 2),
        (CHAIN_X, -CHAIN_Y, moving_end),
    ]


# ───────────────────────── ROUTES ─────────────────────────
class Run(NamedTuple):
    """A length of cable clipped to one link."""

    link: str  # "mount" and "steer" stand for that link of every wheel corner
    radius: float
    points: list
    what: str


def corner_point(along, left, z):
    """Point in a wheel corner: along the diagonal from the steer axis, away from the waist, and to its left, in mm."""
    half = math.sqrt(0.5)
    return round(half * (along - left), 2), round(half * (along + left), 2), z


def waist_arc(radius, z, start, end, step=20):
    """Points on an arc round the waist axis, about step degrees apart."""
    count = max(2, int(abs(end - start) / step) + 1)
    return [
        (radius * math.cos(math.radians(angle)), radius * math.sin(math.radians(angle)), z)
        for angle in np.linspace(start, end, count)
    ]


def elbow_half_turn():
    """Half a turn round the J5 motor, from the front of the arm to its back, going down 14 mm."""
    return [
        (49 * math.sin(angle), -49 * math.cos(angle), -76 - 14 * angle / math.pi)
        for angle in np.linspace(0, math.pi, 9)[1:]
    ]


RUNS = {
    # base
    "BAT": Run(
        "base",
        4.0,
        [
            (-246, -40, 165),
            (-262, -41, 172),
            (-256, -42, 188),
            (-228, -43, 200),
            (-224, -43, 214),
            (-222, -52, 230),
            (-222, -66, 240),
            (-226, -75, 242),
        ],
        "batteries to main switch, 8 AWG pair",
    ),
    "CHARGE": Run(
        "base",
        3.0,
        [
            (-272, -91, 284),
            (-250, -84, 282),
            (-228, -66, 262),
            (-224, -56, 236),
            (-224, -54, 212),
            (-230, -55, 196),
            (-250, -57, 186),
            (-256, -62, 176),
            (-246, -66, 170),
        ],
        "charge socket to both packs",
    ),
    "MAIN": Run(
        "base",
        4.0,
        [
            (-226, -107, 242),
            (-210, -100, 250),
            (-202, -72, 266),
            (-206, -40, 282),
            (-226, -16, 286),
            (-244, -6, 285),
            (-262, 0, 284),
        ],
        "main switch to contactor, 8 AWG",
    ),
    "BUS": Run(
        "base",
        4.0,
        [
            (-205, 0, 284),
            (-184, -12, 283),
            (-164, -34, 262),
            (-152, -56, 236),
            (-132, -76, 223),
            (-100, -100, 220),
            (-76, -122, 219),
            (-63, -140, 217),
            (-60, -152, 206),
            (-62, -168, 196),
            (-63, -182, 193),
            (-58, -197, 188),
            (-46, -212, 175),
        ],
        "contactor to fuses, 8 AWG",
    ),
    "FEED": Run(
        "base",
        5.0,
        [
            (-18, -214, 176),
            (-36, -206, 185),
            (-49, -195, 192),
            (-52, -180, 193),
            (-51, -164, 196),
            (-49, -146, 206),
            (-56, -128, 216),
            (-60, -103, 219),
        ],
        "from the fuses and the 24 V supply up to the rings",
    ),
    "CONTROL": Run(
        "base",
        4.0,
        [
            (-36, 212, 162),
            (-31, 211, 176),
            (-20, 209, 188),
            (0, 207, 190),
            (34, 204, 191),
            (49, 195, 192),
            (52, 180, 193),
            (52, 164, 196),
            (52, 146, 206),
            (56, 128, 216),
            (60, 103, 219),
        ],
        "24 V terminals, stop relay and precharge",
    ),
    "CHOPPER": Run(
        "base",
        3.0,
        [
            (74, 168, 186),
            (68, 162, 194),
            (64, 154, 204),
            (68, 138, 214),
            (74, 116, 220),
            (72, 98, 220),
        ],
        "brake chopper",
    ),
    "RING_L": Run(
        "base",
        6.0,
        [
            (-140, -40, 220),
            (-150, 0, 221),
            (-128, 40, 220),
            *waist_arc(119, 219, 146, 25),
            (138, 40, 219),
            (180, 52, 219),
            (196, 66, 222),
        ],
        "left ring: wheel corners, stop circuit, brake chopper",
    ),
    "RING_R": Run(
        "base",
        6.0,
        [
            (-150, 0, 221),
            (-140, -40, 220),
            *waist_arc(119, 219, 214, 335),
            (140, -40, 219),
            (176, -62, 219),
            (206, -84, 219),
        ],
        "right ring: wheel corners, CAN, lidar, IMU",
    ),
    "WAIST_MOTOR": Run(
        "base",
        3.0,
        [
            (-44, 0, 213),
            (-47, 3, 202),
            (-54, 8, 193),
            (-80, 20, 191),
            (-115, 34, 191),
            (-137, 42, 200),
            (-142, 46, 212),
            (-150, 52, 219),
        ],
        "waist motor",
    ),
    "RT_CAN": Run(
        "base",
        5.0,
        [(34, -181, 244), (36, -168, 230), (38, -142, 220), (30, -119, 219)],
        "six CAN pairs and the adapter's USB",
    ),
    "DCDC": Run(
        "base",
        3.0,
        [
            (6, -214, 176),
            (22, -218, 180),
            (34, -228, 193),
            (45, -238, 199.3),
            (68, -258, 199.3),
        ],
        "DC-DC in and out",
    ),
    "THOR": Run(
        "base",
        4.0,
        [(-60, 180, 236), (-60, 168, 230), (-62, 140, 222), (-60, 112, 220)],
        "24 V, Ethernet and USB to the computer",
    ),
    "TO_WAIST": Run(
        "base",
        TRUNK,
        [
            (40, -128, 222),
            (24, -124, 230),
            (6, -114, 250),
            (0, -107, 268),
            (-4, -106, 280),
            (-14, -105, 284),
        ],
        "trunk up into the waist tray",
    ),
    "LIDAR": Run(
        "base",
        2.6,
        [(185, -46, 220), (205, -44, 226), (232, -28, 250), (252, -12, 276), (266, 0, 296)],
        "lidar: 24 V and Ethernet",
    ),
    "RESISTOR": Run(
        "base",
        2.2,
        [(196, 66, 222), (212, 62, 226), (226, 48, 232), (227, 34, 231), (226, 24, 226)],
        "brake resistor",
    ),
    "ESTOP": Run(
        "base",
        2.2,
        [
            (-268, 0, 296),
            (-264, 16, 283),
            (-261, 36, 274),
            (-248, 46, 260),
            (-222, 48, 240),
            (-190, 48, 226),
            (-165, 36, 221),
            (-150, 12, 221),
        ],
        "emergency stop loop: two contacts",
    ),
    "WIRELESS": Run(
        "base",
        2.5,
        [(-226, 57, 262), (-220, 51, 256), (-208, 48, 244), (-188, 50, 228), (-165, 44, 221)],
        "wireless stop receiver: two contacts and 24 V",
    ),
    # wheel corners: once per corner
    "STEER_MOTOR": Run(
        "mount",
        3.0,
        [corner_point(-172, 0, 219), corner_point(-150, 0, 219), corner_point(-134, 0, 216)],
        "steer motor",
    ),
    "TO_SLIP": Run(
        "mount",
        3.0,
        [
            corner_point(-171, 8, 219),
            corner_point(-160, 34, 224),
            corner_point(-146, 48, 238),
            corner_point(-126, 50, 268),
            corner_point(-100, 44, 288),
            corner_point(-50, 18, 291),
            corner_point(-14, 3, 292),
            corner_point(0, 0, 285),
        ],
        "drive motor feed to the slip ring",
    ),
    "DRIVE_MOTOR": Run(
        "steer",
        3.0,
        [
            (0, 0, 236),
            (0, 0, 206),
            (0, -5, 193),
            (0, -13, 190),
            (0, -25, 189),
            (-10, -37, 184),
            (-26, -39, 176),
            (-30, -39, 162),
            (-30, -40, 135),
            (-30, -40, 110),
        ],
        "slip ring to the drive motor",
    ),
    # column
    "COLUMN": Run(
        "torso",
        TRUNK,
        [
            on_loop("waist", 180),
            (-100, 1, 297),
            (-97, 2, 309),
            (-97, 3, 335),
            (-97, 4, 378),
            (-90, 7, 430),
            (-80, 12, 560),
            (-76, 24, 800),
            (-78, 32, 930),
            (-88, 37, 970),
            (-106, 38, 985),
            (-126, 38, 985),
        ],
        "trunk inside the column",
    ),
    "LIFT_MOTOR": Run(
        "torso",
        3.0,
        [
            (-78, 12, 520),
            (-60, 4, 540),
            (-34, 0, 546),
            (-10, 0, 543),
            (20, 0, 536),
            (34, 0, 530),
            (38, 0, 512),
        ],
        "lift motor",
    ),
    "LIFT_BRAKE": Run(
        "torso",
        2.5,
        [
            (-78, 28, 900),
            (-72, 14, 960),
            (-70, 0, 1060),
            (-70, 0, 1200),
            (-74, 0, 1290),
            (-90, 0, 1316),
            (-108, 0, 1322),
            (-126, 0, 1325),
            (-140, 0, 1334),
        ],
        "lift brake",
    ),
    "SWITCH_LOW": Run(
        "torso",
        1.5,
        [(-76, -36, 700), (-76, -26, 703), (-75, -8, 722), (-74, 6, 750), (-75, 10, 775)],
        "lower end switch",
    ),
    "SWITCH_HIGH": Run(
        "torso",
        1.5,
        [(-76, -36, 1260), (-76, -26, 1257), (-70, -8, 1236), (-70, -1, 1205)],
        "upper end switch",
    ),
    # carriage
    "OVER_CARRIAGE": Run(
        "carriage",
        TRUNK,
        [
            (-126, -38, 0),
            (-126, -56, 19),
            (-122, -76, 26),
            (-106, -96, 34),
            (-60, -100, 50),
            (-25, -98, 78),
            (-20, -92, 106),
            (-14, -80, 125),
            (-2, -64, 128),
            (14, -50, 108),
            (23, -41, 80),
            (25, -37, 50),
            (30, -20, 20),
        ],
        "trunk over the carriage into the shoulder beam",
    ),
    "HEAD": Run(
        "carriage",
        HEAD,
        [
            (40, -10, 20),
            (58, -2, 45),
            (66, 0, 70),
            (62, 0, 130),
            (52, 0, 175),
            (40, 0, 190),
            (30, 0, 204),
            (30, 0, 235),
            on_loop("head_pan", 0),
        ],
        "head motors and head camera",
    ),
    "CROSS": Run(
        "carriage",
        UPPER,
        [(40, -52, 10), (34, -25, 4), (32, 0, 2), (34, 25, 4), (40, 52, 10)],
        "split to both arms, inside the beam",
    ),
    # arms: modelled once, mirrored to the right
    "SHOULDER": Run(
        "shoulder",
        UPPER,
        [
            (-12, -182, 15),
            (-4, -174, 40),
            (0, -170, 62),
            (0, -158, 78),
            (0, -130, 79),
            (0, -110, 75),
            on_loop("j1", 0),
        ],
        "beam to J1",
    ),
    "YOKE": Run(
        "arm1",
        UPPER,
        [
            on_loop("j1", 90),
            (-84, -100, 14),
            (-98, -90, 34),
            (-98, -70, 56),
            (-88, -40, 74),
            (-62, -8, 81),
            (-42, 5, 78),
            (-28, 5, 69),
            on_loop("j2", 0),
        ],
        "J1 to J2",
    ),
    "ROOT": Run(
        "arm2",
        UPPER,
        [
            on_loop("j2", -125),
            (-14, 56, -46),
            (-6, 66, -60),
            (0, 66, -80),
            (0, 64, -104),
            on_loop("j3", 0),
        ],
        "J2 to J3",
    ),
    "UPPER_ARM": Run(
        "arm3",
        FORE,
        [
            on_loop("j3", 180),
            (4, -60, -134),
            (12, -50, -160),
            (14, -46, -190),
            (8, -46, -230),
            (2, -47, -250),
            on_loop("j4", 0),
        ],
        "J3 to J4, on the motor plate",
    ),
    "ELBOW": Run(
        "arm4",
        FORE,
        [(*on_loop("j4", -180)[:2], -54), (0, -49, -68), *elbow_half_turn(), on_loop("j5", 0)],
        "J4 to J5, half a turn round the J5 motor",
    ),
    "FOREARM": Run(
        "arm5",
        FORE,
        [
            on_loop("j5", 180),
            (0, -56, -101),
            (0, -62.5, -110),
            (0, -62, -180),
            (0, -63, -225),
            on_loop("j6", 0),
        ],
        "J5 to J6, on the motor plate",
    ),
    "WRIST": Run(
        "arm6",
        HAND,
        [(0, -65, -36), (-10, -62, -46), (-26, -57, -34), (-36, -52, -22), on_loop("j7", 15)],
        "J6 to J7",
    ),
    "GRIP": Run(
        "arm7",
        HAND,
        [
            on_loop("j7", 90),
            (-39, 12, -58),
            (-39, 30, -65),
            (-29, 37, -67),
            (-16, 34, -67),
            (-15, 21, -67),
        ],
        "gripper motor",
    ),
    "HAND_CAMERA": Run(
        "arm7",
        2.3,
        [
            (-39, -2, -60),
            (-38, -26, -68),
            (-14, -36, -72),
            (18, -35, -70),
            (38, -28, -65),
            (48, -24, -66),
        ],
        "wrist camera, USB 3",
    ),
    # head
    "PAN": Run(
        "pan",
        HEAD,
        [(33, 0, 257), (42, 6, 259), (50, 24, 264), on_loop("head_tilt", 0)],
        "pan to tilt",
    ),
    "HEAD_CAMERA": Run(
        "tilt",
        HEAD,
        [(26, 38, 0), (16, 47, 0), (17, 64, 0), (32, 73, 0), (45, 72, 0), (47, 60, 0)],
        "head camera, USB 3",
    ),
}


# ───────────────────────── CIRCUITS ─────────────────────────
ARM_ROUTE = [
    "OVER_CARRIAGE",
    "CROSS",
    "SHOULDER",
    "j1",
    "YOKE",
    "j2",
    "ROOT",
    "j3",
    "UPPER_ARM",
    "j4",
    "ELBOW",
    "j5",
    "FOREARM",
    "j6",
    "WRIST",
    "j7",
]
TO_CARRIAGE = ["RING_R", "TO_WAIST", "waist", "COLUMN", "lift"]
TO_COLUMN = TO_CARRIAGE[:4]
TO_ELBOW, TO_HAND = ARM_ROUTE[:9], ARM_ROUTE[9:]


class Circuit(NamedTuple):
    start: str
    end: str
    conductors: str
    fuse: str
    connector: str  # at the far end
    route: list  # the runs and loops it passes through


MOTOR_FUSE = "25 A, 80 V blade"
MOTOR_PAIR = "2 x 14 AWG silicone"
CAN_CONNECTOR = "GH1.25 2-pin; 120 ohm at both ends"

CIRCUITS = {
    "P1 battery": Circuit(
        "two packs in parallel",
        "main switch",
        "2 x 8 AWG silicone",
        "50 A, 58 V MIDI in each pack's lead",
        "XT90 at each pack, M8 lugs",
        ["BAT"],
    ),
    "P2 bus": Circuit(
        "main switch",
        "contactor, fuses",
        "2 x 8 AWG silicone",
        "-",
        "M8 ring lugs",
        ["MAIN", "BUS"],
    ),
    "P3 left arm": Circuit(
        "fuses",
        "left J1 to J4 motors",
        MOTOR_PAIR,
        MOTOR_FUSE,
        "XT30PB, one T-splice per motor",
        ["FEED", *TO_CARRIAGE, *TO_ELBOW],
    ),
    "P4 right arm": Circuit(
        "fuses",
        "right J1 to J4 motors",
        MOTOR_PAIR,
        MOTOR_FUSE,
        "XT30PB, one T-splice per motor",
        ["FEED", *TO_CARRIAGE, *TO_ELBOW],
    ),
    "P5 left hand": Circuit(
        "left J4 splice",
        "left J5 to J7 motors, gripper",
        "2 x 18 AWG silicone",
        "10 A inline at the splice",
        "XT30PB",
        TO_HAND + ["GRIP"],
    ),
    "P6 right hand": Circuit(
        "right J4 splice",
        "right J5 to J7 motors, gripper",
        "2 x 18 AWG silicone",
        "10 A inline at the splice",
        "XT30PB",
        TO_HAND + ["GRIP"],
    ),
    "P7 lift": Circuit(
        "fuses",
        "lift motor",
        MOTOR_PAIR,
        MOTOR_FUSE,
        "XT30PB",
        ["FEED", *TO_COLUMN, "LIFT_MOTOR"],
    ),
    "P8 waist": Circuit(
        "fuses",
        "waist motor",
        MOTOR_PAIR,
        MOTOR_FUSE,
        "XT30PB",
        ["FEED", "RING_R", "WAIST_MOTOR"],
    ),
    "P9 head": Circuit(
        "P3 at the beam",
        "pan and tilt motors",
        "2 x 20 AWG silicone",
        "5 A inline",
        "XT30PB",
        ["HEAD", "head_pan", "PAN"],
    ),
    "P10-13 wheel corners": Circuit(
        "fuses",
        "steer and drive motor, each corner",
        "2 x 16 AWG silicone",
        "10 A, 80 V blade, the slip ring's limit",
        "XT30PB",
        ["FEED", "RING_R", "RING_L", "TO_SLIP", "DRIVE_MOTOR"],
    ),
    "P14 DC-DC": Circuit(
        "fuses", "DC-DC", "2 x 16 AWG", "10 A, 80 V blade", "screw terminals", ["DCDC"]
    ),
    "P15 24 V": Circuit(
        "DC-DC",
        "24 V terminals",
        "2 x 14 AWG",
        "10 A, the DC-DC's own limit",
        "screw terminals",
        ["DCDC", "FEED", "RING_R", "RING_L", "CONTROL"],
    ),
    "P16 computer": Circuit(
        "24 V terminals",
        "computer, CAN adapter",
        "2 x 16 AWG",
        "8 A",
        "computer: its own Microfit plug",
        ["CONTROL", "RING_L", "THOR"],
    ),
    "P17 brake chopper": Circuit(
        "fuses",
        "chopper, then brake resistor",
        MOTOR_PAIR,
        "none: it must stay connected while the motors brake",
        "screw terminals",
        ["FEED", "RING_R", "RING_L", "CHOPPER", "RESISTOR"],
    ),
    "P18 charging": Circuit(
        "charge socket",
        "charge leads of both packs",
        "2 x 14 AWG",
        "10 A inline",
        "XT60",
        ["CHARGE"],
    ),
    "CAN 0 left arm, head": Circuit(
        "CAN adapter",
        "left J1 to J4; pan and tilt",
        "1 twisted pair 24 AWG",
        "-",
        CAN_CONNECTOR,
        ["RT_CAN", *TO_CARRIAGE[1:], *ARM_ROUTE[:9]],
    ),
    "CAN 1 left hand": Circuit(
        "CAN adapter",
        "left J5 to J7 and gripper",
        "1 twisted pair 24 AWG",
        "-",
        CAN_CONNECTOR,
        ["RT_CAN", *TO_CARRIAGE[1:], *ARM_ROUTE, "GRIP"],
    ),
    "CAN 2, 3 right arm": Circuit(
        "CAN adapter",
        "right J1 to J4; J5 to J7 and gripper",
        "2 twisted pairs 24 AWG",
        "-",
        CAN_CONNECTOR,
        ["RT_CAN", *TO_CARRIAGE[1:], *ARM_ROUTE, "GRIP"],
    ),
    "CAN 4 front wheels, waist": Circuit(
        "CAN adapter",
        "front corners, waist",
        "1 twisted pair 24 AWG",
        "-",
        "through each slip ring",
        ["RT_CAN", "RING_R", "TO_SLIP", "DRIVE_MOTOR"],
    ),
    "CAN 5 rear wheels, lift": Circuit(
        "CAN adapter",
        "rear corners, lift",
        "1 twisted pair 24 AWG",
        "-",
        "through each slip ring",
        ["RT_CAN", *TO_CARRIAGE[1:4], "LIFT_MOTOR"],
    ),
    "USB CAN": Circuit(
        "computer",
        "CAN adapter",
        "USB 2",
        "-",
        "USB-A",
        ["THOR", "RING_L", "RING_R", "RT_CAN"],
    ),
    "USB cameras": Circuit(
        "computer",
        "powered USB 3 hub in the shoulder beam",
        "1 active USB 3 cable, 5 m",
        "-",
        "USB-C, screw lock",
        ["THOR", *TO_CARRIAGE, "OVER_CARRIAGE"],
    ),
    "USB head": Circuit(
        "hub",
        "head camera D455",
        "USB 3 passive",
        "-",
        "USB-C, screw lock",
        ["HEAD", "head_pan", "PAN", "head_tilt", "HEAD_CAMERA"],
    ),
    "USB hands": Circuit(
        "hub",
        "wrist camera D405, each arm",
        "USB 3 passive, high-flex",
        "-",
        "USB-C, screw lock",
        ARM_ROUTE[1:] + ["HAND_CAMERA"],
    ),
    "ETH lidar": Circuit(
        "computer",
        "lidar",
        "Cat 5e, 4 cores, and 24 V",
        "2 A",
        "M12",
        ["THOR", "RING_L", "RING_R", "LIDAR"],
    ),
    "SER IMU": Circuit(
        "computer",
        "IMU",
        "RS-232 with 5 V, 4 cores, and its USB converter",
        "-",
        "the maker's own cable",
        ["THOR", "RING_L", "RING_R", "LIDAR"],
    ),
    "S1 stop buttons": Circuit(
        "safety relay",
        "stop button and wireless receiver, in series",
        "4 x 22 AWG",
        "2 A",
        "screw terminals, two contacts in each",
        ["CONTROL", "RING_L", "ESTOP", "WIRELESS"],
    ),
    "S2 lift brake": Circuit(
        "safety relay, delayed contact",
        "lift brake",
        "2 x 20 AWG",
        "2 A",
        "screw terminals; suppressor across the coil",
        ["CONTROL", "RING_L", "RING_R", *TO_COLUMN[1:], "LIFT_BRAKE"],
    ),
    "S3 end switches": Circuit(
        "computer",
        "upper and lower end switch",
        "3 x 26 AWG each",
        "-",
        "M8 3-pin",
        ["THOR", "RING_L", "RING_R", *TO_COLUMN[1:], "SWITCH_LOW", "SWITCH_HIGH"],
    ),
}


# ───────────────────────── PARTS ─────────────────────────
def add_parts():
    """Add the wiring, and the parts that guide it, to the robot."""
    add_cable_guides()
    add_runs()
    add_loops()
    add_loop_clamps()


def add_cable_guides():
    part(
        "BS-08",
        "Waist cable tray",
        "PA12-CF",
        "base",
        [
            cyl("z", 0, 0, 122, 272, 275, "floor"),
            cyl("z", 0, 0, 122, 272, 291, "outer wall"),
            cut(cyl("z", 0, 0, 119, 275, 300, "channel")),
            cyl("z", 0, 0, 90, 252, 275, "collar"),
            cut(cyl("z", 0, 0, 84.2, 250, 300, "waist housing D168")),
            cut(plate("z", [(-3, -106, 11), (14, -106, 11)], 260, 280, "trunk entry")),
            *[
                cut(cyl(axis, 0, 258, 2.25, *ends, "waist housing, M4 clear"))
                for axis in "xy"
                for ends in ((80, 95), (-95, -80))
            ],
            cut(cyl("z", 0, 0, 5, 268, 280, "drain and tie holes", n=8, bc=106, a0=10)),
        ],
        color="shell",
        make="MJF print",
        sec="y",
        note="The trunk lies in here as one loose turn and winds up or out as the waist turns 170 deg each way.",
    )
    part(
        "TS-15",
        "Cable chain arm",
        "AL6061",
        "carriage",
        [
            box((-145, -15), (-83, -79), (-14, 14), "arm"),
            box((-145, -141), (-83, -24), (-14, 14), "chain plate"),
            cut(cyl("y", -50, 0, 2.75, -90, -70, "spring clamp bolt, M5 clear")),
            *[cut(cyl("y", x, 0, 8, -90, -70, "lightening hole")) for x in (-128, -106)],
            *[cut(cyl("x", y, 0, 1.65, -150, -130, "chain end, M4 tapped")) for y in (-46, -30)],
            *[cut(cyl("y", -76, z, 1.25, -90, -70, "switch flag, M3 tapped")) for z in (-8, 8)],
        ],
        color="dark",
        make="bent sheet",
        sec="z",
        note="Shares the right-hand spring clamp's M5 screw: fit one 5 mm longer.",
    )
    buy(
        "CH-LIFT",
        "Cable chain, 25 x 20 inside, R38",
        "torso",
        [tube(chain_path(), CHAIN_RADIUS, "chain, 25 wide")],
        0.35,
        "chain",
        note=f"{CHAIN_LENGTH:.0f} mm between its ends. Drawn as a round tube at the lowest carriage height; "
        "the simulator moves it with the lift.",
    )


def add_runs():
    corner_links = {  # the links a run is repeated on, and how it is turned there
        "mount": (FIXED_LINKS, CORNER_TURNS),
        "steer": (STEER_LINKS, (0, 0, 0, 0)),
    }
    for name, run in RUNS.items():
        links, turns = corner_links.get(run.link, ([run.link], (0,)))
        part(
            f"W-{name}",
            f"Cable: {run.what}",
            "CABLE",
            links[0],
            [tube(run.points, run.radius, run.what)],
            more=[(link, (0, 0, 0), (0, 0, turn)) for link, turn in zip(links[1:], turns[1:])],
            color="cable",
            make="harness",
        )


def add_loops():
    for joint, loop in LOOPS.items():
        what = f"loop round {joint}"
        part(
            f"W-LOOP-{joint}",
            f"Cable: {what}",
            "CABLE",
            loop.link,
            [tube(loop_path(joint), loop.bundle, what)],
            color="loop",
            make="harness",
        )


def add_loop_clamps():
    """A clamp where each loop meets its parent link."""
    clips = {}
    for joint, loop in LOOPS.items():
        start, following = (np.array(point) for point in loop_path(joint)[:2])
        along = (following - start) / np.linalg.norm(following - start)
        path = [start - 1 * along, start + 4 * along, start + 9 * along]
        clips.setdefault(loop.link, []).append(tube(path, loop.bundle + 2, "P-clip"))
    for link, steps in clips.items():
        part(
            f"W-CLAMP-{link}",
            f"Cable clamp, {link}",
            "PA12-CF",
            link,
            steps,
            color="accent",
            make="P-clip",
        )
