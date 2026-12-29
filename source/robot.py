"""KESTREL: every part of the robot, in millimetres. Left arm is modelled; the right arm is its mirror.

Each part() call is one part, built up from the shapes in dsl.py: added in order, or cut away with
cut(). mount() and output() add the features a motor needs on its rear and on its output side.
"""

import math
from typing import NamedTuple

import numpy as np

from dsl import AXES, Part, aim, box, cut, cyl, euler, plate, poly

# ───────────────────────── MAIN DIMENSIONS ─────────────────────────
UPPER_ARM, FOREARM, HAND = 310, 280, 170  # shoulder to elbow to wrist to fingertips
SHOULDER = (110, 220, 0)  # left shoulder centre in the carriage frame
SHOULDER_SWEEP = 20  # J1 axis yawed forward, deg
LIFT_LOWEST, LIFT_TRAVEL = 720, 520  # carriage height range above ground
CASTER = 205  # steer axes at (+-205, +-205)
TRAIL = 30  # caster offset
WHEEL_R = 75

# J1..J7, deg
READY_POSE = (20, 10, 0, 95, 0, -25, 0)
STOW_POSE = (-35, 5, 0, 118, 0, 0, 0)
# deg or mm; arm joints are in kinematics.py
JOINT_RANGE = {
    "waist": (-170, 170),
    "lift": (0, LIFT_TRAVEL),
    "head_pan": (-110, 110),
    "head_tilt": (-60, 75),
    "jaw": (0, 45),
}


# ───────────────────────── MOTORS ─────────────────────────
class Screws(NamedTuple):
    """Threaded holes on a motor. Angles are seen from the output side, from the cable side of the body."""

    circle: float  # radius
    angles: tuple  # deg
    thread: int  # M size
    clear_depth: float  # before the thread starts
    thread_depth: float


class Pins(NamedTuple):
    """Dowels on a motor's output."""

    circle: float
    angles: tuple
    diameter: float
    height: float  # how far they stand proud, or minus the depth of a dowel hole


class Motor(NamedTuple):
    """Interfaces of a RobStride actuator. Distances are behind the output face."""

    room: float  # length each motor is given
    diameter: float
    mass: float  # kg
    seat: float  # rear mounting face
    end: float  # rear of the end cover
    cover: float  # radius of the end cover
    front: float  # front face of the body
    flange: float  # radius of the output flange
    ring: tuple  # fixed ring round the output: inner radius, outer radius, depth of its face
    cables: tuple  # connector boxes: x from, x to, half width, depth from, depth to
    post: float  # radius of a mounting post
    rear: Screws
    out: Screws
    pin: Pins


FOUR_SCREWS = (22.5, 157.5, 202.5, 337.5)
SIX_SCREWS = tuple(range(0, 360, 60))
# Read from RobStride's STEP files (vendor/robstride); mass from the published listings.
MOTORS = {
    "RS04": Motor(
        room=56,
        diameter=120,
        mass=1.420,
        seat=39.5,
        end=52.7,
        cover=47,
        front=0.5,
        flange=25,
        ring=(30.3, 60, 0.5),
        cables=((39, 47, 10, 41, 52), (-58, -39, 3.7, 43.7, 47.3)),
        post=5,
        rear=Screws(53, tuple(range(18, 360, 36)), 4, 0, 6),
        out=Screws(18, tuple(a for a in range(0, 360, 30) if a % 120), 5, 0, 3.5),
        pin=Pins(18, (0, 120, 240), 6, 2.7),
    ),
    "RS03": Motor(
        room=56,
        diameter=102,
        mass=0.900,
        seat=42,
        end=56.6,
        cover=39.8,
        front=2.5,
        flange=23.5,
        ring=(29, 35, 0),
        cables=((32, 40.3, 11, 50, 56), (-40.3, -32, 11, 50, 56)),
        post=5.5,
        rear=Screws(49, FOUR_SCREWS, 4, 2.5, 11),
        out=Screws(15.2, SIX_SCREWS, 4, 0, 9),
        pin=Pins(15.2, (30, 150, 270), 4, -7),
    ),
    "RS06": Motor(
        room=49,
        diameter=87,
        mass=0.621,
        seat=34.5,
        end=50.5,
        cover=35,
        front=1.5,
        flange=18.5,
        ring=(23.5, 26, 0),
        cables=((27, 35.5, 10, 38, 45.5), (-35.5, -27, 10, 38, 45.5)),
        post=5,
        rear=Screws(41, FOUR_SCREWS, 3, 2.5, 8),
        out=Screws(12, SIX_SCREWS, 4, 0, 4.2),
        pin=Pins(12, (30, 150, 270), 4, -4),
    ),
    "RS02": Motor(
        room=45.5,
        diameter=78.5,
        mass=0.380,
        seat=32,
        end=45.5,
        cover=32.5,
        front=4,
        flange=15,
        ring=(18.8, 21.5, 0.5),
        cables=((25, 36, 6, 34.8, 40), (-36, -25, 6, 34.8, 40)),
        post=3.25,
        rear=Screws(36.5, (40, 80, 120, 240, 280, 320), 3, 1.5, 26),
        out=Screws(12, tuple(a + 30 for a in SIX_SCREWS), 4, 0, 6),
        pin=Pins(12, (0, 120, 240), 4, -5.5),
    ),
    "RS05": Motor(
        room=44,
        diameter=46,
        mass=0.191,
        seat=44,
        end=44,
        cover=23,
        front=0,
        flange=15,
        ring=(17.8, 23, 0),
        cables=((15, 23.6, 7, 34, 39.5),),
        post=0,
        rear=Screws(19.25, (37, 127, 217, 307), 3, 1.9, 9.6),
        out=Screws(12, SIX_SCREWS, 4, 0, 3.6),
        pin=Pins(9.5, (90, 210, 330), 4, 2.7),
    ),
}
WITH_OUTPUT_DOWELS = ("RS03", "RS04", "RS05")

# How each motor is turned: output direction, then cable side.
X, Y, Z = np.eye(3)
GRIP_CABLE = math.radians(127)
MOTOR_TURN = {
    joint: aim(out, cable)
    for joint, (out, cable) in {
        "j1": (Y, -X),
        "j1_right": (-Y, -X),
        "j2": (X, Y),
        "j3": (-Z, X),
        "j4": (Y, X),
        "j5": (-Z, Y),
        "j6": (Y, X),
        "j7": (X, Z),
        "grip": (-Z, (math.cos(GRIP_CABLE), math.sin(GRIP_CABLE), 0)),
        "pan": (Z, -X),
        "tilt": (Y, -X),
        "waist": (Z, -X),
        "lift": (-X, Z),
        "drive": (Y, Z),
        "steer": (-Z, X),
    }.items()
}


def output_direction(joint):
    """The axis a joint's motor output points along, and its sign."""
    out = euler(MOTOR_TURN[joint])[:, 2]
    axis = int(abs(out).argmax())
    return "xyz"[axis], round(out[axis])


def holes(motor, joint, kind, u, v, r, lo, hi, label, **options):
    """Cylinders at the "rear", "out" or "pin" positions of a motor, turned as in this joint (None: as in the catalogue)."""
    rotation = euler(MOTOR_TURN[joint]) if joint else np.eye(3)
    axis = "xyz"[int(abs(rotation[:, 2]).argmax())]
    u_index, v_index, _ = AXES[axis]
    pattern = getattr(MOTORS[motor], kind)

    angles = []
    for angle in pattern.angles:
        angle = math.radians(angle)
        turned = rotation @ (math.cos(angle), math.sin(angle), 0)
        degrees = math.degrees(math.atan2(turned[v_index], turned[u_index]))
        angles.append(round(degrees % 360, 2) % 360)
    return cyl(
        axis,
        u,
        v,
        r,
        min(lo, hi),
        max(lo, hi),
        label,
        n=len(angles),
        bc=pattern.circle,
        at=tuple(sorted(angles)),
        **options,
    )


def mount(motor, joint, u, v, face, thickness, post=True, **options):
    """Rear mounting for a motor whose output face is at `face`, on a plate this thick. Posts reach past the end cover to the motor's seat."""
    shape = MOTORS[motor]
    axis, sign = output_direction(joint)
    seat = face - sign * shape.seat
    plate_face = face - sign * shape.room if post else seat
    thread = shape.rear.thread
    screw_holes = cut(
        holes(
            motor,
            joint,
            "rear",
            u,
            v,
            thread / 2 + 0.25,
            plate_face - sign * (thickness + 1),
            seat + sign,
            f"{motor} body mount, M{thread} clear",
            **options,
        )
    )
    if shape.seat == shape.room or not post:
        return [screw_holes]

    steps = []
    cover_depth = max(
        0, shape.end + 0.5 - shape.room
    )  # how far the end cover reaches into the plate
    if cover_depth:
        radius = min(shape.cover + 1, shape.rear.circle - shape.post)
        lo, hi = sorted((plate_face - sign * cover_depth, plate_face + sign))
        steps.append(cut(cyl(axis, u, v, radius, lo, hi, "end cover clearance", **options)))
    posts = holes(
        motor,
        joint,
        "rear",
        u,
        v,
        shape.post,
        plate_face - sign,
        seat,
        f"{motor} mounting post",
        **options,
    )
    return [*steps, posts, screw_holes]


def output(motor, joint, u, v, face, thickness, relief=None, head=""):
    """Bolt and dowel holes for an output flange face at `face`, in a part this thick.

    The relief keeps the part off the motor's fixed ring: a radius, None for the whole motor, or False for no relief.
    """
    shape = MOTORS[motor]
    axis, sign = output_direction(joint)
    before = face - sign
    steps = []
    if relief is not False:
        lo, hi = sorted((before, face + sign))
        radius = relief or shape.diameter / 2 + 1
        steps.append(cut(cyl(axis, u, v, radius, lo, hi, "1 mm running clearance")))
        lo, hi = sorted((face, face + sign * 1.5))
        steps.append(cyl(axis, u, v, shape.flange, lo, hi, f"{motor} output pad"))

    thread = shape.out.thread
    through = face + sign * (thickness + 1)
    label = f"{motor} output flange, M{thread} clear{head}"
    steps.append(cut(holes(motor, joint, "out", u, v, thread / 2 + 0.25, before, through, label)))
    if motor in WITH_OUTPUT_DOWELS:
        dowel = shape.pin.diameter
        depth = face + sign * 3.2
        label = f"D{dowel} dowel, 3.2 deep"
        steps.append(cut(holes(motor, joint, "pin", u, v, dowel / 2 + 0.05, before, depth, label)))
    return steps


# ───────────────────────── BELTS ─────────────────────────
BELT_PITCH = 5
PITCH_LINE = 0.57  # of the belt, above the pulley's teeth


def pitch_radius(teeth):
    return teeth * BELT_PITCH / (2 * math.pi)


def pulley(axis, u, v, teeth, lo, hi, label):
    """GT-style 5 mm pitch tooth form (visual; buy or hob the real profile)."""
    tip, root = pitch_radius(teeth) - PITCH_LINE, pitch_radius(teeth) - 2.5
    tooth = ((0.02, tip), (0.30, tip), (0.40, root), (0.62, root), (0.72, tip))
    points = []
    for i in range(teeth):
        start, step = 2 * math.pi * i / teeth, 2 * math.pi / teeth
        for share, radius in tooth:
            angle = start + share * step
            points.append((u + radius * math.cos(angle), v + radius * math.sin(angle)))
    return poly(axis, points, lo, hi, label)


def belt(axis, a, b, lo, hi, label):
    """a, b are (u, v, teeth) of the two pulleys."""

    def circles(offset):
        return [(u, v, pitch_radius(teeth) + offset) for u, v, teeth in (a, b)]

    return [
        plate(axis, circles(1.1), lo, hi, label),
        cut(
            plate(
                axis,
                circles(-PITCH_LINE),
                lo - 1,
                hi + 1,
                "belt inside line (pitch line - 0.57)",
            )
        ),
    ]


ALL_PARTS = []


def part(*args, **options):
    """Add a part to the robot. Takes what dsl.Part takes."""
    ALL_PARTS.append(Part(*args, **options))


def grown(circles, by):
    """An outline of (u, v, radius) circles, moved outward."""
    return [(u, v, r + by) for u, v, r in circles]


# ───────────────────────── SHOULDER ─────────────────────────
sweep = math.radians(SHOULDER_SWEEP)
COS_SWEEP, SIN_SWEEP = math.cos(sweep), math.sin(sweep)
# Centre of the left J1 motor's rear face, and the two ends of the beam's face there.
J1_REAR = (SHOULDER[0] - 148 * SIN_SWEEP, SHOULDER[1] - 148 * COS_SWEEP)
REAR_CORNER = (J1_REAR[0] - 60 * COS_SWEEP, J1_REAR[1] + 60 * SIN_SWEEP)
FRONT_CORNER = (J1_REAR[0] + 60 * COS_SWEEP, J1_REAR[1] - 60 * SIN_SWEEP)


def mirrored_outline(*left_side):
    """An outline symmetric about y = 0, from the points of its left side."""
    return [*left_side, *((x, -y) for x, y in reversed(left_side))]


beam_outline = mirrored_outline((-2, REAR_CORNER[1]), REAR_CORNER, FRONT_CORNER)
beam_hollow = mirrored_outline((6, REAR_CORNER[1] - 12), (FRONT_CORNER[0] - 8, FRONT_CORNER[1] - 7))
beam = [
    poly("z", beam_outline, -62, 62, "beam body, side faces swept 20 deg"),
    cut(poly("z", beam_hollow, -54, 54, "hollow core")),
    cut(box((-10, 12), (-60, 60), (-40, 40), "rear window (belt and wiring)")),
    cut(box((95, 130), (-38, 38), (-38, 38), "front window")),
    cut(cyl("z", 66, 0, 20, 50, 70, "neck wiring port")),
    cut(cyl("z", 66, 0, 2.1, 50, 70, "neck post, M5 tapped", n=6, bc=32)),
    cut(cyl("z", 60, 0, 24, -70, -50, "bottom lightening port")),
]
for side, joint in ((1, "j1"), (-1, "j1_right")):
    x, y = J1_REAR
    swept = ("z", -SHOULDER_SWEEP * side, (x, side * y, 0))
    port = (y - 22, y + 10) if side > 0 else (-y - 10, -y + 22)
    beam += [
        *mount("RS04", joint, x, 0, side * (y + 56), 21, turn=swept),
        cut(
            holes(
                "RS04",
                joint,
                "rear",
                x,
                0,
                4.2,
                side * (y - 24),
                side * (y - 7),
                "M4 head spot-face, leaves 7",
                turn=swept,
            )
        ),
        cut(cyl("y", x, 0, 28, *port, "J1 wiring port", turn=swept)),
        cut(cyl("x", side * 70, 0, 3.3, -5, 12, "carriage bolt, M6 clear", n=2, bc=48, a0=90)),
    ]
part(
    "SH-01",
    "Shoulder beam",
    "AL6061",
    "carriage",
    beam,
    color="dark",
    sec="z",
    note="Both J1 faces are swept 20 deg forward. Lift both arms and the neck.",
)

part(
    "SH-02",
    "Shoulder yoke (J1-J2)",
    "AL7075",
    "arm1",
    [
        plate(
            "y",
            [(0, 0, 52), (-80, 58, 8), (-80, -58, 8), (-10, 58, 8), (-10, -58, 8)],
            -92,
            -84,
            "J1 flange plate",
        ),
        plate(
            "x",
            [(0, 0, 60), (-84, 58, 8), (-84, -58, 8), (0, 58, 8), (0, -58, 8)],
            -88,
            -80,
            "J2 motor plate",
        ),
        poly("z", [(-82, -86), (-16, -86), (-82, 4)], 61.5, 66, "upper rib"),
        poly(
            "z",
            [(-82, -86), (-58, -86), (-82, -8)],
            -66,
            -61.5,
            "lower rib, kept clear of the J3 shelf swing",
        ),
        *output("RS04", "j1", 0, 0, -92, 8),
        cut(cyl("y", 0, 0, 11, -95, -80, "wiring bore")),
        *mount("RS04", "j2", 0, 0, -24, 8),
        cut(cyl("x", 0, 0, 30, -92, -76, "wiring and lightening bore")),
        cut(cyl("y", -56, 0, 14, -95, -80, "lightening hole")),
    ],
    color="alu",
    sec="z",
    note="Handed: right side is a mirror.",
)

part(
    "SH-03",
    "Upper-arm root (J2-J3)",
    "AL7075",
    "arm2",
    [
        plate("x", [(0, 0, 46), (44, -66, 6), (-44, -66, 6)], -24, -14, "J2 flange plate"),
        plate("z", [(0, 0, 55), (-18, 44, 6), (-18, -44, 6)], -72, -64, "J3 motor shelf"),
        poly("y", [(-18, -68), (20, -68), (-18, -8)], 34, 40, "left gusset"),
        poly("y", [(-18, -68), (20, -68), (-18, -8)], -40, -34, "right gusset"),
        *output("RS04", "j2", 0, 0, -24, 10),
        cut(cyl("x", 0, 0, 11, -27, -10, "wiring bore")),
        *mount("RS03", "j3", 0, 0, -128, 8),
        cut(cyl("z", 0, 0, 28, -75, -60, "wiring and lightening bore")),
    ],
    color="alu",
    note="Symmetric about y = 0: same part both sides.",
)

# ───────────────────────── UPPER ARM ─────────────────────────
ELBOW_MOTOR_Z = -189  # elbow motor axis
part(
    "UA-01",
    "Upper-arm base",
    "AL7075",
    "arm3",
    [
        plate(
            "z",
            [(0, 0, 32), (28, -26, 6), (-28, -26, 6), (28, 41, 6), (-28, 41, 6)],
            -143,
            -128,
            "base block",
        ),
        cut(box((-20, 20), (22, 40), (-150, -120), "lightening pocket")),
        *output("RS03", "j3", 0, 0, -128, 15),
        cut(holes("RS03", "j3", "out", 0, 0, 3.75, -150, -138, "M4 head counterbore")),
        cut(cyl("z", 0, 0, 9, -150, -120, "wiring bore")),
        cut(cyl("y", 24, -135.5, 2.1, -40, -18, "plate bolt, M5 tapped 12 deep")),
        cut(cyl("y", -24, -135.5, 2.1, -40, -18, "plate bolt, M5 tapped 12 deep")),
        cut(cyl("y", 24, -135.5, 2.1, 41.5, 60, "plate bolt, M5 tapped")),
        cut(cyl("y", -24, -135.5, 2.1, 41.5, 60, "plate bolt, M5 tapped")),
    ],
    color="dark",
    sec="x",
    note="Handed.",
)

upper_arm_outline = [
    (28, -135, 7),
    (-28, -135, 7),
    (0, ELBOW_MOTOR_Z, 46),
    (-36, -240, 9),
    (0, -UPPER_ARM, 27),
]


def upper_arm_plate(lo, hi, carries_motor):
    """One side of the upper arm: the motor side, or the belt side."""
    before, after = lo - 1, hi + 1
    steps = [
        plate("y", upper_arm_outline, lo, hi, "side plate"),
        cut(cyl("y", 0, -UPPER_ARM, 18.5, before, after, "6805 bearing bore, D37 H7")),
    ]
    if carries_motor:
        steps += mount("RS06", "j4", 0, ELBOW_MOTOR_Z, 17, 7)
        steps.append(cut(cyl("y", 0, ELBOW_MOTOR_Z, 30, before, after, "lightening bore")))
    else:
        steps += [
            cut(cyl("y", 0, ELBOW_MOTOR_Z, 12, before, after, "6802 bearing bore, D24 H7")),
            cut(
                cyl("y", 0, ELBOW_MOTOR_Z, 8, before, after, "lightening holes", n=6, bc=30, a0=11)
            ),
        ]
    return steps + [
        cut(cyl("y", 24, -135.5, 2.75, before, after, "base bolt, M5 clear")),
        cut(cyl("y", -24, -135.5, 2.75, before, after, "base bolt, M5 clear")),
        cut(cyl("y", -36, -240, 2.75, before, after, "tie-rod bolt, M5 clear")),
        cut(cyl("y", 6, -262, 9, before, after, "lightening hole")),
    ]


part(
    "UA-02",
    "Upper-arm motor plate",
    "AL7075",
    "arm3",
    upper_arm_plate(-39, -32, carries_motor=True),
    note="Handed.",
    sec_at=-35.5,
)
part(
    "UA-03",
    "Upper-arm belt plate",
    "AL7075",
    "arm3",
    upper_arm_plate(47, 54, carries_motor=False),
    note="Handed.",
)
part(
    "UA-04",
    "Elbow drive pulley 24T",
    "AL7075",
    "arm3",
    [
        cyl("y", 0, ELBOW_MOTOR_Z, 20, 17, 19.5, "mounting flange"),
        pulley("y", 0, ELBOW_MOTOR_Z, 24, 19.5, 45.5, "24T 5MGT teeth, PD 38.20"),
        cyl("y", 0, ELBOW_MOTOR_Z, 20.5, 45.5, 46.5, "belt flange"),
        cyl("y", 0, ELBOW_MOTOR_Z, 7.5, 46.5, 54, "outboard journal D15"),
        *output("RS06", "j4", 0, ELBOW_MOTOR_Z, 17, 30, relief=False),
        cut(holes("RS06", "j4", "out", 0, ELBOW_MOTOR_Z, 3.6, 21.5, 48, "bolt-head counterbore")),
    ],
    color="steel",
    sec="x",
    note="Outboard bearing 6802 carries belt side load, not the motor.",
)
part(
    "UA-05",
    "Elbow driven pulley 48T",
    "AL7075",
    "arm4",
    [
        pulley("y", 0, 0, 48, 19.5, 45.5, "48T 5MGT teeth, PD 76.39"),
        cyl("y", 0, 0, 40, 17.5, 19.5, "belt flange"),
        cut(cyl("y", 0, 0, 12.55, 15, 50, "shaft bore D25 H7")),
        cut(cyl("y", 0, 0, 2.75, 15, 50, "hub bolt, M5 clear", n=6, bc=20)),
        cut(cyl("y", 0, 0, 4.8, 24, 50, "bolt-head counterbore", n=6, bc=20)),
        cut(cyl("y", 0, 0, 4, 15, 50, "lightening holes", n=6, bc=29.5, a0=30)),
    ],
    color="steel",
    sec="x",
)
part(
    "UA-06",
    "Tie rod, upper arm",
    "AL6061",
    "arm3",
    [
        cyl("y", 0, 0, 5, -32, 47, "rod D10"),
        cut(cyl("y", 0, 0, 2.1, -33, -20, "M5 tapped 12 deep")),
        cut(cyl("y", 0, 0, 2.1, 35, 48, "M5 tapped 12 deep")),
    ],
    loc=(-36, 0, -240),
    make="turned",
    sec="x",
)
part(
    "UA-07",
    "Upper-arm rear guard",
    "PA12-CF",
    "arm3",
    [
        plate("y", grown(upper_arm_outline, 2.6), -31.5, 46.5, "outer skin"),
        cut(plate("y", grown(upper_arm_outline, 0.3), -40, 60, "inner line")),
        cut(box((-80, 80), (-60, 80), (-131, -90), "open top")),
        cut(box((-8, 80), (-60, 80), (-400, -90), "open front for elbow folding")),
        cut(box((-80, 80), (-60, 80), (-400, -276), "elbow folding clearance, bottom")),
    ],
    color="shell",
    make="MJF print",
    sec="y",
    sec_at=8,
    note="Handed. Closes the belt pinch point.",
)

# ───────────────────────── ELBOW + FOREARM ─────────────────────────
part(
    "FA-01",
    "Elbow hub (J4-J5)",
    "AL7075",
    "arm4",
    [
        cyl("y", 0, 0, 12.5, -39, 54, "elbow shaft D25 h6"),
        cyl("y", 0, 0, 27, -30, 17.5, "hub barrel"),
        box((-20, 20), (-30, 17.5), (-60, 0), "neck"),
        plate("z", [(0, 0, 40)], -66, -58, "J5 motor flange"),
        cut(cyl("y", 0, 0, 7, -45, 60, "through bore")),
        cut(cyl("y", 0, 0, 2.1, 4, 20, "pulley bolt, M5 tapped 13 deep", n=6, bc=20)),
        *mount("RS02", "j5", 0, 0, -111.5, 8),
        cut(box((-12, 12), (-22, 10), (-52, -30), "neck pocket")),
        cut(cyl("z", 0, -6, 8, -70, -45, "wiring bore")),
    ],
    color="dark",
    sec="x",
    note="Handed. Shaft is integral; runs in two 6805 bearings.",
)
part(
    "FA-02",
    "Forearm base",
    "AL7075",
    "arm5",
    [
        plate(
            "z",
            [(0, 0, 32), (24, -43, 6), (-24, -43, 6), (24, 59, 6), (-24, 59, 6)],
            -119.5,
            -111.5,
            "base plate",
        ),
        *output("RS02", "j5", 0, 0, -111.5, 8),
        cut(
            holes(
                "RS02", "j5", "out", 0, 0, 3.75, -125, -116.3, "M4 low-head counterbore, 3.2 deep"
            )
        ),
        cut(cyl("z", 0, 0, 7, -125, -105, "wiring bore")),
        cut(cyl("z", 0, 42, 10, -125, -105, "lightening hole")),
        *[
            cut(cyl("y", x, -115.5, 1.65, a, b, "plate bolt, M4 tapped 12 deep"))
            for x in (20, -20)
            for a, b in ((-55, -37), (53, 70))
        ],
    ],
    color="dark",
    sec="x",
    note="Handed.",
)
WRIST_MOTOR_Z = -160  # wrist motor axis
forearm_outline = [
    (24, -117, 6),
    (-24, -117, 6),
    (0, WRIST_MOTOR_Z, 41),
    (33, -208, 7),
    (-33, -208, 7),
    (0, -FOREARM, 18.5),
]


def forearm_plate(lo, hi, carries_motor):
    """One side of the forearm: the motor side, or the belt side."""
    before, after = lo - 1, hi + 1
    steps = [
        plate("y", forearm_outline, lo, hi, "side plate"),
        cut(cyl("y", 0, -FOREARM, 16, before, after, "6804 bearing bore, D32 H7")),
    ]
    if carries_motor:
        steps += mount("RS02", "j6", 0, WRIST_MOTOR_Z, -3.5, 7)
        steps.append(cut(cyl("y", 0, WRIST_MOTOR_Z, 26, before, after, "lightening bore")))
    else:
        steps += [
            cut(cyl("y", 0, WRIST_MOTOR_Z, 12, before, after, "6802 bearing bore, D24 H7")),
            cut(cyl("y", 0, WRIST_MOTOR_Z, 7, before, after, "lightening holes", n=6, bc=26)),
        ]
    return steps + [
        *[cut(cyl("y", x, -115.5, 2.25, before, after, "base bolt, M4 clear")) for x in (20, -20)],
        *[cut(cyl("y", x, -208, 2.75, before, after, "tie-rod bolt, M5 clear")) for x in (33, -33)],
        cut(cyl("y", 0, -226, 12, before, after, "lightening hole")),
    ]


part(
    "FA-03",
    "Forearm motor plate",
    "AL7075",
    "arm5",
    forearm_plate(-56, -49, carries_motor=True),
    note="Symmetric outline; one part number both sides.",
    sec_at=-52.5,
)
part(
    "FA-04",
    "Forearm belt plate",
    "AL7075",
    "arm5",
    forearm_plate(65, 72, carries_motor=False),
    note="One part number both sides.",
)
part(
    "FA-05",
    "Wrist drive pulley shaft 32T",
    "AL7075",
    "arm5",
    [
        cyl("y", 0, 0, 20, -3.5, 2.5, "mounting flange"),
        cyl("y", 0, 0, 8, 2.5, 47, "shaft D16"),
        cyl("y", 0, 0, 27, 46.5, 48, "belt flange"),
        pulley("y", 0, 0, 32, 48, 64, "32T 5MGT teeth, PD 50.93"),
        cyl("y", 0, 0, 7.5, 64, 72, "outboard journal D15"),
        *output("RS02", "j6", 0, 0, -3.5, 6),
        cut(cyl("y", 0, 0, 5, -5, 60, "lightening bore")),
        cut(holes("RS02", "j6", "out", 0, 0, 2.2, 46, 65, "hex key access")),
    ],
    loc=(0, 0, WRIST_MOTOR_Z),
    color="steel",
    make="turned + hobbed",
    sec="x",
    note="Drop the six M4 screws in beside the shaft; the key reaches them through the pulley.",
)
part(
    "FA-06",
    "Tie rod, forearm",
    "AL6061",
    "arm5",
    [
        cyl("y", 0, 0, 5, -49, 65, "rod D10"),
        cut(cyl("y", 0, 0, 2.1, -50, -37, "M5 tapped 12 deep")),
        cut(cyl("y", 0, 0, 2.1, 53, 66, "M5 tapped 12 deep")),
    ],
    loc=(33, 0, -208),
    more=[("arm5", (-33, 0, -208), (0, 0, 0))],
    make="turned",
    sec="x",
)
part(
    "FA-07",
    "Forearm rear guard",
    "PA12-CF",
    "arm5",
    [
        plate("y", grown(forearm_outline, 2.6), -48.5, 64.5, "outer skin"),
        cut(plate("y", grown(forearm_outline, 0.3), -60, 80, "inner line")),
        cut(box((-80, 80), (-80, 90), (-122, -90), "open top")),
        cut(box((-12, 80), (-80, 90), (-400, -90), "open front for wrist and camera")),
        cut(box((-80, 80), (-80, 90), (-400, -214), "wrist folding clearance")),
    ],
    color="shell",
    make="MJF print",
    sec="y",
    sec_at=8,
    note="Handed.",
)

# ───────────────────────── WRIST ─────────────────────────
part(
    "WR-01",
    "Wrist cradle (J6-J7)",
    "AL7075",
    "arm6",
    [
        plate(
            "x",
            [(0, 0, 40), (41, 7, 6), (41, -7, 6), (-41, 7, 6), (-41, -7, 6)],
            -30.75,
            -22.75,
            "J7 motor plate",
        ),
        box((-30.75, 14), (41, 47), (-13, 13), "belt-side arm"),
        box((-30.75, 14), (-47, -41), (-13, 13), "motor-side arm"),
        cyl("y", 0, 0, 19, 41, 48, "pulley pad"),
        cyl("y", 0, 0, 14, -48, -41, "bearing shoulder"),
        cyl("y", 0, 0, 10, 47, 72, "belt-side trunnion D20 h6"),
        cyl("y", 0, 0, 10, -56, -47, "motor-side trunnion D20 h6"),
        *mount("RS02", "j7", 0, 0, 22.75, 8),
        cut(cyl("x", 0, 0, 24, -33, -20, "wiring and lightening bore")),
        cut(cyl("y", 0, 0, 5.5, -60, -40, "wiring bore")),
        cut(cyl("y", 0, 0, 5.5, 40, 75, "wiring bore")),
        cut(cyl("y", 0, 0, 1.65, 40, 55, "pulley bolt, M4 tapped", n=4, bc=15, a0=45)),
    ],
    color="dark",
    sec="z",
    note="Handed.",
)
part(
    "WR-02",
    "Wrist yaw bracket (J7-gripper)",
    "AL7075",
    "arm7",
    [
        plate("x", [(0, 0, 26), (18, -56, 4), (-18, -56, 4)], 22.75, 30.75, "J7 flange plate"),
        plate(
            "z",
            [(26.75, 17, 4), (26.75, -17, 4), (-27, 17, 4), (-27, -17, 4), (0, 0, 24)],
            -60,
            -52,
            "gripper motor shelf",
        ),
        poly("y", [(24, -54), (-8, -54), (24, -42.5)], 7, 12, "left gusset"),
        poly("y", [(24, -54), (-8, -54), (24, -42.5)], -12, -7, "right gusset"),
        *output("RS02", "j7", 0, 0, 22.75, 8),
        cut(cyl("x", 0, 0, 6, 20, 33, "wiring bore")),
        *mount("RS05", "grip", 0, 0, -104, 8),
        cut(cyl("z", 0, 0, 9, -63, -50, "wiring bore")),
        *[
            cut(cyl("z", x, y, 1.65, -63, -52, "palm post, M4 tapped"))
            for x in (27, -27)
            for y in (17, -17)
        ],
        *[cut(cyl("x", y, -34, 1.65, 20, 33, "camera bracket, M4 tapped")) for y in (12, -12)],
    ],
    color="alu",
    sec="y",
    note="Symmetric: same part both sides.",
)
part(
    "WR-03",
    "Wrist driven pulley 32T",
    "AL7075",
    "arm6",
    [
        pulley("y", 0, 0, 32, 48, 64, "32T 5MGT teeth, PD 50.93"),
        cut(cyl("y", 0, 0, 10.05, 40, 70, "trunnion bore D20 H7")),
        cut(cyl("y", 0, 0, 2.25, 40, 70, "cradle bolt, M4 clear", n=4, bc=15, a0=45)),
        cut(cyl("y", 0, 0, 3.8, 54, 70, "bolt-head counterbore", n=4, bc=15, a0=45)),
    ],
    color="steel",
    sec="x",
)

# ───────────────────────── GRIPPER ─────────────────────────
part(
    "GR-01",
    "Palm plate",
    "AL7075",
    "arm7",
    [
        plate("z", [(34, 78, 4), (34, -78, 4), (-34, 78, 4), (-34, -78, 4)], -112, -104, "palm"),
        cut(cyl("z", 0, 0, 18, -120, -100, "pinion flange clearance bore")),
        *[
            cut(cyl("z", x, y, 2.25, -120, -100, "palm post, M4 clear, low head"))
            for x in (27, -27)
            for y in (17, -17)
        ],
        *[
            cut(
                cyl(
                    "z",
                    x,
                    y,
                    3.75,
                    -120,
                    -108.8,
                    "M4 low-head counterbore, 3.2 deep, under the rail",
                )
            )
            for x in (27, -27)
            for y in (17, -17)
        ],
        *[
            cut(cyl("z", x, y, 1.25, -120, -100, "MGN9 rail screw, M3 tapped, 20 pitch"))
            for x in (26, -26)
            for y in range(-70, 71, 20)
        ],
        *[
            cut(box((-14, 14), sorted((s * 36, s * 72)), (-120, -100), "lightening window"))
            for s in (1, -1)
        ],
    ],
    color="dark",
    sec="x",
)
part(
    "GR-02",
    "Palm post",
    "AL6061",
    "arm7",
    [
        cyl("z", 0, 0, 4, -104, -60, "post D8"),
        cyl("z", 0, 0, 1.6, -60, -52.5, "stud, M4 male thread, drawn at root size"),
        cut(cyl("z", 0, 0, 1.65, -105, -92, "M4 tapped")),
    ],
    loc=(27, 17, 0),
    more=[("arm7", (x, y, 0), (0, 0, 0)) for x, y in ((-27, 17), (27, -17), (-27, -17))],
    make="turned",
    sec="y",
)
PINION_TEETH = 20
# One tooth of the pinion: (share of a tooth pitch from its middle, radius).
PINION_TOOTH = ((-0.27, 8.8), (-0.20, 9.5), (-0.11, 10.9), (0.11, 10.9), (0.20, 9.5), (0.27, 8.8))
pinion_outline = []
for i in range(PINION_TEETH):
    for share, radius in PINION_TOOTH:
        angle = 2 * math.pi * (i + share) / PINION_TEETH
        pinion_outline.append((radius * math.cos(angle), radius * math.sin(angle)))
part(
    "GR-03",
    "Gripper pinion m1 20T",
    "STEEL",
    "arm7",
    [
        poly("z", pinion_outline, -122, -113, "20T module-1 teeth, PD 20, 20 deg pressure angle"),
        cyl("z", 0, 0, 11, -113, -109, "hub"),
        cut(cyl("z", 0, 0, 1.75, -123, -108, "flange screw, M3 clear", n=3, bc=5)),
        cut(cyl("z", 0, 0, 2.9, -123, -117, "M3 head counterbore", n=3, bc=5)),
        cut(cyl("z", 0, 0, 1.55, -114, -108, "D3 dowel, 5 deep", n=3, bc=5, a0=60)),
    ],
    color="steel",
    make="hobbed",
    sec="y",
    note="Three D3 x 8 dowels carry the torque; the screws only clamp.",
)
part(
    "GR-09",
    "Pinion flange",
    "STEEL",
    "arm7",
    [
        cyl("z", 0, 0, 17, -109, -104, "flange D34"),
        *output("RS05", "grip", 0, 0, -104, 5, relief=False, head=", countersunk"),
        cut(
            holes(
                "RS05",
                "grip",
                "out",
                0,
                0,
                4,
                -110,
                -106.7,
                "M4 countersink D8, drawn as a 2.3 deep counterbore",
            )
        ),
        cut(cyl("z", 0, 0, 1.25, -110, -103, "pinion screw, M3 tapped through", n=3, bc=5)),
        cut(cyl("z", 0, 0, 1.55, -110, -103, "D3 dowel, through", n=3, bc=5, a0=60)),
    ],
    color="steel",
    make="turned",
    sec="y",
    note="Goes on the motor first: six M4 x 8 countersunk screws, never longer, or they reach the motor's inner cover.",
)
# The rack runs along y from -53 to 33. Its back is at x = 15.5 and the tooth gaps are cut from x = 11.3 to 9.1.
rack_outline = [(15.5, -53), (15.5, 33), (11.3, 33)]
for i in range(27, -17, -1):  # teeth interleave with the pinion at y = 0
    y = (i + 0.5) * math.pi
    if -52.5 < y - 1.2 and y + 1.2 < 32.5:
        rack_outline += [(11.3, y + 1.15), (9.1, y + 0.42), (9.1, y - 0.42), (11.3, y - 1.15)]
rack_outline.append((11.3, -53))
part(
    "GR-04",
    "Gripper rack m1",
    "STEEL",
    "jawL",
    [
        poly("z", rack_outline, -121, -114, "module-1 rack, pitch 3.1416, pitch line x = 10"),
        box((11.3, 15.5), (3, 31), (-122, -121), "carrier pad"),
        *[cut(cyl("z", 13.4, y, 0.8, -123, -115, "carrier screw, M2 tapped")) for y in (8, 26)],
    ],
    more=[("jawR", (0, 0, 0), (0, 0, 180))],
    color="steel",
    sec="x",
    sec_at=13.4,
)
part(
    "GR-05",
    "Jaw carrier",
    "AL7075",
    "jawL",
    [
        plate(
            "z", [(33, 5, 4), (33, 29, 4), (-33, 5, 4), (-33, 29, 4)], -129, -122, "carrier plate"
        ),
        *[
            cut(cyl("z", sx * 26 + dx, 17 + dy, 1.7, -135, -115, "MGN9C block screw, M3 clear"))
            for sx in (1, -1)
            for dx in (7.5, -7.5)
            for dy in (5, -5)
        ],
        *[cut(cyl("z", x, 23, 1.65, -135, -115, "finger bolt, M4 tapped")) for x in (9, -9)],
        *[cut(cyl("z", 13.4, y, 1.1, -135, -115, "rack screw, M2 clear")) for y in (8, 26)],
        *[
            cut(cyl("z", 13.4, y, 2.1, -135, -126.8, "M2 head counterbore, 2.2 deep"))
            for y in (8, 26)
        ],
    ],
    more=[("jawR", (0, 0, 0), (0, 0, 180))],
    color="alu",
    sec="y",
    sec_at=17,
)
part(
    "GR-06",
    "Finger",
    "AL7075",
    "jawL",
    [
        box((-14, 14), (4, 31), (-135, -129), "finger foot"),
        box((-12, 12), (6, 14), (-178, -135), "finger blade"),
        poly("x", [(13, -134), (28, -134), (13, -164)], -4, 4, "rear gusset"),
        *[cut(cyl("z", x, 23, 2.25, -140, -125, "carrier bolt, M4 clear")) for x in (9, -9)],
        *[cut(cyl("y", 0, z, 1.25, 0, 20, "pad screw, M3 tapped")) for z in (-146, -170)],
    ],
    more=[("jawR", (0, 0, 0), (0, 0, 180))],
    color="dark",
    sec="x",
)
part(
    "GR-07",
    "Fingertip pad",
    "TPU",
    "jawL",
    [
        box((-12, 12), (0.05, 6), (-178, -138), "pad, Shore 85A"),
        *[
            cut(box((-13, 13), (-0.5, 1.2), (z, z + 1.2), "grip groove"))
            for z in range(-175, -140, 5)
        ],
        *[cut(cyl("y", 0, z, 1.75, -1, 8, "pad screw, M3 clear, low head")) for z in (-146, -170)],
        *[cut(cyl("y", 0, z, 3.2, -1, 3.2, "M3 low-head recess")) for z in (-146, -170)],
    ],
    more=[("jawR", (0, 0, 0), (0, 0, 180))],
    color="rubber",
    make="print/mould",
    sec="x",
)
CAMERA_TILT = ("y", 25, (60, 0, -72))
part(
    "GR-08",
    "Wrist camera bracket",
    "AL6061",
    "arm7",
    [
        box((30.75, 33.75), (-17, 17), (-54, -26), "mounting plate"),
        box((30.75, 47), (-17, 17), (-52, -49), "bridge"),
        box((39, 81), (-21, 21), (-60, -57), "camera plate", turn=CAMERA_TILT),
        *[cut(cyl("x", y, -34, 2.25, 25, 40, "M4 clear")) for y in (12, -12)],
        cut(box((52, 68), (-8, 8), (-65, -50), "cable window", turn=CAMERA_TILT)),
    ],
    color="dark",
    make="bent sheet",
    sec="y",
    note="Camera plate tilted 25 deg so the optical axis meets the fingertips.",
)

# ───────────────────────── HEAD ─────────────────────────
part(
    "HD-01",
    "Neck post",
    "AL6061",
    "carriage",
    [
        cyl("z", 0, 0, 38, 62, 68, "base flange"),
        cyl("z", 0, 0, 26, 68, 216, "tube D52"),
        cyl("z", 0, 0, 27, 216, 222, "top flange"),
        cut(cyl("z", 0, 0, 22.5, 60, 216, "tube bore D45")),
        cut(cyl("z", 0, 0, 8, 210, 225, "wiring bore")),
        cut(cyl("z", 0, 0, 2.75, 60, 70, "beam bolt, M5 clear", n=6, bc=32)),
        *mount("RS05", "pan", 0, 0, 266, 6),
    ],
    loc=(66, 0, 0),
    color="alu",
    make="turned",
    sec="y",
)
part(
    "HD-02",
    "Pan yoke",
    "AL6061",
    "pan",
    [
        plate("z", [(0, 0, 20), (0, -21, 6), (14, -21, 6), (-14, -21, 6)], 266, 271, "pan flange"),
        plate("y", [(-16, 270, 4), (16, 270, 4), (48, 297, 24)], -27, -22, "tilt motor plate"),
        *output("RS05", "pan", 0, 0, 266, 5),
        cut(cyl("z", 0, 0, 3.5, 260, 275, "wiring bore")),
        *mount("RS05", "tilt", 48, 297, 22, 5),
        cut(cyl("y", 48, 297, 10, -30, -20, "wiring bore")),
    ],
    color="dark",
    sec="x",
)
part(
    "HD-03",
    "Camera carrier",
    "AL6061",
    "tilt",
    [
        plate("y", [(0, 0, 18), (28, 9, 5), (28, -9, 5)], 22, 27, "tilt flange plate"),
        box((29, 33), (-60, 60), (-14, 14), "camera bar"),
        *output("RS05", "tilt", 0, 0, 22, 5),
        cut(cyl("y", 0, 0, 3.5, 20, 30, "wiring bore")),
        *[cut(cyl("x", y, 0, 2.25, 25, 40, "camera screw, M4 clear")) for y in (-47.5, 47.5)],
        cut(box((25, 40), (-30, 18), (-8, 8), "cable window")),
    ],
    color="dark",
    sec="z",
)

# ───────────────────────── TORSO, WAIST, LIFT ─────────────────────────
FOOT_BOLTS = [(sx * 68, sy * 28) for sx in (1, -1) for sy in (1, -1)] + [
    (28, 68),
    (28, -68),
    (0, 74),
    (0, -74),
]
part(
    "TS-01",
    "Waist turntable",
    "AL7075",
    "torso",
    [
        cyl("z", 0, 0, 50, 264, 273, "RS04 flange"),
        cyl("z", 0, 0, 60, 267, 288, "bearing journal D120 h6"),
        cyl("z", 0, 0, 64, 283, 288, "inner-ring shoulder"),
        cyl("z", 0, 0, 88, 288, 298, "table"),
        cut(cyl("z", 0, 0, 40, 273, 299, "bolt access recess")),
        *output("RS04", "waist", 0, 0, 264, 9),
        cut(cyl("z", 0, 0, 11, 260, 280, "wiring bore")),
        *[
            cut(cyl("z", x, y, 2.55, 285, 300, "column foot bolt, M6 tapped through"))
            for x, y in FOOT_BOLTS
        ],
        cut(cyl("z", 0, 0, 1.25, 260, 277, "inner clamp screw, M3 tapped", n=6, bc=55, a0=30)),
        cut(cyl("z", 56.2, 56.2, 3.5, 285, 300, "driver access to the outer clamp screws")),
    ],
    color="steel",
    make="turned",
    sec="y",
)
part(
    "TS-02",
    "Waist housing",
    "AL6061",
    "base",
    [
        cyl("z", 0, 0, 98, 208, 216, "base flange"),
        cyl("z", 0, 0, 84, 208, 283, "barrel"),
        cut(cyl("z", 0, 0, 66, 224.5, 267, "motor chamber")),
        cut(cyl("z", 0, 0, 59, 200, 216.5, "underside recess, leaves an 8 mm motor floor")),
        cut(cyl("z", 0, 0, 48.5, 210, 230, "motor end cover bore")),
        cut(box((40, 64), (-7, 7), (210, 230), "motor cable slot")),
        *mount("RS04", "waist", 0, 0, 264, 8, post=False),
        cut(cyl("z", 0, 0, 75, 267, 290, "RB12016 seat, D150 H7")),
        cut(cyl("z", 0, 0, 1.25, 273, 285, "outer clamp screw, M3 tapped", n=8, bc=79.5, a0=45)),
        cut(cyl("z", 0, 0, 3.3, 200, 220, "deck bolt, M6 clear", n=8, bc=90)),
        cut(box((-100, -50), (-14, 14), (226, 252), "cooling slot")),
    ],
    color="dark",
    make="turned",
    sec="y",
)
part(
    "TS-13",
    "Waist outer clamp ring",
    "AL6061",
    "base",
    [
        cyl("z", 0, 0, 84, 283, 286, "ring"),
        cut(cyl("z", 0, 0, 70, 280, 290, "bore D140")),
        cut(
            cyl(
                "z",
                0,
                0,
                1.7,
                280,
                290,
                "outer clamp screw, M3 clear, low head",
                n=8,
                bc=79.5,
                a0=45,
            )
        ),
    ],
    color="alu",
    make="turned",
    sec="y",
    note="Fit over the turntable journal before the bearing. Tighten through the access hole, turning the waist 45 deg each time.",
)
part(
    "TS-14",
    "Waist inner clamp ring",
    "STEEL",
    "torso",
    [
        cyl("z", 0, 0, 64, 264.6, 267, "ring"),
        cut(cyl("z", 0, 0, 50.2, 260, 270, "bore D100.4")),
        cut(
            cyl(
                "z",
                0,
                0,
                1.7,
                260,
                270,
                "inner clamp screw, M3 clear, countersunk",
                n=6,
                bc=55,
                a0=30,
            )
        ),
    ],
    color="steel",
    make="turned",
    sec="y",
)
part(
    "TS-03",
    "Column foot",
    "AL6061",
    "torso",
    [
        plate("z", [(0, 0, 88), (-116, 66, 12), (-116, -66, 12)], 298, 310, "foot plate"),
        box((-120, -20), (-70, 70), (310, 390), "column socket"),
        cut(box((-110, -30), (-60, 60), (306, 400), "column pocket, 120 x 80 fit")),
        poly("y", [(-22, 309), (66, 309), (-22, 388)], 44, 52, "left rib"),
        poly("y", [(-22, 309), (66, 309), (-22, 388)], -52, -44, "right rib"),
        *[
            cut(cyl("z", x, y, 3.3, 290, 312, "turntable bolt from above, M6 clear"))
            for x, y in FOOT_BOLTS
        ],
        *[
            cut(cyl("y", x, z, 3.3, -75, 75, "column cross bolt, M6 clear"))
            for x in (-95, -45)
            for z in (330, 370)
        ],
    ],
    color="dark",
    make="welded + machined",
    sec="y",
)
part(
    "TS-04",
    "Lift column",
    "AL6061",
    "torso",
    [
        box((-110, -30), (-60, 60), (310, 1410), "120 x 80 tube"),
        cut(box((-106, -34), (-56, 56), (300, 1420), "tube bore, 4 wall")),
        *[
            cut(cyl("x", y, z, 1.25, -40, -25, "MGN15 rail screw, M3 tapped, 40 pitch"))
            for y in (44, -44)
            for z in range(625, 1346, 40)
        ],
        *[
            cut(cyl("y", x, z, 3.3, -75, 75, "foot cross bolt, M6 clear"))
            for x in (-95, -45)
            for z in (330, 370)
        ],
        *[
            cut(cyl("x", y, z, 2.1, -40, -25, "lift motor bracket, M5 tapped"))
            for y in (52, -52)
            for z in (445, 515)
        ],
        cut(box((-115, -100), (-25, 25), (420, 540), "rear service window")),
    ],
    color="alu",
    make="extrusion",
    sec="y",
    note="EN 120 x 80 x 4 rectangular tube. Skim the front face flat to 0.1.",
)
part(
    "TS-05",
    "Lift carriage",
    "AL7075",
    "carriage",
    [
        plate(
            "x",
            [(70, 102, 10), (70, -102, 10), (-70, 102, 10), (-70, -102, 10)],
            -14,
            -2,
            "carriage plate",
        ),
        cut(box((-20, 5), (-27, 27), (-90, 90), "belt window")),
        box((-64, -8), (67, 79), (-15, 15), "left spring lug"),
        box((-64, -8), (-79, -67), (-15, 15), "right spring lug"),
        *[
            cut(cyl("x", sy * 44 + dy, sz * 70 + dz, 1.7, -20, 5, "MGN15H block, M3 clear"))
            for sy in (1, -1)
            for sz in (1, -1)
            for dy in (12.5, -12.5)
            for dz in (12.5, -12.5)
        ],
        *[
            cut(cyl("x", sy * 44 + dy, sz * 70 + dz, 3.1, -5.3, 5, "M3 head counterbore, 3.3 deep"))
            for sy in (1, -1)
            for sz in (1, -1)
            for dy in (12.5, -12.5)
            for dz in (12.5, -12.5)
        ],
        *[
            cut(cyl("x", sy * 70, 0, 2.55, -20, 5, "beam bolt, M6 tapped", n=2, bc=48, a0=90))
            for sy in (1, -1)
        ],
        *[
            cut(cyl("y", -50, 0, 2.1, a, b, "spring clamp, M5 tapped"))
            for a, b in ((60, 80), (-80, -60))
        ],
    ],
    color="alu",
    sec="z",
)
part(
    "TS-06",
    "Lift motor bracket",
    "AL6061",
    "torso",
    [
        box((-30, 53), (46, 58), (434, 526), "left cheek"),
        box((-30, 53), (-58, -46), (434, 526), "right cheek"),
        box((45, 53), (-58, 58), (434, 526), "motor plate"),
        *mount("RS06", "lift", 0, 480, -4, 8),
        cut(cyl("x", 0, 480, 28, 40, 60, "wiring and cooling bore")),
        *[
            cut(cyl("x", y, z, 2.75, -35, 60, "column bolt, M5 clear"))
            for y in (52, -52)
            for z in (445, 515)
        ],
        *[
            cut(box((-18, 36), sorted((s * 40, s * 62)), (458, 502), "cheek window"))
            for s in (1, -1)
        ],
    ],
    color="dark",
    sec="z",
)
part(
    "TS-07",
    "Lift drive pulley 24T",
    "AL7075",
    "torso",
    [
        pulley("x", 0, 0, 24, -29.5, -13.5, "24T 5MGT teeth, PD 38.20"),
        cyl("x", 0, 0, 21, -13.5, -12, "belt flange"),
        cyl("x", 0, 0, 16.5, -12, -4, "hub"),
        *output("RS06", "lift", 0, 0, -4, 26, relief=False),
        cut(holes("RS06", "lift", "out", 0, 0, 3.6, -31, -9, "bolt-head counterbore")),
    ],
    loc=(0, 0, 480),
    color="steel",
    sec="y",
)
part(
    "TS-08",
    "Column cap",
    "AL6061",
    "torso",
    [
        box((-114, -6), (-64, 64), (1410, 1418), "cap plate"),
        box((-12, -6), (-24, 24), (1366, 1418), "idler tab"),
        box((-105.5, -34.5), (-55.5, 55.5), (1398, 1412), "tube plug"),
        cut(box((-97, -43), (-47, 47), (1390, 1411), "plug hollow")),
        cut(cyl("x", 0, 1388, 4, -20, 0, "idler shaft bore D8 H7")),
        cut(cyl("z", -70, 0, 15, 1405, 1425, "cable gland")),
    ],
    color="dark",
    sec="y",
)
part(
    "TS-09",
    "Lift idler 24T",
    "AL7075",
    "torso",
    [
        pulley("x", 0, 0, 24, -28.5, -13.5, "24T 5MGT teeth, PD 38.20"),
        cut(cyl("x", 0, 0, 8, -30, -10, "2 x 688ZZ bearing bore D16 H7")),
    ],
    loc=(0, 0, 1388),
    color="steel",
    sec="y",
)
part(
    "TS-10",
    "Idler shaft",
    "STEEL",
    "torso",
    [cyl("x", 0, 0, 4, -34, -4, "D8 h6 shaft")],
    loc=(0, 0, 1388),
    color="steel",
    make="turned",
    sec="y",
    note="Presses 4 mm into the column face and through the cap tab.",
)
part(
    "TS-11",
    "Belt clamp",
    "AL6061",
    "carriage",
    [
        box((-29.5, -3), (10, 27), (-20, 20), "clamp block"),
        cut(box((-35, -13.5), (17.9, 20.5), (-25, 25), "belt slot")),
        *[cut(cyl("y", -8, z, 1.65, 9, 28, "window edge screw, M4")) for z in (-12, 12)],
    ],
    color="dark",
    sec="z",
    note="Clamps the +y strand only.",
)
part(
    "TS-12",
    "Spring cartridge",
    "PA12-CF",
    "torso",
    [
        box((-68, -32), (60, 126), (1336, 1404), "housing"),
        cut(cyl("x", 93, 1370, 29.5, -65, -35, "spool chamber")),
        cut(box((-65, -35), (62.8, 68), (1330, 1370), "strip exit")),
        cut(cyl("x", 93, 1370, 5, -70, -30, "spool pin D10")),
    ],
    more=[("torso", (0, 0, 0), (0, 0, 0), "mirror")],
    color="shell",
    make="MJF print",
    sec="x",
    sec_at=-50,
    note="Holds two stacked 50 N constant-force springs per side: 200 N total lift assist.",
)

# ───────────────────────── BASE ─────────────────────────
POST = [(305, 45), (-305, -45), (0, 305), (0, -305)]      # clear of the lidar and the stop button
Q = [(sx*CASTER, sy*CASTER) for sx in (1, -1) for sy in (1, -1)]
part("BS-01", "Chassis plate", "AL6061", "base", [
    plate("z", [(sx*265, sy*265, 55) for sx in (1, -1) for sy in (1, -1)], 200, 208, "deck, 640 square, R55"),
    *[cut(cyl("z", x, y, 29, 190, 220, "steer stem clearance")) for x, y in Q],
    *[cut(cyl("z", x, y, 2.1, 190, 220, "steer housing, M5 tapped", n=8, bc=57, a0=22.5)) for x, y in Q],
    cut(cyl("z", 0, 0, 59, 190, 220, "waist motor access and wiring port")),
    cut(cyl("z", 0, 0, 2.55, 190, 220, "waist housing, M6 tapped", n=8, bc=90)),
    *[cut(plate("z", [(sx*245, sy*70, 12), (sx*245, sy*110, 12), (sx*290, sy*70, 12), (sx*290, sy*110, 12)], 190, 220, "lightening pocket"))
      for sx in (1, -1) for sy in (1, -1)],
    *[cut(plate("z", [(sx*70, sy*250, 12), (sx*110, sy*250, 12), (sx*70, sy*290, 12), (sx*110, sy*290, 12)], 190, 220, "lightening pocket"))
      for sx in (1, -1) for sy in (1, -1)],
    *[cut(cyl("z", x, y, 2.1, 190, 220, "battery tray, M5 tapped")) for x in (-264, 104) for y in (-40, 40)],
    *[cut(cyl("z", x, y, 2.75, 190, 220, "lid post, M5 clear")) for x, y in POST],
], color="alu", make="waterjet + drill", sec="y")
part("BS-02", "Battery tray", "AL6061", "base", [
    box((-252, 92), (-86, 86), (62, 200), "tray, 3 wall"), cut(box((-249, 89), (-83, 83), (65, 210), "battery bay")),
    box((-276, -251), (-60, 60), (197, 200), "rear flange"), box((91, 116), (-60, 60), (197, 200), "front flange"),
    *[cut(cyl("z", x, y, 2.75, 190, 205, "deck bolt, M5 clear")) for x in (-264, 104) for y in (-40, 40)],
], color="dark", make="sheet, bent + welded", sec="y", note="Sits 80 mm behind centre to offset the arms.")
corner = lambda r: [(sx*265, sy*265, r) for sx in (1, -1) for sy in (1, -1)]
part("BS-03", "Skirt", "ABS", "base", [
    plate("z", corner(60), 40, 292, "outer skin, 650 square, R60"), cut(plate("z", corner(56), 30, 300, "inner line, 4 wall")),
    *[cut(plate("x", [(sy*60, 235, 8), (sy*200, 235, 8), (sy*60, 255, 8), (sy*200, 255, 8)], a, b, "cooling slot"))
      for sy in (1, -1) for a, b in ((-330, -310), (310, 330))],
], color="shell", make="vacuum formed", sec="y")
part("BS-04", "Deck lid", "AL6061", "base", [
    plate("z", corner(60), 292, 296, "lid, 650 square, R60"), cut(cyl("z", 0, 0, 92, 285, 300, "waist opening")),
    *[cut(cyl("z", x, y, 2.75, 285, 300, "post bolt, M5 clear")) for x, y in POST],
], color="shell", make="laser cut", sec="y")
part("BS-05", "Lid post", "AL6061", "base", [
    cyl("z", 0, 0, 8, 208, 292, "post D16"), cut(cyl("z", 0, 0, 2.1, 200, 222, "M5 tapped")), cut(cyl("z", 0, 0, 2.1, 278, 300, "M5 tapped"))],
    loc=(*POST[0], 0), more=[("base", (x, y, 0), (0, 0, 0)) for x, y in POST[1:]], make="turned", sec="y")

# Caster modules: frame origins are on the floor, on the steer axis; the wheel trails towards -x. FM is bolted to the deck, CM steers.
CM = [f"steer{i}" for i in range(4)]; FM = [f"mount{i}" for i in range(4)]; WL = [f"wheel{i}" for i in range(4)]
def cpart(id, name, mat, ops, L=CM, **k): part(id, name, mat, L[0], ops, more=[(l, (0, 0, 0), (0, 0, 0)) for l in L[1:]], **k)
cpart("CM-01", "Caster fork", "AL7075", [
    plate("z", [(0, 0, 30), (-8, -47, 10), (-52, -47, 10)], 158, 168, "crown"),
    plate("y", [(-TRAIL, WHEEL_R, 46), (-8, 160, 8), (-52, 160, 8)], -57, -47, "motor cheek"),
    *mount("RS06", "drive", -TRAIL, WHEEL_R, 2, 10), cut(cyl("y", -TRAIL, WHEEL_R, 28, -60, -45, "wiring and cooling bore")),
    cut(cyl("z", 0, 0, 2.75, 150, 170, "stem bolt from below, M5 clear, low head", n=6, bc=16, a0=30)),
    cut(cyl("z", 0, 0, 4.7, 150, 162, "M5 low-head counterbore, 4 deep", n=6, bc=16, a0=30)),
    cut(cyl("z", 0, 0, 8, 150, 170, "wiring bore")),
], color="dark", sec="x", sec_at=0, note="30 mm trail makes the base truly holonomic.")
cpart("CM-02", "Steer stem", "STEEL", [
    cyl("z", 0, 0, 20, 168, 202, "slip-ring seat D40"),
    cyl("z", 0, 0, 25, 202, 224, "bearing journal D50 h6"), cyl("z", 0, 0, 27.5, 204, 211, "thrust shoulder, carries the wheel load"), cyl("z", 0, 0, 20, 224, 232, "motor flange"),
    cut(cyl("z", 0, 0, 6.5, 160, 224, "wiring bore")),
    cut(cyl("z", 0, 0, 2.1, 160, 182, "fork bolt, M5 tapped", n=6, bc=16, a0=30)),
    cut(cyl("y", 0, 187, 3, 0, 30, "slip-ring lead exit")),
    *output("RS02", "steer", 0, 0, 232, 8), cut(holes("RS02", "steer", "out", 0, 0, 3.75, 160, 226, "M4 head and hex key access from below")),
], color="steel", make="turned", sec="y", note="The slip ring slides on from the bottom end, before the fork.")
cpart("CM-03", "Steer housing", "AL6061", [
    cyl("z", 0, 0, 62, 208, 214, "deck flange"), cyl("z", 0, 0, 48, 208, 277.5, "barrel"),
    cut(cyl("z", 0, 0, 40, 200, 224, "RB5013 seat D80 H7, open below")), cut(cyl("z", 0, 0, 35, 222, 232, "lip bore")),
    cut(cyl("z", 0, 0, 40.5, 229, 280, "motor bore D81")),
    cut(cyl("z", 0, 0, 2.75, 200, 220, "deck bolt, M5 clear", n=8, bc=57, a0=22.5)),
    cut(cyl("z", 0, 0, 1.25, 265, 280, "cap screw, M3 tapped", n=8, bc=44.5, a0=22.5)),
    cut(box((30, 60), (-10, 10), (250, 274), "cable slot")),
], color="dark", make="turned", sec="y", note="Bearing goes in from below, up to the 5 mm lip. The deck and CM-07 trap it.", L=FM)
cpart("CM-07", "Bearing spacer ring", "AL6061", [
    cyl("z", 0, 0, 39.9, 208, 211, "ring"), cut(cyl("z", 0, 0, 33, 200, 215, "bore D66")),
], L=FM, color="alu", make="turned", sec="y")
cpart("CM-04", "Steer motor cap", "AL6061", [
    cyl("z", 0, 0, 48, 277.5, 283.5, "cap"), *mount("RS02", "steer", 0, 0, 232, 6),
    cut(cyl("z", 0, 0, 1.7, 270, 290, "housing screw, M3 clear", n=8, bc=44.5, a0=22.5)),
    cut(cyl("z", 0, 0, 20, 270, 290, "wiring bore")),
], L=FM, color="alu", make="CNC", sec="y")
cpart("CM-05", "Wheel rim", "AL6061", [
    cyl("y", 0, 0, 61, -20, 20, "rim"), cut(cyl("y", 0, 0, 55, -25, 2, "motor side bore")), cut(cyl("y", 0, 0, 55, 10, 25, "outer bore")),
    *output("RS06", "drive", 0, 0, 2, 8, relief=50), cut(cyl("y", 0, 0, 10, 0, 12, "lightening holes", n=6, bc=36)),
], L=WL, color="alu", make="turned", sec="x")
cpart("CM-06", "Tyre", "PU", [
    cyl("y", 0, 0, 75, -20, 20, "tread D150"), cut(cyl("y", 0, 0, 61, -25, 25, "rim bore")),
], L=WL, color="rubber", make="cast PU 90A", sec="x")


# ───────────────────────── BOUGHT-IN ENVELOPES ─────────────────────────
def motor(name, link, loc, joint):
    """Fit a motor. Its first use makes the part, any further one adds a placement."""
    turn = MOTOR_TURN[joint]
    fitted = next((other for other in ALL_PARTS if other.id == name), None)
    if fitted:
        fitted.more.append((link, loc, turn))
        return
    part(
        name,
        f"RobStride {name} actuator",
        "BUY",
        link,
        motor_envelope(name),
        loc=loc,
        rot=turn,
        mass=MOTORS[name].mass,
        color="motor",
        make="buy",
        sec="y",
        note="Origin on the output face, +Z out of the output, +X to the cable side. "
        "Simplified from the maker's STEP file; use that file for the exact shape.",
    )


def motor_envelope(name):
    """The simplified shape of a motor, with its output face at z = 0 and pointing along +z."""
    shape = MOTORS[name]
    ring_inner, ring_outer, ring_depth = shape.ring
    front, seat = -shape.front, -shape.seat
    tap_radius = {3: 1.25, 4: 1.65, 5: 2.1}

    steps = [cyl("z", 0, 0, shape.diameter / 2, seat, front, "body")]
    if ring_depth < shape.front:
        steps.append(cyl("z", 0, 0, ring_outer, front, -ring_depth, "fixed ring"))
    steps += [
        cut(cyl("z", 0, 0, ring_inner, front - 1, 1, "gap around the output")),
        cyl("z", 0, 0, shape.flange, front - 2, 0, "output flange"),
    ]
    if shape.end > shape.seat:
        steps.append(cyl("z", 0, 0, shape.cover, -shape.end, seat, "end cover"))
    for x0, x1, half_width, near, far in shape.cables:
        steps.append(box((x0, x1), (-half_width, half_width), (-far, -near), "cable connector"))

    out, pin, rear = shape.out, shape.pin, shape.rear
    label = f"{name} output flange, M{out.thread} tapped"
    radius = tap_radius[out.thread]
    steps.append(cut(holes(name, None, "out", 0, 0, radius, -out.thread_depth, 1, label)))
    if pin.height > 0:
        label = f"D{pin.diameter} pin, stands {pin.height} proud"
        steps.append(holes(name, None, "pin", 0, 0, pin.diameter / 2, -1, pin.height, label))
    else:
        label = f"D{pin.diameter} dowel hole"
        steps.append(cut(holes(name, None, "pin", 0, 0, pin.diameter / 2, pin.height, 1, label)))
    label = f"{name} body mount, M{rear.thread} tapped"
    bottom = rear.clear_depth + rear.thread_depth - shape.seat
    radius = tap_radius[rear.thread]
    steps.append(cut(holes(name, None, "rear", 0, 0, radius, seat - 1, bottom, label)))
    return steps


motor("RS04", "shoulder", (0, -92, 0), "j1")
motor("RS04", "arm1", (-24, 0, 0), "j2")
motor("RS04", "base", (0, 0, 264), "waist")
motor("RS03", "arm2", (0, 0, -128), "j3")
motor("RS06", "arm3", (0, 17, ELBOW_MOTOR_Z), "j4")
motor("RS06", "torso", (-4, 0, 480), "lift")
for link in CM:
    motor("RS06", link, (-TRAIL, 2, WHEEL_R), "drive")
for link in FM:
    motor("RS02", link, (0, 0, 232), "steer")
motor("RS02", "arm4", (0, 0, -111.5), "j5")
motor("RS02", "arm5", (0, -3.5, WRIST_MOTOR_Z), "j6")
motor("RS02", "arm6", (22.75, 0, 0), "j7")
motor("RS05", "arm7", (0, 0, -104), "grip")
motor("RS05", "carriage", (66, 0, 266), "pan")
motor("RS05", "pan", (48, 22, 297), "tilt")

# Turns a part's +z to the left or to the right.
FACING_LEFT, FACING_RIGHT = (-90, 0, 0), (90, 0, 0)


def buy(id, name, link, ops, mass, color="steel", **options):
    """Add a bought-in part."""
    part(id, name, "BUY", link, ops, mass=mass, color=color, make="buy", **options)


def bearing(id, name, inner, outer, width, mass, link, loc, rot, more):
    """Add a bearing: inner and outer radius, and width."""
    wall = outer - inner
    shape = [
        cyl("z", 0, 0, outer, 0, width, "outer ring"),
        cut(cyl("z", 0, 0, inner, -1, width + 1, "bore")),
        cut(cyl("z", 0, 0, inner + wall * 0.68, width - 0.6, width + 1, "shield line")),
        cyl("z", 0, 0, inner + wall * 0.36, width - 0.6, width, "inner ring"),
        cut(cyl("z", 0, 0, inner, -1, width + 1, "bore")),
    ]
    buy(id, name, link, shape, mass, loc=loc, rot=rot, more=more)


bearing(
    "BR-6805",
    "Bearing 6805-2RS 25x37x7",
    12.5,
    18.5,
    7,
    0.022,
    "arm3",
    (0, -32, -UPPER_ARM),
    FACING_RIGHT,
    [("arm3", (0, 47, -UPPER_ARM), FACING_LEFT)],
)
bearing(
    "BR-6804",
    "Bearing 6804-2RS 20x32x7",
    10,
    16,
    7,
    0.018,
    "arm5",
    (0, -49, -FOREARM),
    FACING_RIGHT,
    [("arm5", (0, 65, -FOREARM), FACING_LEFT)],
)
bearing(
    "BR-6802",
    "Bearing 6802-2RS 15x24x5",
    7.5,
    12,
    5,
    0.007,
    "arm3",
    (0, 48, ELBOW_MOTOR_Z),
    FACING_LEFT,
    [("arm5", (0, 66, WRIST_MOTOR_Z), FACING_LEFT)],
)
bearing(
    "BR-RB5013",
    "Crossed roller RB5013",
    25,
    40,
    13,
    0.27,
    FM[0],
    (0, 0, 211),
    (0, 0, 0),
    [(l, (0, 0, 211), (0, 0, 0)) for l in FM[1:]],
)
bearing(
    "BR-RB12016", "Crossed roller RB12016", 60, 75, 16, 0.72, "base", (0, 0, 267), (0, 0, 0), []
)
buy(
    "BL-425-25",
    "Belt 5MGT-425-25, elbow",
    "arm3",
    belt("y", (0, ELBOW_MOTOR_Z, 24), (0, -UPPER_ARM, 48), 20, 45, "belt outside line"),
    0.035,
    "rubber",
)
buy(
    "BL-400-15",
    "Belt 5MGT-400-15, wrist",
    "arm5",
    belt("y", (0, WRIST_MOTOR_Z, 32), (0, -FOREARM, 32), 48.5, 63.5, "belt outside line"),
    0.020,
    "rubber",
)
buy(
    "BL-LIFT",
    "Belt 5MGT-15 open, lift",
    "torso",
    belt("x", (0, 480, 24), (0, 1388, 24), -29, -14, "belt outside line"),
    0.095,
    "rubber",
    note="Open length 1936 mm: 2 x 908 centres + 120 wrap, ends joined in the belt clamp.",
)
buy(
    "RL-MGN15",
    "Rail MGN15 x 740",
    "torso",
    [box((-30, -20), (-7.5, 7.5), (610, 1350), "rail 15 x 10")],
    0.785,
    "steel",
    loc=(0, 44, 0),
    more=[("torso", (0, -44, 0), (0, 0, 0))],
)
buy(
    "RL-MGN15H",
    "Block MGN15H",
    "carriage",
    [
        box((-26, -14), (-16, 16), (-29.4, 29.4), "block 32 x 58.8 x 12"),
        cut(box((-27, -19.8), (-7.7, 7.7), (-30, 30), "rail slot")),
        *[
            cut(cyl("x", y, z, 1.25, -18, -13, "M3 tapped"))
            for y in (12.5, -12.5)
            for z in (12.5, -12.5)
        ],
    ],
    0.09,
    "dark",
    loc=(0, 44, 70),
    more=[
        ("carriage", (0, sy * 44, sz * 70), (0, 0, 0)) for sy, sz in ((1, -1), (-1, 1), (-1, -1))
    ],
    sec="z",
)
buy(
    "RL-MGN9",
    "Rail MGN9 x 160",
    "arm7",
    [box((-4.5, 4.5), (-80, 80), (-118.5, -112), "rail 9 x 6.5")],
    0.061,
    "steel",
    loc=(26, 0, 0),
    more=[("arm7", (-26, 0, 0), (0, 0, 0))],
    sec="x",
)
buy(
    "RL-MGN9C",
    "Block MGN9C",
    "jawL",
    [
        box((-10, 10), (-14.45, 14.45), (-122, -114.2), "block 20 x 28.9 x 7.8"),
        cut(box((-4.7, 4.7), (-15, 15), (-118.7, -110), "rail slot")),
        *[cut(cyl("z", x, y, 1.25, -123, -119, "M3 tapped")) for x in (7.5, -7.5) for y in (5, -5)],
    ],
    0.016,
    "dark",
    loc=(26, 17, 0),
    more=[
        ("jawL", (-26, 17, 0), (0, 0, 0)),
        ("jawR", (26, -17, 0), (0, 0, 0)),
        ("jawR", (-26, -17, 0), (0, 0, 0)),
    ],
)
buy(
    "SN-D405",
    "Wrist camera RealSense D405",
    "arm7",
    [
        box((39, 81), (-21, 21), (-83.5, -60.5), "body 42 x 42 x 23", turn=CAMERA_TILT),
        cut(cyl("z", 51, 0, 5, -85, -81, "lens", turn=CAMERA_TILT)),
        cut(cyl("z", 69, 0, 5, -85, -81, "lens", turn=CAMERA_TILT)),
    ],
    0.060,
    "motor",
)
buy(
    "SN-D455",
    "Head camera RealSense D455",
    "tilt",
    [
        box((33, 59), (-62, 62), (-14.5, 14.5), "body 124 x 29 x 26"),
        *[cut(cyl("x", y, 0, 5, 57, 60, "lens")) for y in (-47.5, -15, 15, 47.5)],
        *[cut(cyl("x", y, 0, 1.65, 30, 38, "M4 tapped")) for y in (-47.5, 47.5)],
    ],
    0.390,
    "motor",
    sec="z",
)
buy("SN-MID360", "Lidar Livox Mid-360", "base", [box((-32.5, 32.5), (-32.5, 32.5), (296, 326), "body 65 x 65"),
    cyl("z", 0, 0, 27, 326, 348, "dome"), cyl("z", 0, 0, 19, 348, 356, "dome cap")], .265, "motor", loc=(270, 0, 0))
buy("EL-BAT", "Battery 13S 48 V 30 Ah", "base", [box((-245, 85), (-80, 80), (66, 186), "pack 330 x 160 x 120")], 10.0, "accent")
buy("EL-THOR", "Jetson AGX Thor dev kit", "base", [box((-121.6, 121.6), (103, 215.4), (212, 268.9), "243.2 x 112.4 x 56.9"),
    *[cut(box((x, x+3), (110, 208), (262, 270), "fin gap")) for x in range(-110, 110, 10)]], 1.6, "motor")
buy("EL-RT", "Real-time controller, 7 CAN", "base", [box((-100, 100), (-212, -112), (212, 252), "200 x 100 x 40"),
    *[cut(box((-95 + 27*i, -80 + 27*i), (-214, -206), (222, 234), "CAN connector")) for i in range(7)]], .7, "accent")
buy("EL-PDB", "Power board, contactor, DC-DC", "base", [box((-250, -110), (-60, 60), (212, 272), "140 x 120 x 60")], 1.5, "accent")
buy("EL-ESTOP", "Emergency stop", "base", [box((-34, 34), (-34, 34), (296, 336), "box 68 x 68 x 40"), cyl("z", 0, 0, 12, 336, 348, "neck"),
    cyl("z", 0, 0, 20, 348, 358, "mushroom D40")], .2, "red", loc=(-275, 0, 0))
cpart("EL-SLIP", "Through-bore slip ring", "BUY", [cyl("z", 0, 0, 40, 176, 198, "body D80 x 22"), cut(cyl("z", 0, 0, 20.1, 170, 202, "bore D40"))],
      mass=.20, color="accent", make="buy", sec="y", note="2 x 15 A power, 4 signal (CAN). This thin a ring is a pancake or custom type: confirm supply. Stop the stator turning with a tab to the deck.")
buy(
    "SP-STRIP",
    "Constant-force strip 50 N x2",
    "torso",
    [box((-60, -40), (65.6, 66.6), (737, 1370), "strip 20 x 1, exposed length varies with lift")],
    0.25,
    "steel",
    more=[("torso", (0, 0, 0), (0, 0, 0), "mirror")],
    note="Drawn at the lowest carriage height.",
)
PARTS_BY_ID = {p.id: p for p in ALL_PARTS}
assert len(PARTS_BY_ID) == len(ALL_PARTS), "two parts share an id"
