"""What the parts of the robot are built from: the motors' interfaces, belts, bearings, and the list of all parts.

mount() and output() add the features a motor needs on its rear and on its output side.
Lengths are in millimetres.
"""

import math
from typing import NamedTuple

import numpy as np

from dsl import AXES, Part, aim, box, centres, cut, cyl, euler, plate, poly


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
        "steer": (Z, -X - Y),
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


def slotted(step, slide):
    """A round hole step as slots, `slide` mm longer than round in the v direction, one step for each hole."""
    radius, half = step.data[2], slide / 2
    return [
        cut(
            plate(
                step.axis,
                [(u, v - half, radius), (u, v + half, radius)],
                step.lo,
                step.hi,
                f"{step.label}, slot for {slide:g} mm of belt tension",
            )
        )
        for u, v in centres(step)
    ]


def mount(motor, joint, u, v, face, thickness, post=True, slide=0, **options):
    """Rear mounting for a motor whose output face is at `face`, on a plate this thick.

    Posts reach past the end cover to the motor's seat. slide: mm the motor can move along v to tension its belt.
    """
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
    screw_steps = slotted(screw_holes, slide) if slide else [screw_holes]
    if shape.seat == shape.room or not post:
        return screw_steps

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
    return [*steps, posts, *screw_steps]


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


# ───────────────────────── PARTS ─────────────────────────
ALL_PARTS = []


def part(*args, **options):
    """Add a part to the robot. Takes what dsl.Part takes."""
    ALL_PARTS.append(Part(*args, **options))


def motor(name, link, loc, joint, yaw=0):
    """Fit a motor, turned a further yaw degrees about z. Its first use makes the part, any further one adds a placement."""
    turn_x, turn_y, turn_z = MOTOR_TURN[joint]
    turn = (turn_x, turn_y, turn_z + yaw)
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
