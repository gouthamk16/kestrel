"""Assembly drawings: general arrangement, exploded views, sections, joint limits, workspace and wiring."""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import build
import kinematics
import robot
import screws
from draw import (
    DIMENSION_INK,
    HIDDEN_INK,
    INK,
    PART_COLORS,
    RED,
    VIEWS,
    Scene,
    balloons,
    basis,
    dimension,
    hatch,
    iso,
    label_points,
    paint,
    plt,
    sheet,
)

OUT = os.path.join("..", "drawings", "assembly")
ANALYSIS = os.path.join("..", "analysis")
GREEN, PURPLE = "#1e8449", "#6c3483"
CHART_BLUE, CHART_ORANGE = "#2a6f97", "#e08e2b"
CHAIN_LINE = dict(color=RED, lw=0.3, dashes=(8, 2, 2, 2), zorder=6)

READY = dict(enumerate(robot.READY_POSE, 1))  # {arm joint number: deg}
LIFT_DRAWN = 260  # mm
ARM_LINKS = [f"arm{i}_L" for i in range(1, 8)] + ["jawL_L", "jawR_L"]
JAW_LINKS = ("jawL_L", "jawR_L")
PART_NAMES = {part.id: part.name for part in robot.ALL_PARTS}
UNLABELLED = ("W-", "CH-")  # cables are listed in reference/harness.csv
BASE_WIDTH = 0.66  # m


# ---- choosing and placing parts ----
# Each sheet picks its parts with a function of (part id, frame).
def everything(part_id, frame):
    return True


def on_frames(*frames):
    return lambda part_id, frame: frame in frames


def is_left_arm(part_id, frame):
    return frame in ARM_LINKS or frame == "shoulder_L"


def is_base(part_id, frame):
    return frame == "base" or frame[:5] in ("mount", "steer", "wheel")


def both_arms(degrees, lift=0):
    """Joint values with both arms alike. degrees: {arm joint number: deg}."""
    joints = {
        f"{side}_j{number}": np.radians(angle)
        for side in ("left", "right")
        for number, angle in degrees.items()
    }
    return joints | {"lift": lift}


_meshes = {}  # part id: (vertices, triangles)


def placed_bodies(keep, joints=None, root=None, move=None):
    """Bodies for a Scene, optionally relative to a root frame and pushed apart by move(part id, frame).

    Screws are left out, and exploded views leave the cables out too."""
    world = build.pose(joints)
    root_rotation, root_position = world[root] if root else (np.eye(3), np.zeros(3))
    bodies = []
    for instance in build.instances():
        part = instance.part
        if screws.is_screw(part.id) or (move and part.mat == "CABLE"):
            continue
        if not keep(part.id, instance.frame):
            continue
        if part.id not in _meshes:
            _meshes[part.id] = build.load_mesh(part.id)
        vertices, triangles = _meshes[part.id]
        vertices = build.placed_vertices(vertices, world, instance)
        vertices = (vertices - root_position) @ root_rotation
        if instance.mirrored:
            triangles = triangles[:, ::-1]
        if move:
            vertices = vertices + np.array(move(part.id, instance.frame), float)
        bodies.append((vertices, triangles, PART_COLORS[part.color], part.id))
    return bodies


# ---- views on a sheet ----
def part_label(part_id):
    if part_id.startswith("RS0"):
        return f"{part_id} actuator"
    return f"{part_id}  {PART_NAMES[part_id]}"


def show(
    ax,
    scene,
    view,
    box,
    caption,
    clip=None,
    label=True,
    scale=None,
    label_box=None,
    resolution=None,
    fontsize=5,
):
    """Fit one view into a sheet box (x, y, width, height). Returns sheet origin and scale.

    clip: cut the scene open at this depth. label_box: where the balloons go (left, right, bottom, top).
    resolution: pixels per model mm."""
    low, high = scene.bounds(basis(view))
    x, y, width, height = box
    extent = high - low
    scale = scale or min(width / extent[0], height / extent[1])
    origin = np.array([x + width / 2, y + height / 2]) - (low + high)[:2] / 2 * scale
    resolution = resolution or min(9 * scale, 1500 / max(extent[:2]))
    render = scene.render(view, resolution, clip=clip)
    shade = 1 if clip is None else 0.45
    paint(ax, render, origin, scale, shade=shade, hidden=False, lw=0.32)

    names = [part_label(body.name) for body in scene.bodies]
    if clip is not None:
        points = _draw_cut_faces(ax, scene, view, clip, origin, scale, names)
    elif label:
        points = label_points(render, origin, scale, names)
    if label:
        points = {name: point for name, point in points.items() if not name.startswith(UNLABELLED)}
        label_box = label_box or (x - 6, x + width + 6, y + 2, y + height - 2)
        balloons(ax, points, label_box, fontsize)
    if caption:
        style = dict(fontsize=6, ha="center", weight="bold", color=INK)
        ax.text(x + width / 2, y - 4, caption, **style)
    return origin, scale


def _twice_area(loop):
    return abs(np.sum(loop[:-1, 0] * loop[1:, 1] - loop[1:, 0] * loop[:-1, 1]))


def _draw_cut_faces(ax, scene, view, depth, origin, scale, names):
    """Hatch a section. Returns a point on the largest cut face of each part, for its balloon."""
    points = {}
    for index, loops in scene.section(view, depth):
        face = tuple(0.65 + 0.35 * scene.bodies[index].color)
        hatch(ax, loops, origin, scale, index, face=face)
        largest = max(loops, key=_twice_area)
        area = _twice_area(largest)
        # Point at the middle of its longest edge.
        edges = np.diff(np.vstack([largest, largest[:1]]), axis=0)
        longest = np.argmax(np.hypot(*edges.T))
        middle = (largest[longest] + largest[(longest + 1) % len(largest)]) / 2
        name = names[index]
        if name not in points or area > points[name][0]:
            points[name] = (area, middle * scale + origin)
    return points


def caption_of(view):
    """Where a view looks from, without the Blender key."""
    return VIEWS[view].caption.split("  ")[0]


def save(fig, number):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{number}.pdf", dpi=300)
    fig.savefig(f"{OUT}/{number}.png", dpi=170)
    plt.close(fig)


def load_analysis(name):
    with open(f"{ANALYSIS}/{name}.json") as file:
        return json.load(file)


# ---- whole robot ----
def a01():
    ready = "J1 20, J2 10, J4 95, J6 -25 deg"
    fig, ax = sheet("General arrangement", "A01", f"Ready pose: {ready}; lift 260 mm", "scale 1:10")
    scene = Scene(placed_bodies(everything, both_arms(READY, LIFT_DRAWN)))
    scale = 0.1
    side_views = {  # view: (name, centre x on the sheet)
        "-X": ("REAR", 48),
        "-Y": ("RIGHT SIDE", 146),
        "+X": ("FRONT", 240),
        "+Y": ("LEFT SIDE", 338),
    }
    plan_views = {"+Z": ("TOP", 146), "-Z": ("UNDERSIDE", 253)}

    low, high, origin = {}, {}, {}
    for view, (name, x) in (side_views | plan_views).items():
        low[view], high[view] = scene.bounds(basis(view))
        width, height = (high[view] - low[view])[:2] * scale
        if view in plan_views:
            bottom, caption_y = 234 - height / 2, 234 - height / 2 - 8
        else:
            bottom, caption_y = 34, 17
        box = (x - width / 2, bottom, width, height)
        origin[view], _ = show(ax, scene, view, box, None, label=False, scale=scale, resolution=1.0)
        text = f"{name}, {VIEWS[view].caption}"
        ax.text(x, caption_y, text, fontsize=6.2, ha="center", weight="bold", color=INK)

    def on_sheet(view, x, y):
        return np.array([x, y]) * scale + origin[view]

    def measure(view, start, end, offset, text):
        dimension(ax, on_sheet(view, *start), on_sheet(view, *end), offset, text)

    left, right = low["+X"][0], high["+X"][0]
    measure("+X", (left, 0), (right, 0), (0, -7), f"{right - left:.0f}")
    left, right, top = low["-Y"][0], high["-Y"][0], high["-Y"][1]
    measure("-Y", (left, 0), (right, 0), (0, -7), f"{right - left:.0f}")
    measure("-Y", (left, 0), (left, top), (-9, 0), f"{top:.0f}")
    right = high["+Y"][0]
    shoulder, lowest = robot.LIFT_LOWEST + LIFT_DRAWN, robot.LIFT_LOWEST
    highest = lowest + robot.LIFT_TRAVEL
    text = f"shoulder {shoulder} ({lowest} to {highest})"
    measure("+Y", (right, 0), (right, shoulder), (7, 0), text)
    measure("+Y", (right, 0), (right, 296), (13, 0), "deck 296")
    measure("+Z", (-330, -330), (-330, 330), (-7, 0), "base 660")

    mass = load_analysis("perf_system")["mass"]
    _, camera = build.pose({"lift": robot.LIFT_TRAVEL})["tilt"]
    eye = camera[2]
    ax.text(
        318,
        262,
        f"Overall height {top:.0f} mm to the column cap.\n"
        f"Head camera centre is {eye - robot.LIFT_LOWEST - robot.LIFT_TRAVEL:.0f} mm above the shoulder line,\n"
        f"so it reaches {eye:.0f} mm with the lift fully up.\n"
        f"Mass by calculation {mass:.1f} kg, fasteners not included.\n"
        "Z = 0 is the floor. X is forward, Y is the robot's left.",
        fontsize=6.4,
        va="top",
        color=INK,
        linespacing=1.5,
    )
    return fig


def a02():
    fig, ax = sheet("Robot, all visible parts named", "A02", "Ready pose, lift 260 mm")
    scene = Scene(placed_bodies(everything, both_arms(READY, LIFT_DRAWN)))
    front, rear = iso(1, -1.1, 0.55), iso(-1, 1.1, 0.5)
    box, labels = (62, 24, 95, 245), (56, 163, 24, 270)
    show(ax, scene, front, box, "from front right, above", label_box=labels, resolution=1.1)
    box, labels = (268, 24, 95, 245), (262, 369, 24, 270)
    show(ax, scene, rear, box, "from rear left, above", label_box=labels, resolution=1.1)
    return fig


def a03():
    subtitle = "Zero pose. Every frame below is parallel to its parent unless a rotation is listed."
    fig, ax = sheet("Joint frames and kinematic chain", "A03", subtitle)
    _draw_chain(ax)

    column_x = (186, 212, 240, 280, 297, 322, 344, 372)
    y = 268
    for number, row in enumerate(_frame_table()):
        weight = "normal" if number else "bold"
        for x, text in zip(column_x, row):
            ax.text(x, y, text, fontsize=6.1, weight=weight, color=INK)
        y -= 6.1
    ax.text(
        186,
        y - 4,
        "Right arm: negate the Y of every origin, reverse the shoulder rotation, and flip the X and Z components of each\n"
        "rotation axis. The same joint numbers then give the mirrored pose.\n"
        "mount1..3 and steer1..3 sit at (205,-205), (-205,205), (-205,-205). TCP is (0, 0, -170) in arm7; fingertips end at -178.\n"
        "Euler angles are XYZ order, as in Blender. J1, J2, J3 meet at one point; so do J6 and J7. J4 lies on the straight line\n"
        "between them. That gives a closed-form inverse solution with one free elbow swivel angle.",
        fontsize=6.3,
        va="top",
        color=INK,
        linespacing=1.5,
    )
    return fig


def _draw_chain(ax):
    """The robot as a stick figure, with its joints named."""
    world = build.pose({})
    axes = basis(iso(1, -1.3, 0.5))
    scale, origin = 0.13, np.array([92, 34])

    def on_sheet(position):
        return (axes @ position)[:2] * scale + origin

    def frame_point(name):
        return on_sheet(world[name][1])

    for name, frame in build.FRAMES.items():
        if frame.parent:
            line = zip(frame_point(frame.parent), frame_point(name))
            color = HIDDEN_INK if name.endswith("_R") else INK
            ax.plot(*line, color=color, lw=2.2, solid_capstyle="round", zorder=2)
    tcp = on_sheet(world["arm7_L"][1] + [0, 0, -170])
    ax.plot(*zip(frame_point("arm7_L"), tcp), color=INK, lw=2.2)
    ax.text(*(tcp + [2, -3]), "TCP", fontsize=6, color=RED)

    corner = np.array([26, 250.0])
    for axis, color, name in ((0, RED, "X"), (1, GREEN, "Y"), (2, DIMENSION_INK, "Z")):
        direction = axes[:2, axis]
        arrow = dict(arrowstyle="-|>", color=color, lw=1.2)
        ax.annotate("", corner + direction * 16, corner, arrowprops=arrow)
        style = dict(color=color, fontsize=7, ha="center", va="center")
        ax.text(*(corner + direction * 20), name, **style)

    joint_names = {
        "torso": "waist",
        "carriage": "lift",
        "pan": "head pan",
        "tilt": "head tilt",
        "arm3_L": "J1 J2 J3",
        "arm5_L": "J4 J5",
        "arm7_L": "J6 J7",
        "steer0": "steer 0",
        "wheel0": "drive 0",
    }
    for name, text in joint_names.items():
        ax.plot(*frame_point(name), "o", color=RED, ms=4, zorder=5)
        ax.text(*(frame_point(name) + [2.5, 1.5]), text, fontsize=6.4, color=RED, zorder=6)


def _limits_text(joint):
    """Range of a joint named as in the frame table, without its side."""
    if joint[:1] == "j" and joint[1:].isdigit():
        low, high = np.degrees(kinematics.LIMITS[int(joint[1]) - 1])
        return f"{low:.0f} to {high:.0f}"
    name = "jaw" if "jaw" in joint else joint
    if name not in robot.JOINT_RANGE:
        return ""
    low, high = robot.JOINT_RANGE[name]
    return f"{low} to {high}" + (" mm" if name in ("lift", "jaw") else "")


def _frame_table():
    """Rows of text, headings first. Leaves out the right arm and the repeated casters."""
    rows = [
        ("frame", "parent", "origin in parent (mm)", "rot (deg)", "type", "axis", "joint", "limits")
    ]

    def tuple_text(values):
        return "(" + ", ".join(f"{x:g}" for x in values) + ")"

    for name, frame in build.FRAMES.items():
        is_repeated = name[-1] in "123" and name[:5] in ("mount", "steer", "wheel")
        if name.endswith("_R") or is_repeated:
            continue
        joint = (frame.joint or "").replace("left_", "")
        rows.append(
            (
                name,
                frame.parent or "",
                tuple_text(frame.origin),
                f"Z {frame.euler[2]:g}" if any(frame.euler) else "",
                frame.joint_type,
                "" if frame.axis is None else tuple_text(frame.axis),
                joint,
                _limits_text(joint),
            )
        )
    return rows


# ---- left arm ----
def a04():
    subtitle = "Zero pose, drawn in the shoulder frame (sweep removed). Right arm is the mirror."
    fig, ax = sheet("Left arm assembly", "A04", subtitle, "scale 1:4")
    scene = Scene(placed_bodies(is_left_arm, {}, "shoulder_L"))
    scale = 0.25
    joint_heights = {
        0: "J1 pitch, J2 roll, J3 yaw",
        -310: "J4 elbow, J5 forearm roll",
        -590: "J6 wrist pitch, J7 wrist yaw",
        -760: "TCP",
    }
    for view, x in (("-X", 62), ("-Y", 142), ("+X", 222), ("+Y", 302)):
        low, high = scene.bounds(basis(view))
        width, height = (high - low)[:2] * scale
        box = (x - width / 2, 30, width, height)
        origin, _ = show(ax, scene, view, box, None, label=False, scale=scale, resolution=2.6)
        ax.text(x, 20, VIEWS[view].caption, fontsize=6.2, ha="center", weight="bold")
        for z in joint_heights:
            y = origin[1] + z * scale
            ax.plot([x - width / 2 - 3, x + width / 2 + 3], [y, y], **CHAIN_LINE)

    # Dimensions beside the last view.
    def height(z):
        return origin[1] + z * scale

    x = 342
    for top, bottom, text in (
        (0, -310, "upper arm 310"),
        (-310, -590, "forearm 280"),
        (-590, -760, "hand 170"),
    ):
        dimension(ax, (x, height(bottom)), (x, height(top)), (6, 0), text)
    dimension(ax, (x, height(-760)), (x, height(0)), (15, 0), "shoulder to TCP 760")
    for z, text in joint_heights.items():
        ax.text(364, height(z), text, fontsize=6.4, color=RED, va="center")
    return fig


# How far the exploded view of the arm moves things, in shoulder axes. Tuned by hand.
EXPLODED_LINKS = {
    "shoulder_L": (0, -150, 0),
    "arm1_L": (-90, -60, 0),
    "arm2_L": (60, 0, -20),
    "arm3_L": (0, 0, -170),
    "arm4_L": (0, 0, -330),
    "arm5_L": (0, 0, -470),
    "arm6_L": (0, 0, -640),
    "arm7_L": (0, 0, -760),
    "jawL_L": (0, 0, -900),
    "jawR_L": (0, 0, -900),
}
EXPLODED_PARTS = {  # on any link
    "UA-07": (-150, 0, 0),
    "FA-07": (-150, 0, 0),
    "RS03": (0, 0, -60),
    "RS05": (0, 0, -60),
    "GR-01": (0, 0, -90),
    "GR-02": (0, 0, -40),
    "GR-03": (0, 0, -110),
    "GR-08": (230, 0, 0),
    "GR-09": (0, 0, -78),
    "RL-MGN9": (0, 0, -90),
    "SN-D405": (270, 0, 0),
}
EXPLODED_PARTS_ON_LINK = {
    ("RS04", "arm1_L"): (-10, 0, 0),
    ("UA-02", "arm3_L"): (0, -110, 0),
    ("RS06", "arm3_L"): (0, -45, 0),
    ("UA-04", "arm3_L"): (0, 70, 0),
    ("BL-425-25", "arm3_L"): (0, 135, 0),
    ("UA-03", "arm3_L"): (0, 200, 0),
    ("UA-05", "arm4_L"): (0, 90, 0),
    ("RS02", "arm4_L"): (0, 0, -70),
    ("FA-03", "arm5_L"): (0, -120, 0),
    ("RS02", "arm5_L"): (0, -60, 0),
    ("FA-05", "arm5_L"): (0, 60, 0),
    ("BL-400-15", "arm5_L"): (0, 115, 0),
    ("FA-04", "arm5_L"): (0, 175, 0),
    ("WR-03", "arm6_L"): (0, 80, 0),
    ("RS02", "arm6_L"): (90, 0, 0),
    ("WR-02", "arm7_L"): (150, 0, 0),
}
EXPLODED_JAW_PARTS = {  # (outwards, up)
    "RL-MGN9C": (20, 0),
    "GR-04": (20, -20),
    "GR-05": (20, -60),
    "GR-06": (50, -100),
    "GR-07": (20, -100),
}


def explode_arm(part_id, frame):
    """How far a part moves in the exploded view."""
    move = np.array(EXPLODED_LINKS[frame], float)
    move += EXPLODED_PARTS.get(part_id, (0, 0, 0))
    move += EXPLODED_PARTS_ON_LINK.get((part_id, frame), (0, 0, 0))
    if frame in JAW_LINKS:
        outwards, up = EXPLODED_JAW_PARTS[part_id]
        move += (0, outwards if frame == "jawL_L" else -outwards, up)
    return move


def a05():
    subtitle = "Parts pushed apart along their assembly directions. Distances are not dimensions."
    fig, ax = sheet("Left arm, exploded", "A05", subtitle)
    scene = Scene(placed_bodies(is_left_arm, {}, "shoulder_L", explode_arm))
    show(
        ax,
        scene,
        iso(1, -1.15, 0.45),
        (90, 16, 240, 256),
        None,
        label_box=(66, 354, 20, 270),
        resolution=0.9,
        fontsize=6,
    )
    return fig


def a06():
    subtitle = "RS06 drives a 24T:48T belt, 2:1. Sections pass through the joint centre."
    fig, ax = sheet("Elbow drive and elbow joint", "A06", subtitle)
    elbow = on_frames("arm3_L", "arm4_L")

    def without_ends(part_id, frame):
        return elbow(part_id, frame) and part_id not in ("RS02", "UA-01")

    def scene(keep, degrees):
        return Scene(placed_bodies(keep, {"left_j4": np.radians(degrees)}, "arm3_L"))

    box, caption = (70, 24, 95, 245), "section at x = 0, from +X"
    show(ax, scene(without_ends, 0), "+X", box, caption, clip=0, fontsize=5.6)
    box, caption = (255, 150, 90, 118), "belt side, elbow at 90 deg"
    show(ax, scene(elbow, 90), "+Y", box, caption, fontsize=5.6)
    box, caption = (255, 24, 90, 112), "motor side, elbow at the 120 deg limit"
    show(ax, scene(elbow, 120), "-Y", box, caption, fontsize=5.6)
    return fig


def a07():
    subtitle = "RS02 drives J6 through a 32T:32T belt. J7 is direct."
    fig, ax = sheet("Wrist and forearm", "A07", subtitle)
    forearm = on_frames("arm5_L", "arm6_L", "arm7_L", *JAW_LINKS)

    def without_tube(part_id, frame):
        return forearm(part_id, frame) and part_id != "FA-02"

    scene = Scene(placed_bodies(without_tube, {}, "arm5_L"))
    box, caption = (70, 24, 95, 245), "section at x = 0, from +X"
    show(ax, scene, "+X", box, caption, clip=0, fontsize=5.6)
    box, caption = (262, 24, 90, 245), "section at y = 0, from -Y"
    show(ax, scene, "-Y", box, caption, clip=0, fontsize=5.6)
    return fig


def a08():
    subtitle = "J1 pitch, J2 roll and J3 upper-arm yaw meet at one point"
    fig, ax = sheet("Shoulder", "A08", subtitle)
    scene = Scene(placed_bodies(on_frames("shoulder_L", "arm1_L", "arm2_L"), {}, "shoulder_L"))
    box, caption = (62, 150, 110, 118), "section at z = 0, from +Z"
    show(ax, scene, "+Z", box, caption, clip=0, fontsize=5.6)
    box, caption = (62, 24, 110, 112), "section at y = 0, from -Y"
    show(ax, scene, "-Y", box, caption, clip=0, fontsize=5.6)

    links = [f"{link}_{side}" for link in ("shoulder", "arm1", "arm2") for side in "LR"]
    scene = Scene(placed_bodies(on_frames("carriage", *links), {}, "carriage"))
    box, caption = (250, 160, 130, 100), "both shoulders on the beam, from +Z"
    origin, scale = show(ax, scene, "+Z", box, caption, label=False)
    left, right = (origin + np.array([110, y]) * scale for y in (220, -220))
    for x, y in (left, right):
        ax.plot([x], [y], "+", color=RED, ms=9, zorder=9)
    dimension(ax, right, left, (42, 0), "shoulder centres 440")
    text = "sweep 20 deg each side;\ncentres 110 mm ahead\nof the waist axis"
    ax.text(origin[0] + 118 * scale, origin[1], text, fontsize=5.8, color=RED, zorder=9)
    box, caption = (244, 26, 130, 112), "same group, from front right"
    show(ax, scene, iso(1, -1, 0.6), box, caption, fontsize=5.6)
    return fig


EXPLODED_GRIPPER_HEIGHTS = {
    "WR-02": 60,
    "RS05": 25,
    "GR-02": 0,
    "GR-01": -30,
    "RL-MGN9": -55,
    "GR-09": 0,
    "GR-03": -45,
    "RL-MGN9C": -85,
    "GR-04": -105,
    "GR-05": -140,
    "GR-06": -175,
    "GR-07": -175,
    "GR-08": 60,
    "SN-D405": 60,
}


def explode_gripper(part_id, frame):
    forward = {"GR-08": 60, "SN-D405": 100}.get(part_id, 0)
    outwards = 45 if part_id == "GR-07" else 0
    sideways = outwards if frame == "jawL_L" else -outwards
    return forward, sideways, EXPLODED_GRIPPER_HEIGHTS[part_id]


def a09():
    subtitle = "Rack-and-pinion parallel jaw, 0 to 90 mm opening"
    fig, ax = sheet("Gripper and wrist camera", "A09", subtitle)
    gripper = on_frames("arm7_L", *JAW_LINKS)
    opened = {"left_jaw_a": 45.0, "left_jaw_b": 45.0}
    closed_scene = Scene(placed_bodies(gripper, {}, "arm7_L"))
    open_scene = Scene(placed_bodies(gripper, opened, "arm7_L"))

    box = (62, 165, 100, 95)
    origin, scale = show(ax, open_scene, "+X", box, "open, from +X", fontsize=5.6)
    start, end = (origin + np.array([y, -178]) * scale for y in (-45, 45))
    dimension(ax, start, end, (0, -7), "90 opening")
    show(ax, closed_scene, "+X", (270, 165, 90, 95), "closed, from +X", label=False)
    box, labels = (50, 30, 125, 108), (48, 178, 32, 136)
    show(ax, open_scene, "-Z", box, "open, from below", fontsize=5.6, label_box=labels)
    exploded = Scene(placed_bodies(gripper, opened, "arm7_L", explode_gripper))
    show(ax, exploded, iso(1, -1.1, 0.4), (262, 24, 95, 125), "exploded", fontsize=5.6)
    return fig


# ---- torso, base, head ----
def a10():
    subtitle = "520 mm belt lift with 200 N spring assist. Carriage drawn at 260 mm."
    fig, ax = sheet("Torso and lift", "A10", subtitle)
    joints = {"lift": float(LIFT_DRAWN)}
    scene = Scene(placed_bodies(on_frames("torso", "carriage"), joints, "torso"))
    box, caption = (62, 24, 60, 245), "section at y = 0, from -Y"
    show(ax, scene, "-Y", box, caption, clip=0, fontsize=5.6)
    box, caption = (192, 24, 60, 245), "from the front (+X)"
    origin, scale = show(ax, scene, "+X", box, caption, fontsize=5.6)
    show(ax, scene, iso(-1, -1, 0.5), (318, 24, 55, 245), "from the rear", label=False)
    for z, text in ((720, "low 720"), (980, "drawn 980"), (1240, "high 1240")):
        y = origin[1] + z * scale
        ax.plot([285, 312], [y, y], color=DIMENSION_INK, lw=0.5)
        ax.text(286, y + 1, f"shoulder {text}", fontsize=5.6, color=DIMENSION_INK)
    return fig


def a11():
    subtitle = "RS04 turns the column directly; the RB12016 crossed roller takes the bending load."
    fig, ax = sheet("Waist bearing and base, section", "A11", subtitle)
    left_out = (
        *("TS-04", "TS-06", "TS-07", "TS-08", "TS-09", "TS-10", "TS-12", "TS-16", "TS-17"),
        *(
            "TS-18",
            "CH-",
            "RL",
            "BL",
            "SP",
            "SN",
            "BK",
            "SW",
            "BR-6",
            "EL-EST",
            "EL-WSTOP",
            "BS-11",
        ),
    )
    waist_parts = ("TS-01", "TS-02", "TS-03", "TS-13", "TS-14", "BR-RB12016", "BS-01")

    def near_waist(part_id, frame):
        # The lift motor and the cables that climb the column.
        is_lift = frame == "torso" and part_id.startswith(("RS06", "W-"))
        return frame in ("base", "torso") and not part_id.startswith(left_out) and not is_lift

    def waist_only(part_id, frame):
        return part_id in waist_parts or (part_id == "RS04" and frame == "base")

    show(
        ax,
        Scene(placed_bodies(near_waist, {}, "base")),
        "-Y",
        (55, 150, 310, 112),
        "section at y = 0, from -Y",
        clip=0,
        label_box=(50, 372, 150, 268),
        fontsize=5.6,
    )
    show(
        ax,
        Scene(placed_bodies(waist_only, {}, "base")),
        "-X",
        (90, 24, 240, 100),
        "waist only, section at x = 0, from -X",
        clip=0,
        label_box=(80, 340, 24, 128),
        fontsize=5.6,
    )
    return fig


def a12():
    subtitle = "Open deck, four powered casters, steer axes at (\u00b1205, \u00b1205), trail 30 mm"
    fig, ax = sheet("Base layout", "A12", subtitle)

    def scene(*left_out):
        def keep(part_id, frame):
            return is_base(part_id, frame) and part_id not in left_out

        return Scene(placed_bodies(keep, {}, "base"))

    upper_parts = (
        *("EL-THOR", "EL-CLIP", "BS-05", "SN-MID360", "EL-ESTOP", "CM-13"),
        *("EL-WSTOP", "BS-11", "EL-SWITCH", "BS-10"),
    )
    box = (72, 140, 128, 128)
    caption = (
        "computer, stands, main switch and belt guards removed, from +Z (front is to the right)"
    )
    origin, scale = show(ax, scene(*upper_parts), "+Z", box, caption, fontsize=5.6)
    box = (286, 140, 128 * 0.9, 128)
    show(ax, scene(), "-Z", box, "underside, from -Z", label=False)
    start, end = (origin + np.array([x, 330]) * scale for x in (-205, 205))
    dimension(ax, start, end, (0, 5), "410 between steer axes")
    show(ax, scene(), "+X", (40, 30, 110, 78), "front", label=False)
    show(ax, scene(), iso(1, -1, 0.7), (225, 24, 130, 100), "all parts", fontsize=5.6)
    return fig


EXPLODED_CASTER = {
    "CM-06": (0, 90, 0),
    "CM-05": (0, 40, 0),
    "RS06": (0, -40, 0),
    "CM-01": (0, 0, 40),
    "CM-10": (0, -90, 0),
    "CM-11": (0, 200, 0),
    "CM-12": (0, 130, 0),
    "BR-6902": (0, 170, 0),
    "CM-02": (0, 0, 90),
    "CM-07": (0, 0, 140),
    "BR-RB5013": (0, 0, 170),
    "CM-03": (0, 0, 220),
    "CM-04": (0, 0, 220),
    "RS02": (0, 0, 260),
    "CM-08": (0, 0, 300),
    "CM-09": (0, 0, 300),
    "BL-STEER": (0, 0, 340),
    "CM-14": (0, 0, 340),
    "CM-13": (0, 0, 400),
    "EL-SLIP": (0, 0, 450),
}


def a13():
    subtitle = "Floor is z = 0 and the origin is on the steer axis"
    fig, ax = sheet("Powered caster module, 4 off", "A13", subtitle)
    caster = on_frames("mount0", "steer0", "wheel0")
    scene = Scene(placed_bodies(caster, {}, "steer0"))
    box = (66, 24, 80, 245)
    origin, scale = show(ax, scene, "-Y", box, None, label=False, resolution=5)

    def on_sheet(x, z):
        return origin + np.array([x, z]) * scale

    dimension(ax, on_sheet(-30, 0), on_sheet(0, 0), (0, -5), "trail 30")
    dimension(ax, on_sheet(-105, 0), on_sheet(-105, 283.5), (-8, 0), "283.5")
    ax.text(106, 14, "from -Y", fontsize=6, weight="bold", ha="center")

    box, labels = (182, 24, 62, 245), (176, 250, 24, 268)
    caption = "section at x = 0, from +X"
    show(ax, scene, "+X", box, caption, clip=0, fontsize=5.6, label_box=labels)

    def explode(part_id, frame):
        return EXPLODED_CASTER.get(part_id, (0, 0, 0))

    exploded = Scene(placed_bodies(caster, {}, "steer0", explode))
    show(ax, exploded, iso(1, 1.2, 0.4), (308, 24, 58, 245), "exploded", fontsize=5.6)
    return fig


def a14():
    subtitle = "Pan and tilt, each direct on an RS05. Origin is the carriage frame."
    fig, ax = sheet("Head", "A14", subtitle)

    def is_head(part_id, frame):
        is_pan_motor = part_id == "RS05" and frame == "carriage"
        return frame in ("pan", "tilt") or part_id == "HD-01" or is_pan_motor

    scene = Scene(placed_bodies(is_head, {}, "carriage"))
    show(ax, scene, "-Y", (62, 24, 80, 245), "from -Y", fontsize=5.6)
    show(ax, scene, "+X", (190, 60, 90, 170), "from +X", label=False)
    show(ax, scene, iso(1, -1, 0.5), (318, 40, 62, 210), "from front right", label=False)
    return fig


# ---- what the robot can do ----
def a15():
    subtitle = (
        "Top row is the lower limit, bottom row the upper limit. "
        "Limits come from the collision sweeps."
    )
    fig, ax = sheet("Joint range, both ends of every arm joint", "A15", subtitle)
    whole_arm = on_frames(*ARM_LINKS, "shoulder_L", "carriage")
    lower_arm = on_frames(*ARM_LINKS[3:])
    joints = [  # name, view, links, another joint bent so the rotation can be seen
        ("shoulder pitch", "+Y", whole_arm, {}),
        ("shoulder roll", "+X", whole_arm, {}),
        ("upper-arm yaw", "+Z", whole_arm, {"left_j4": np.radians(90)}),
        ("elbow", "+Y", whole_arm, {}),
        ("forearm roll", "-Z", lower_arm, {"left_j6": np.radians(60)}),
        ("wrist pitch", "+Y", lower_arm, {}),
        ("wrist yaw", "+X", lower_arm, {}),
    ]
    for i, (name, view, keep, bent) in enumerate(joints):
        x = 14 + i * 57.5
        for row, degrees in enumerate(np.degrees(kinematics.LIMITS[i])):
            pose = {f"left_j{i + 1}": np.radians(degrees), **bent}
            box = (x, 150 - row * 122, 46, 104)
            caption = f"J{i + 1} = {degrees:.0f} deg, {caption_of(view)}"
            scene = Scene(placed_bodies(keep, pose, "carriage"))
            show(ax, scene, view, box, caption, label=False, resolution=1.3)
        ax.text(x + 23, 268, f"J{i + 1} {name}", fontsize=7, weight="bold", ha="center")
    text = "J3 views have the elbow at 90 deg, and J5 views the wrist at 60 deg, so the rotation can be seen."
    ax.text(210, 13, text, fontsize=6, ha="center")
    return fig


def _add_chart(fig, area, title, x_label, y_label):
    chart = fig.add_axes(area)
    chart.set_title(title, fontsize=8, loc="left")
    chart.set_xlabel(x_label, fontsize=7)
    chart.set_ylabel(y_label, fontsize=7)
    chart.tick_params(labelsize=6)
    chart.grid(lw=0.3, alpha=0.5)
    return chart


def a16():
    subtitle = "Calculated from the kinematics and the modelled masses. Not measured."
    fig, ax = sheet("Reach and payload", "A16", subtitle)
    rng = np.random.default_rng(3)
    lower, upper = kinematics.LIMITS.T
    q = rng.uniform(lower, upper, (400000, 7))
    hands = kinematics.fk(q, kinematics.SHOULDER_ROTATION)[0]

    title = "Side: both shoulder heights"
    area = [0.06, 0.53, 0.26, 0.35]
    chart = _add_chart(fig, area, title, "x forward of waist axis (m)", "height (m)")
    dots = dict(ms=0.7, alpha=0.35)
    slice_ = hands[np.abs(hands[:, 1] - 0.22) < 0.06]
    for lift, color, name in ((0.72, CHART_BLUE, "lift down"), (1.24, CHART_ORANGE, "lift up")):
        chart.plot(slice_[:, 0], slice_[:, 2] + lift, ".", color=color, label=name, **dots)
    chart.axhline(0, color=INK, lw=1)
    chart.add_patch(
        plt.Rectangle((-BASE_WIDTH / 2, 0.04), BASE_WIDTH, 0.256, fc="#ddd", ec=INK, lw=0.6)
    )
    chart.legend(fontsize=6, markerscale=12, loc="upper left")
    chart.set_aspect("equal")
    chart.set_ylim(-0.15, 2.1)

    title = "Top: overlap of both hands at bench height"
    chart = _add_chart(fig, [0.37, 0.53, 0.26, 0.35], title, "x (m)", "y left (m)")
    slice_ = hands[np.abs(hands[:, 2] + 0.15) < 0.06]
    for sign, color, name in ((1, CHART_BLUE, "left"), (-1, CHART_ORANGE, "right")):
        chart.plot(slice_[:, 0], sign * slice_[:, 1], ".", color=color, label=name, **dots)
    chart.add_patch(
        plt.Rectangle(
            (-BASE_WIDTH / 2, -BASE_WIDTH / 2), BASE_WIDTH, BASE_WIDTH, fc="none", ec=INK, lw=0.6
        )
    )
    chart.legend(fontsize=6, markerscale=12, loc="upper left")
    chart.set_aspect("equal")

    loads = load_analysis("perf_load")
    title = "Payload each arm can hold continuously"
    x_label, y_label = "horizontal reach from shoulder (m)", "payload per hand (kg)"
    chart = _add_chart(fig, [0.69, 0.55, 0.27, 0.31], title, x_label, y_label)
    reach = [result["reach"] for result in loads.values()]
    chart.plot(reach, [float(payload) for payload in loads], "-o", color=CHART_BLUE, ms=4)
    chart.set_xlim(0.35, 0.8)

    # Columns: time, 3 angles, 3 joint speeds, 3 torques, hand speed.
    history = np.array(load_analysis("perf_swing_ground_nominal")["nominal"]["history"])
    time = history[:, 0]
    title = "Fastest arm swing, hand speed"
    chart = _add_chart(fig, [0.06, 0.08, 0.26, 0.33], title, "time (s)", "TCP speed (m/s)")
    chart.plot(time, history[:, 10], color=RED)
    for area, title, unit, first_column in (
        ([0.37, 0.08, 0.26, 0.33], "Same swing, joint speeds", "rad/s", 4),
        ([0.69, 0.08, 0.27, 0.33], "Same swing, joint torques", "N m", 7),
    ):
        chart = _add_chart(fig, area, title, "time (s)", unit)
        colors = (("J1", CHART_BLUE), ("J4", CHART_ORANGE), ("J6", GREEN))
        for column, (joint, color) in enumerate(colors, first_column):
            chart.plot(time, history[:, column], label=joint, color=color)
        chart.legend(fontsize=6)
    return fig


# ---- wiring ----
BUSES = [
    ("CAN 0", "left J1 RS04, J2 RS04, J3 RS03, J4 RS06;\nhead pan RS05, tilt RS05"),
    ("CAN 1", "left J5 RS02, J6 RS02, J7 RS02, grip RS05"),
    ("CAN 2", "right J1 RS04, J2 RS04, J3 RS03, J4 RS06"),
    ("CAN 3", "right J5 RS02, J6 RS02, J7 RS02, grip RS05"),
    ("CAN 4", "front casters: 2 drive RS06, 2 steer RS02;\nwaist RS04"),
    ("CAN 5", "rear casters: 2 drive RS06, 2 steer RS02;\nlift RS06"),
]
POWER, COMPUTER, SENSOR, ACTUATORS = "#fbe3cc", "#dcebdc", "#eee8f5", "#e3eef8"


def a17():
    subtitle = "Six CAN buses, with at most five actuators at 500 Hz on each"
    fig, ax = sheet("Power and control wiring", "A17", subtitle)

    def block(x, y, width, height, text, color, fontsize=6.4):
        ax.add_patch(plt.Rectangle((x, y), width, height, fc=color, ec=INK, lw=0.7, zorder=3))
        style = dict(fontsize=fontsize, ha="center", va="center", zorder=4, linespacing=1.4)
        ax.text(x + width / 2, y + height / 2, text, **style)

    def wire(points, color=DIMENSION_INK, width=1):
        ax.plot(*zip(*points), color=color, lw=width, zorder=2)

    # Power, along the top.
    text = "Two batteries in parallel\n13S 48 V nom., 29.6 Ah\n54.6 V max, 50 A fuse each"
    block(14, 225, 52, 34, text, POWER)
    text = "Main switch\nprecharge, then contactor\nbrake chopper 56 V"
    block(80, 225, 50, 34, text, POWER)
    text = "48 V, 80 V blade fuses\n25 A: each arm, lift, waist\n10 A: each wheel, DC-DC"
    block(144, 225, 50, 34, text, POWER)
    wire([(66, 242), (80, 242)], RED, 2)
    wire([(130, 242), (144, 242)], RED, 2)
    block(144, 185, 50, 24, "DC-DC 24 V 240 W, on\nwith the main switch", POWER)
    wire([(118, 225), (118, 197), (144, 197)], RED, 1.2)

    # Computers.
    text = (
        "Jetson AGX Thor\npolicy, vision, planning, 10 to 50 Hz\n"
        "500 Hz loop: limits, collision,\ntipping, watchdog 50 ms"
    )
    block(14, 120, 70, 50, text, COMPUTER, 6.6)
    text = "CAN adapter\nPEAK PCAN-USB X6\n6 x CAN 1 Mbit/s, isolated"
    block(110, 120, 78, 50, text, COMPUTER, 6.6)
    wire([(84, 145), (110, 145)], GREEN, 2)
    ax.text(92, 148, "USB 2", fontsize=5.6, ha="center")
    wire([(169, 185), (169, 177), (49, 177), (49, 170)], RED, 1)
    wire([(149, 177), (149, 170)], RED, 1)

    # Sensors, and the stop circuit.
    text = (
        "D455 head, 2 x D405 wrist: USB 3 hub\nMid-360 lidar: Ethernet\n"
        "IMU VN-100: serial\nlift end switches"
    )
    block(14, 66, 70, 38, text, SENSOR, 6.2)
    wire([(49, 104), (49, 120)], PURPLE, 1.5)
    text = (
        "Stop button and wireless stop, in series,\ninto a safety relay. At once: the computer\n"
        "brakes. After 2 s: contactor opens,\nlift brake closes"
    )
    block(110, 66, 78, 38, text, SENSOR, 6.2)
    wire([(149, 104), (149, 112), (70, 112), (70, 120)], PURPLE, 1.5)
    wire([(110, 85), (100, 85), (100, 225)], PURPLE, 1.5)

    # Actuators, each bus with its data line and its supply.
    for i, (name, actuators) in enumerate(BUSES):
        y = 235 - i * 33
        block(262, y, 140, 20, f"{name}:  {actuators}", ACTUATORS, 6.8)
        wire([(188, 145), (225, 145), (225, y + 12), (262, y + 12)])
        wire([(194, 242), (244, 242), (244, y + 5), (262, y + 5)], RED, 0.7)

    ax.text(
        14,
        52,
        "Bus load: 5 nodes x (command + reply) x 500 Hz x about 0.15 ms per extended frame = 75 %. The two head motors run at 100 Hz, so CAN 0 carries 66 %.\n"
        "Each drive closes its own torque, damping and stiffness loop, so a late frame holds the last safe set-point, and the watchdog then damps to a stop.\n"
        "Arm harness: 48 V pair 14 AWG to the elbow and 18 AWG to the hand, CAN twisted pair, USB 3. Service loops sit at J1, J3 and J5; those joints are limited, so no arm slip rings are needed.\n"
        "Each steer axis turns without limit through a slip ring (EL-SLIP). Cable routes, lengths, gauges, fuses and connectors are in reference/harness.csv.",
        fontsize=6.6,
        va="top",
        linespacing=1.7,
    )
    return fig


SHEETS = {
    draw.__name__: draw
    for draw in (
        a01,
        a02,
        a03,
        a04,
        a05,
        a06,
        a07,
        a08,
        a09,
        a10,
        a11,
        a12,
        a13,
        a14,
        a15,
        a16,
        a17,
    )
}


def draw_sheet(name):
    save(SHEETS[name](), name.upper())


def main():
    names = sys.argv[1:] or list(SHEETS)
    with ProcessPoolExecutor(12) as pool:
        futures = {name: pool.submit(draw_sheet, name) for name in names}
        for name, future in futures.items():
            try:
                future.result()
            except Exception as error:
                print(name, "FAILED", type(error).__name__, error)
    print(len(names), "assembly sheets")


if __name__ == "__main__":
    main()
