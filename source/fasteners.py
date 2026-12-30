"""Zero-pose screw checks: every clearance hole needs a coaxial thread, and room for the head at one end.

Also works out the screw for every joint, and writes them to screws.json, from which screws.py draws them.
"""

import json
import re
from concurrent.futures import ProcessPoolExecutor
from typing import NamedTuple

import numpy as np

import build
import components
import robot
import screws
from dsl import AXES, centres

STOCK_LENGTHS = (
    4,
    5,
    6,
    8,
    10,
    12,
    14,
    16,
    20,
    25,
    30,
    35,
    40,
    45,
    50,
    55,
    60,
    70,
    80,
    90,
    100,
)  # mm
CLEAR_HOLE = r"M(\d) clear"  # how the labels of the part table name a screw's hole
OUTPUT = "../analysis/fasteners.json"
WORKERS = 4


class Assembly(NamedTuple):
    """The robot without its screws, in its zero pose with the lift up. One entry per instance in each list."""

    world: dict  # result of build.pose()
    instances: list
    boxes: list  # (lowest corner, highest corner)
    meshes: list  # (vertices in world space, triangles)


class Hole(NamedTuple):
    part_id: str
    frame: str
    label: str
    size: int  # of the thread: 5 for M5
    start: np.ndarray  # in world space
    direction: np.ndarray
    length: float
    instance: int
    key: tuple  # the same for this hole on every copy of the part


assembly = None  # filled by load_assembly(), once in every process


def load_assembly():
    global assembly
    world = build.pose({"lift": robot.LIFT_TRAVEL})
    instances = [
        instance for instance in build.instances() if not screws.is_screw(instance.part.id)
    ]
    meshes = []
    for instance in instances:
        vertices, triangles = build.load_mesh(instance.part.id)
        meshes.append((build.placed_vertices(vertices, world, instance), triangles))
    boxes = [(vertices.min(0), vertices.max(0)) for vertices, _ in meshes]
    assembly = Assembly(world, instances, boxes, meshes)


# ---- geometry ----
def hole_centres(op):
    """Centre (u, v) of every round hole that a step cuts. A slot counts as one hole at its middle."""
    if op.kind == "cyl":
        return centres(op)
    if op.kind == "plate" and "slot for" in op.label:
        (u0, v0, _), (u1, v1, _) = op.data
        return [((u0 + u1) / 2, (v0 + v1) / 2)]
    return []


def hole_radius(op):
    return op.data[2] if op.kind == "cyl" else op.data[0][2]


def inside(points, vertices, triangles):
    """Which points lie inside a closed mesh: those whose ray leaves it an odd number of times."""
    ray = np.array([0.0123, 0.0217, 1.0])  # slightly skewed, to miss edges
    # Seen along the ray, only triangles that overlap the points can be hit.
    flat_points = points[:, :2] - points[:, 2:] * ray[:2]
    flat_corners = (vertices[:, :2] - vertices[:, 2:] * ray[:2])[triangles]
    overlaps = np.all(
        (flat_corners.max(1) >= flat_points.min(0)) & (flat_corners.min(1) <= flat_points.max(0)),
        axis=1,
    )
    triangles = triangles[overlaps]
    if not len(triangles):
        return np.zeros(len(points), bool)

    # Moller-Trumbore intersection of every ray with every triangle.
    corner = vertices[triangles[:, 0]]
    edge1 = vertices[triangles[:, 1]] - corner
    edge2 = vertices[triangles[:, 2]] - corner
    cross = np.cross(ray, edge2)
    det = (edge1 * cross).sum(1)
    crossable = np.abs(det) > 1e-12
    corner, edge1, edge2 = corner[crossable], edge1[crossable], edge2[crossable]
    cross, det = cross[crossable], det[crossable]

    to_point = points[:, None] - corner
    u = (to_point * cross).sum(2) / det
    second_cross = np.cross(to_point, edge1)
    v = (second_cross @ ray) / det
    distance = (second_cross * edge2).sum(2) / det
    hits = (u >= 0) & (v >= 0) & (u + v <= 1) & (distance > 0)
    return hits.sum(1) % 2 == 1


def turned(op, points):
    """Points of a step after its own final turn, if it has one."""
    if not op.turn:
        return points
    axis, degrees, pivot = op.turn
    angles = [degrees if axis == name else 0 for name in "xyz"]
    return (points - pivot) @ build.euler(angles).T + pivot


def hole_points(op, instance, u, v, depth):
    """World position of points in the axes of a hole's profile."""
    points = np.zeros((len(depth), 3))
    u_axis, v_axis, depth_axis = AXES[op.axis]
    points[:, u_axis], points[:, v_axis], points[:, depth_axis] = u, v, depth
    return build.placed_vertices(turned(op, points), assembly.world, instance)


# ---- room for screw heads ----
def blocked_holes(index):
    """Clearance holes of one instance that a screw head cannot reach from either side."""
    instance = assembly.instances[index]
    part = instance.part
    blocked = []
    for op in part.ops:
        match = re.search(CLEAR_HOLE, op.label)
        if not (op.cut and match) or "countersunk" in op.label:
            continue
        size = int(match[1])
        for centre in hole_centres(op):
            problem = _head_problem(op, size, centre, instance, assembly.meshes[index])
            if problem:
                rounded = [round(x, 1) for x in centre]
                blocked.append((part.id, instance.frame, op.label, rounded, problem))
    return blocked


def _head_problem(op, size, centre, instance, mesh):
    """Why no screw head fits on this hole, or None."""
    radius = hole_radius(op)

    def points_at(du, dv, depth):
        return hole_points(op, instance, centre[0] + du, centre[1] + dv, depth)

    # Where along the hole its wall is solid: look just outside it, on four sides.
    depth = np.arange(op.lo, op.hi, 0.1)
    beside = radius + 0.7
    sides = ((beside, 0), (-beside, 0), (0, beside), (0, -beside))
    solid = np.any([inside(points_at(du, dv, depth), *mesh) for du, dv in sides], 0)
    if not solid.any():
        return "no material"

    above = _parts_in_the_way(points_at, depth[solid].max() + 0.1, 1, size, op.label)
    below = _parts_in_the_way(points_at, depth[solid].min(), -1, size, op.label)
    if above and below:
        return f"+{op.axis} side: {sorted(above)}; -{op.axis} side: {sorted(below)}"
    return None


def _parts_in_the_way(points_at, face, direction, size, label):
    """Parts that share space with a screw head standing on a face."""
    low_head = "low head" in label
    angle = np.tile(np.linspace(0, 2 * np.pi, 12, endpoint=False), 2)
    radius = np.repeat([0.45 * size, 0.85 * size], 12)
    heights = (
        0.25,
        0.5 * size * (0.5 if low_head else 1),
        0.95 * size * (0.6 if low_head else 1),
    )
    head = np.vstack(
        [
            points_at(
                radius * np.cos(angle),
                radius * np.sin(angle),
                np.full(24, face + direction * height),
            )
            for height in heights
        ]
    )
    return {
        other.part.id
        for other, (low, high), mesh in zip(assembly.instances, assembly.boxes, assembly.meshes)
        if np.all(head.max(0) >= low) and np.all(head.min(0) <= high) and inside(head, *mesh).any()
    }


# ---- pairing holes with threads ----
def holes(word):
    """Every hole whose label carries this word after its size: clear, tapped."""
    found = []
    for index, instance in enumerate(assembly.instances):
        for step, op in enumerate(instance.part.ops):
            match = re.search(rf"M(\d) {word}", op.label)
            if not op.cut or not match:
                continue
            for number, (u, v) in enumerate(hole_centres(op)):
                start, end = hole_points(op, instance, u, v, (op.lo, op.hi))
                length = np.linalg.norm(end - start)
                found.append(
                    Hole(
                        instance.part.id,
                        instance.frame,
                        op.label,
                        int(match[1]),
                        start,
                        (end - start) / length,
                        length,
                        index,
                        (instance.part.id, step, number),
                    )
                )
    return found


def mates(hole, others):
    """Those of the other holes, on other parts, that are coaxial with this one and touch it end to end."""
    to_start = np.array([other.start for other in others]) - hole.start
    cosine = np.array([other.direction for other in others]) @ hole.direction
    start = to_start @ hole.direction  # along the axis of this hole
    end = start + cosine * [other.length for other in others]
    off_axis = np.linalg.norm(to_start - start[:, None] * hole.direction, axis=1)
    matches = (
        (np.array([other.size for other in others]) == hole.size)
        & (np.abs(cosine) > 0.9999)
        & (off_axis < 0.3)
        & (np.maximum(start, end) > -2)
        & (np.minimum(start, end) < hole.length + 2)
    )
    found = [others[i] for i in np.flatnonzero(matches)]
    return [other for other in found if other.instance != hole.instance]


def unmatched():
    """{problem: {hole: how many}} for holes and threads that do not meet."""
    clear, tapped = holes("clear"), holes("tapped")
    no_thread, facing_thread, no_screw = {}, {}, {}

    def count(counts, hole):
        if build.is_repeat(assembly.instances[hole.instance]):
            return
        text = f"{hole.part_id} {hole.frame}: {hole.label}"
        counts[text] = counts.get(text, 0) + 1

    for hole in clear:
        if not mates(hole, tapped):
            count(no_thread, hole)
    for hole in tapped:
        if mates(hole, clear):
            continue
        count(facing_thread if mates(hole, tapped) else no_screw, hole)
    return {
        "clear hole without thread": no_thread,
        "thread facing thread": facing_thread,
        "thread without screw": no_screw,
    }


# ---- screw lengths ----
class Wall(NamedTuple):
    """The solid wall of a hole. Distances are along the hole from its start, mm."""

    first: float
    last: float
    is_blind: bool  # closed at one end


walls = {}  # {hole key: Wall, or None without any wall}, filled by measure_walls()


def measure_wall(hole):
    if "countersunk" in hole.label:
        radius = hole.size + 0.3
    else:
        radius = hole.size / 2 + 0.95
    side = np.cross(hole.direction, [1, 0, 0] if abs(hole.direction[0]) < 0.9 else [0, 1, 0])
    side /= np.linalg.norm(side)
    other_side = np.cross(hole.direction, side)
    depths = np.arange(0.05, hole.length, 0.1)
    along = hole.start + depths[:, None] * hole.direction
    mesh = assembly.meshes[hole.instance]
    samples = [
        inside(along + radius * (side * np.cos(angle) + other_side * np.sin(angle)), *mesh)
        for angle in np.arange(8) * np.pi / 4
    ]
    # Some sides of the wall may be cut away: take the side with the most material.
    solid = depths[max(samples, key=np.sum)]
    if not len(solid):
        return None
    beyond_ends = hole.start + np.array([[-0.3], [hole.length + 0.3]]) * hole.direction
    is_blind = bool(inside(beyond_ends, *mesh).any())
    return Wall(round(solid[0] - 0.05, 1), round(solid[-1] + 0.05, 1), is_blind)


def measure_walls(found):
    """Measure the wall of every different hole, several at a time."""
    different = {hole.key: hole for hole in found}
    with ProcessPoolExecutor(WORKERS, initializer=load_assembly) as pool:
        walls.update(zip(different, pool.map(measure_wall, different.values(), chunksize=8)))


class Fit(NamedTuple):
    """The stock screw for a joint."""

    length: int  # mm
    engaged: float  # mm of thread in use
    washer: float  # mm of washers under the head


def fitting_screw(size, wall, grip, dead):
    """The longest stock screw that fits a thread under the grip.

    One size up if that would engage less than 0.75 d, or less than a shallow thread allows.
    dead: mm of clear hole that a motor's screws pass first.
    """
    usable = wall.last - wall.first - dead
    grip += dead
    longest = grip + min(usable - 0.3, 2 * size)
    shorter = [length for length in STOCK_LENGTHS if length <= longest]
    if shorter and shorter[-1] - grip >= min(0.75 * size, usable - 0.5):
        return Fit(shorter[-1], shorter[-1] - grip, 0)

    length = STOCK_LENGTHS[len(shorter)]
    # In a blind hole washers take up what is too long, in half millimetres.
    washer = max(0, np.ceil(2 * (length - grip - usable + 0.3)) / 2) if wall.is_blind else 0
    return Fit(length, min(length - grip - washer, usable), washer)


# ---- one screw for every joint ----
class Joint(NamedTuple):
    """One screw: what it goes through, and where its head sits."""

    hole: Hole  # the one under the head
    thread: Hole  # or the hole at the nut
    grip: float  # mm
    fit: Fit
    seat: np.ndarray  # under the head, in world space
    outward: np.ndarray  # from the seat towards the head


CROSS_BOLT_LENGTH = 160  # mm, through the column foot, with a nut


def stack_on(thread, clear):
    """Every clear hole that a screw in this thread passes, through one part after another.

    Only a motor holds a part of another link. Without that rule the pads of a closed gripper,
    which line up, would share their screws.
    """
    if thread.part_id not in components.MOTORS:
        link = build.link_of(thread.frame)
        clear = [hole for hole in clear if build.link_of(hole.frame) == link]
    stack, frontier = [], [thread]
    while frontier:
        following = [
            hole
            for reached in frontier
            for hole in mates(reached, clear)
            if not any(hole is known for known in stack)
        ]
        frontier = []
        for hole in following:
            if not any(hole is known for known in frontier):
                frontier.append(hole)
        stack += frontier
    return stack


def ends_along(hole, origin, direction):
    """Both ends of the solid wall of a hole, in mm along an axis from an origin, lowest first."""
    wall = walls[hole.key]
    if wall is None:
        return None
    points = [hole.start + depth * hole.direction for depth in (wall.first, wall.last)]
    return sorted(float((point - origin) @ direction) for point in points)


def joints_at(thread, clear):
    """The joints that end in one thread: at most one from each side."""
    stack = stack_on(thread, clear)
    if not stack:
        return []
    own = ends_along(thread, thread.start, thread.direction)
    if own is None:
        return []
    found = []
    for sign in (1, -1):
        mouth = own[1] if sign > 0 else own[0]
        beyond = []  # (distance of the seat past the mouth, hole)
        for hole in stack:
            ends = ends_along(hole, thread.start, thread.direction)
            if ends is None:
                continue
            distance = sign * ((ends[1] if sign > 0 else ends[0]) - mouth)
            if distance > 0.3:
                beyond.append((distance, hole))
        if not beyond:
            continue
        grip, hole = max(beyond, key=lambda pair: pair[0])
        is_motor = "body mount" in thread.label
        dead = components.MOTORS[thread.part_id].rear.clear_depth if is_motor else 0
        fit = fitting_screw(thread.size, walls[thread.key], round(grip, 1), dead)
        seat = thread.start + (mouth + sign * grip) * thread.direction
        found.append(Joint(hole, thread, round(grip, 1), fit, seat, sign * thread.direction))
    return found


def cross_bolts(clear):
    """The bolts through the column and its foot, which have nuts instead of threads."""
    found = []
    for hole in clear:
        if "cross bolt" not in hole.label or hole.part_id != "TS-03":
            continue
        wall = walls[hole.key]
        seat = hole.start + wall.last * hole.direction
        grip = round(wall.last - wall.first, 1)
        fit = Fit(CROSS_BOLT_LENGTH, 0, 0)
        found.append(Joint(hole, hole, grip, fit, seat, hole.direction))
    return found


def all_joints():
    """A Joint for every screw on the robot."""
    load_assembly()
    clear, threads = holes("clear"), holes("tapped")
    measure_walls(clear + threads)
    found = [joint for thread in threads for joint in joints_at(thread, clear)]
    # Two threads can lie on one axis: the screw belongs to the nearest.
    by_seat = {}
    for joint in sorted(found, key=lambda joint: -joint.grip):
        by_seat[tuple(np.round(joint.seat, 0) + 0.0), tuple(np.round(joint.outward) + 0.0)] = joint
    return [*by_seat.values(), *cross_bolts(clear)]


def obstructed(joints):
    """Screws that run into a part: {(part under the head, its label, part in the way): how many}."""
    angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    found = {}
    for joint in joints:
        size, length = joint.hole.size, joint.fit.length - joint.fit.washer
        side = np.cross(joint.outward, [1, 0, 0] if abs(joint.outward[0]) < 0.9 else [0, 1, 0])
        side /= np.linalg.norm(side)
        other_side = np.cross(joint.outward, side)
        # Just inside the thread's root, as the screws are drawn.
        radius = 0.9 * screws.ROOT_RADIUS[size]
        depths = np.append(np.arange(0.5, length, 1.0), length - 0.1)
        ring = radius * (np.cos(angles)[:, None] * side + np.sin(angles)[:, None] * other_side)
        points = (joint.seat - depths[:, None, None] * joint.outward + ring).reshape(-1, 3)
        for instance, (low, high), mesh in zip(assembly.instances, assembly.boxes, assembly.meshes):
            is_near = np.all(points.max(0) >= low) and np.all(points.min(0) <= high)
            if is_near and inside(points, *mesh).any():
                key = f"{joint.hole.part_id}: {joint.hole.label}, runs into {instance.part.id}"
                found[key] = found.get(key, 0) + 1
    return found


def head_kind(joint):
    label = joint.hole.label
    if "countersunk" in label:
        return "countersunk"
    return "low" if "low head" in label else "socket"


def write_screws(joints):
    """Save where every screw sits, in the frame of the part under its head. The mirrored arm follows by itself."""
    kinds = {}
    for joint in joints:
        frame = joint.hole.frame
        if frame.endswith("_R"):
            continue
        rotation, position = assembly.world[frame]
        seat = rotation.T @ (joint.seat + joint.fit.washer * joint.outward - position)
        outward = rotation.T @ joint.outward
        screw = screws.Screw(joint.hole.size, joint.fit.length, head_kind(joint))
        place = [
            frame.removesuffix("_L"),
            [round(float(x), 2) + 0.0 for x in seat],
            [round(float(x), 5) + 0.0 for x in outward],
        ]
        kinds.setdefault(screw, []).append(place)
    records = [
        dict(**screw._asdict(), places=sorted(places)) for screw, places in sorted(kinds.items())
    ]
    with open(screws.PLACEMENTS, "w") as file:
        json.dump(records, file, indent=None, separators=(",", ":"))
        file.write("\n")


class ScheduleLine(NamedTuple):
    """One line of the screw schedule: joints that take the same screw between the same parts."""

    part_id: str
    label: str
    mate: str
    size: str
    quantity: int  # on the whole robot
    grip: float  # mm
    length: str


def schedule():
    """A ScheduleLine for every kind of screwed joint."""
    lines = {}
    for joint in all_joints():
        hole, fit = joint.hole, joint.fit
        has_nut = joint.thread is hole
        length = (
            f"{fit.length} with nut" if has_nut else f"{fit.length} (engages {fit.engaged:.1f})"
        )
        if fit.washer:
            length = f"{fit.length} with {fit.washer:g} washer (engages {fit.engaged:.1f})"
        mate = "nut" if has_nut else joint.thread.part_id
        label = hole.label.split(", slot for")[0]
        key = hole.part_id, label, mate, length
        line = lines.get(key)
        if line is None:
            line = ScheduleLine(hole.part_id, label, mate, f"M{hole.size}", 0, joint.grip, length)
        lines[key] = line._replace(quantity=line.quantity + 1)
    return list(lines.values())


def main():
    build.build()
    load_assembly()
    checked = [
        index
        for index, instance in enumerate(assembly.instances)
        if not build.is_repeat(instance) and any("clear" in op.label for op in instance.part.ops)
    ]
    hole_count = sum(
        len(hole_centres(op))
        for index in checked
        for op in assembly.instances[index].part.ops
        if re.search(CLEAR_HOLE, op.label)
    )
    joints = all_joints()
    write_screws(joints)
    with ProcessPoolExecutor(WORKERS, initializer=load_assembly) as pool:
        results = pool.map(blocked_holes, checked)
        blocked = [hole for found in results for hole in found]
    problems = unmatched()
    too_long = obstructed(joints)

    with open(OUTPUT, "w") as file:
        report = dict(
            holes=hole_count,
            screws=len(joints),
            blocked=blocked,
            no_thread=problems,
            runs_into=too_long,
        )
        json.dump(report, file, indent=1)
    print("clearance holes", hole_count, "blocked", len(blocked), "screws", len(joints))
    for hole in blocked:
        print(*hole)
    for problem, counts in {**problems, "screw runs into a part": too_long}.items():
        print(problem + ":", *[f"{n} x {hole}" for hole, n in counts.items()], sep="\n  ")


if __name__ == "__main__":
    main()
