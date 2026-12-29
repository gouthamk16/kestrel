"""Zero-pose screw checks: every clearance hole needs a coaxial thread, and room for the head at one end."""

import json
import re
from concurrent.futures import ProcessPoolExecutor
from typing import NamedTuple

import numpy as np

import build
import components
import robot
from dsl import AXES, centres

STOCK_LENGTHS = (4, 5, 6, 8, 10, 12, 14, 16, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90, 100)  # mm
CLEAR_HOLE = r"M(\d) clear"  # how the labels of the part table name a screw's hole
OUTPUT = "../analysis/fasteners.json"


class Assembly(NamedTuple):
    """The robot in its zero pose with the lift up. One entry per instance in each list."""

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


assembly = None  # filled by load_assembly(), once in every process


def load_assembly():
    global assembly
    world = build.pose({"lift": robot.LIFT_TRAVEL})
    instances = build.unique_instances()
    meshes = []
    for instance in instances:
        vertices, triangles = build.load_mesh(instance.part.id)
        meshes.append((build.placed_vertices(vertices, world, instance), triangles))
    boxes = [(vertices.min(0), vertices.max(0)) for vertices, _ in meshes]
    assembly = Assembly(world, instances, boxes, meshes)


# ---- geometry ----
def inside(points, vertices, triangles):
    """Which points lie inside a closed mesh: those whose ray leaves it an odd number of times."""
    ray = np.array([0.0123, 0.0217, 1.0])  # slightly skewed, to miss edges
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
        if not (op.kind == "cyl" and op.cut and match) or "countersunk" in op.label:
            continue
        size = int(match[1])
        for centre in centres(op):
            problem = _head_problem(op, size, centre, instance, assembly.meshes[index])
            if problem:
                rounded = [round(x, 1) for x in centre]
                blocked.append((part.id, instance.frame, op.label, rounded, problem))
    return blocked


def _head_problem(op, size, centre, instance, mesh):
    """Why no screw head fits on this hole, or None."""
    radius = op.data[2]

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
        for op in instance.part.ops:
            match = re.search(rf"M(\d) {word}", op.label)
            if op.kind != "cyl" or not op.cut or not match:
                continue
            for u, v in centres(op):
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
def material_length(hole):
    """Length of material around a hole, mm."""
    if "countersunk" in hole.label:
        radius = hole.size + 0.3
    else:
        radius = hole.size / 2 + 0.95
    side = np.cross(hole.direction, [1, 0, 0] if abs(hole.direction[0]) < 0.9 else [0, 1, 0])
    side /= np.linalg.norm(side)
    other_side = np.cross(hole.direction, side)
    along = hole.start + np.arange(0.05, hole.length, 0.1)[:, None] * hole.direction
    mesh = assembly.meshes[hole.instance]
    samples_inside = (
        inside(along + radius * (side * np.cos(angle) + other_side * np.sin(angle)), *mesh).sum()
        for angle in np.arange(8) * np.pi / 4
    )
    return round(max(samples_inside) * 0.1, 1)


def screw_length(thread, grip, dead=0):
    """Longest stock screw that fits a thread under the grip, as text.

    One size up if that would engage less than 0.75 d, or less than a shallow thread allows.
    dead: mm of clear hole that a motor's screws pass first."""
    size = thread.size
    usable = material_length(thread) - dead
    grip += dead
    longest = grip + min(usable - 0.3, 2 * size)
    fitting = max(i for i, length in enumerate(STOCK_LENGTHS) if length <= longest)
    length = STOCK_LENGTHS[fitting]
    if length - grip >= min(0.75 * size, usable - 0.5):
        return f"{length} (engages {length - grip:.1f})"

    length = STOCK_LENGTHS[fitting + 1]
    just_outside = np.array(
        [
            thread.start - 0.3 * thread.direction,
            thread.start + (thread.length + 0.3) * thread.direction,
        ]
    )
    is_blind = inside(just_outside, *assembly.meshes[thread.instance]).any()
    # In a blind hole washers take up what is too long, in half millimetres.
    washer = max(0, np.ceil(2 * (length - grip - usable + 0.3)) / 2) if is_blind else 0
    with_washer = f"with {washer:g} washer " if washer > 0 else ""
    return f"{length} {with_washer}(engages {min(length - grip - washer, usable):.1f})"


class Joint(NamedTuple):
    """One line of the screw schedule."""

    part_id: str
    label: str
    mate: str
    size: str
    quantity: int  # on the whole robot
    grip: float  # mm
    length: str


def _copies(frame):
    """How often the robot has what is on a frame."""
    if frame.endswith("_L"):
        return 2
    return 4 if frame in ("mount0", "steer0", "wheel0") else 1


def schedule():
    """A Joint for every screwed joint."""
    load_assembly()
    tapped = holes("tapped")
    joints = {}
    for hole in holes("clear"):
        key = (hole.part_id, hole.label, hole.size)
        if key in joints:
            joint = joints[key]
            joints[key] = joint._replace(quantity=joint.quantity + _copies(hole.frame))
            continue
        threads = mates(hole, tapped)
        grip = material_length(hole)
        if threads:
            mate = threads[0].part_id
            dead = (
                components.MOTORS[mate].rear.clear_depth if "body mount" in threads[0].label else 0
            )
            length = screw_length(threads[0], grip, dead)
        else:
            mate = "nut" if "cross" in hole.label else hole.label.split()[0]
            length = "160 with nut"
        joints[key] = Joint(
            hole.part_id, hole.label, mate, f"M{hole.size}", _copies(hole.frame), grip, length
        )
    return [joint for joint in joints.values() if joint.part_id != "TS-04"]


def main():
    build.build()
    load_assembly()
    hole_count = sum(
        len(centres(op))
        for instance in assembly.instances
        for op in instance.part.ops
        if re.search(CLEAR_HOLE, op.label)
    )
    with ProcessPoolExecutor(12, initializer=load_assembly) as pool:
        results = pool.map(blocked_holes, range(len(assembly.instances)))
        blocked = [hole for found in results for hole in found]
    problems = unmatched()

    with open(OUTPUT, "w") as file:
        json.dump(dict(holes=hole_count, blocked=blocked, no_thread=problems), file, indent=1)
    print("clearance holes", hole_count, "blocked", len(blocked))
    for hole in blocked:
        print(*hole)
    for problem, counts in problems.items():
        print(problem + ":", *[f"{n} x {hole}" for hole, n in counts.items()], sep="\n  ")


if __name__ == "__main__":
    main()
