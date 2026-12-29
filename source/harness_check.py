"""Checks the wiring against the metal and the joints, and writes the cable cutting list.

1. Every cable at joint zero: how deep, if at all, its centre line comes closer to another part than its own radius.
2. Every joint loop over the full joint range: length needed, and tightest bend.
3. The cable chain over the full lift travel.
"""

import csv
import json
import math
from typing import NamedTuple

import numpy as np
import trimesh

import build
import harness
import kinematics
import robot
from dsl import LEAST_BEND, bend_radii, curve, distances_along
from fasteners import inside

ALLOWED_PRESS = 0.8  # mm a soft cable may press into a neighbour before it counts
CABLE_END = 12.0  # mm of each end left out: that is the plug, clamp or splice
SMALL_MESH = 400  # triangles, below which testing every one is quickest
CUTTING_LIST = "../reference/harness.csv"
OUTPUT = "../analysis/harness.json"


def joint_range(joint):
    """Lowest and highest angle of a joint that has a loop, in degrees."""
    if joint[0] == "j" and joint[1:].isdigit():
        return np.degrees(kinematics.LIMITS[int(joint[1:]) - 1])
    return robot.JOINT_RANGE[joint]


def cable_curve(path, radius):
    """The curve a cable takes through its points."""
    return curve(path, bend=LEAST_BEND * radius)


# ---- clashes ----
class Metal(NamedTuple):
    """A placed part that a cable must stay clear of, in world axes."""

    part_id: str
    link: str
    vertices: np.ndarray
    triangles: np.ndarray


class Clash(NamedTuple):
    depth: float  # mm the cable reaches into the part
    cable: str
    part_id: str
    cable_link: str
    part_link: str
    point: list


def distances_to(metal, points):
    """Distance of each point to the surface of a part: negative inside it."""
    mesh = trimesh.Trimesh(metal.vertices, metal.triangles, process=False)
    if len(metal.triangles) < SMALL_MESH:
        _, distances, _ = trimesh.proximity.closest_point_naive(mesh, points)
    else:
        _, distances, _ = trimesh.proximity.ProximityQuery(mesh).on_surface(points)
    return np.where(inside(points, metal.vertices, metal.triangles), -distances, distances)


def sort_instances(world):
    """The placed parts, without the right arm, as (metal, cables). Clamps are neither."""
    metal, cables = [], []
    for instance in build.instances():
        part_id = instance.part.id
        if instance.frame.endswith("_R"):
            continue
        if part_id.startswith(("W-", "CH-")):
            if "CLAMP" not in part_id:
                cables.append(instance)
            continue
        vertices, triangles = build.load_mesh(part_id)
        vertices = build.placed_vertices(vertices, world, instance)
        metal.append(Metal(part_id, instance.frame, vertices, triangles))
    return metal, cables


def find_clashes():
    """Where a cable presses into a part: the deepest point of each pair, deepest pair first."""
    world = build.pose({"lift": robot.LIFT_TRAVEL})
    metal, cables = sort_instances(world)
    boxes = [(m.vertices.min(0), m.vertices.max(0)) for m in metal]
    deepest = {}
    for cable in cables:
        for op in cable.part.ops:
            path, radius = op.data
            points = cable_curve(path, radius)
            along = distances_along(points)
            points = points[(along > CABLE_END) & (along < along[-1] - CABLE_END)]
            if not len(points):
                continue
            points = build.placed_vertices(points, world, cable)
            for other, (low, high) in zip(metal, boxes):
                is_near = np.all((points > low - radius) & (points < high + radius), 1)
                if not is_near.any():
                    continue
                near = points[is_near]
                distances = distances_to(other, near)
                closest = distances.argmin()
                depth = radius - distances[closest]
                pair = cable.part.id, other.part_id
                if depth > ALLOWED_PRESS and (pair not in deepest or depth > deepest[pair].depth):
                    deepest[pair] = Clash(
                        round(float(depth), 1),
                        *pair,
                        cable.frame,
                        other.link,
                        near[closest].round(0).tolist(),
                    )
    return sorted(deepest.values(), reverse=True)


# ---- lengths ----
def length(name):
    """Length in mm of a run, a joint loop, or the cable chain ("lift")."""
    if name in harness.LOOPS:
        return harness.loop_length(name, *joint_range(name))
    if name == "lift":
        return harness.CHAIN_LENGTH
    run = harness.RUNS[name]
    steps = np.diff(cable_curve(run.points, run.radius), axis=0)
    return float(np.linalg.norm(steps, axis=1).sum())


def loop_table():
    rows = []
    for joint, loop in harness.LOOPS.items():
        limits = joint_range(joint)
        rows.append(
            dict(
                joint=joint,
                range_deg=[round(float(angle)) for angle in limits],
                cut_length_mm=round(harness.loop_length(joint, *limits)),
                widest_wrap_deg=round(float(harness.widest_wrap(joint, *limits))),
                bend_radius_mm=loop.radius,
                bundle_mm=2 * loop.bundle,
            )
        )
    return rows


def write_cutting_list():
    """Write one row for each circuit. Returns {circuit: (route length, cut length)} in mm."""
    lengths = {}
    with open(CUTTING_LIST, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "circuit",
                "from",
                "to",
                "conductors",
                "fuse",
                "connector",
                "route",
                "route length mm",
                "cut length mm",
            ]
        )
        for name, circuit in harness.CIRCUITS.items():
            route_length = sum(length(section) for section in circuit.route)
            # 5 % spare and 100 mm for the ends, rounded up to 50 mm.
            cut_length = int(math.ceil((route_length * 1.05 + 100) / 50) * 50)
            lengths[name] = round(route_length), cut_length
            *ends_and_wire, route = circuit
            writer.writerow([name, *ends_and_wire, " > ".join(route), *lengths[name]])
    return lengths


# ---- report ----
def tightest_bend():
    """(run, bend radius in bundle radii) of the run that bends the most."""
    bends = {}
    for name, run in harness.RUNS.items():
        radii = bend_radii(cable_curve(run.points, run.radius))
        bends[name] = round(float(radii.min() / run.radius), 1)
    return min(bends.items(), key=lambda item: item[1])


def main():
    build.build()
    clashes = find_clashes()
    loops = loop_table()
    lengths = write_cutting_list()

    print("tightest bend, in bundle radii:", tightest_bend())
    for clash in clashes:
        print(*clash)
    print(len(clashes), "clashes")
    for row in loops:
        print(row)
    lowest = [round(min(z for _, _, z in harness.chain_path(lift))) for lift in (0, 260, 520)]
    print("chain lowest point", lowest, "mm; length", round(harness.CHAIN_LENGTH))
    for name, (route_length, cut_length) in lengths.items():
        print(name, route_length, cut_length)
    with open(OUTPUT, "w") as file:
        json.dump(dict(clashes=clashes, loops=loops), file, indent=1)


if __name__ == "__main__":
    main()
