"""Interference in the zero pose with the lift fully up: boolean-intersect every pair of placed solids whose boxes overlap.

python interfere.py               every pair; writes the result to ../analysis/interference.json
python interfere.py CM-03 CM-04   only the pairs with these parts in them; the stored result is kept
"""

import itertools
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import build
import robot
import screws
from dsl import forma

# Pairs that are meant to share volume in the CAD: press fits, meshing teeth, belts on teeth.
INTENDED = [
    ("BL-", "UA-0"),
    ("BL-", "FA-05"),
    ("BL-", "WR-03"),
    ("BL-LIFT", "TS-"),
    ("GR-03", "GR-04"),
    ("BL-STEER", "CM-0"),
]
MIN_BOX_OVERLAP = 0.05  # mm, for a pair to be worth a test
REPORTED_VOLUME = 5  # mm3
NOT_TESTED = ("W-", "CH-", screws.PREFIX)
OUTPUT = "../analysis/interference.json"


def euler_angles(rotation):
    """XYZ Euler angles in degrees: the reverse of dsl.euler."""
    y = -np.arcsin(np.clip(rotation[2, 0], -1, 1))
    if abs(rotation[2, 0]) < 0.9999:
        x = np.arctan2(rotation[2, 1], rotation[2, 2])
        z = np.arctan2(rotation[1, 0], rotation[0, 0])
    else:  # gimbal lock: x and z turn about the same axis
        x, z = np.arctan2(-rotation[1, 2], rotation[1, 1]), 0.0
    angles = np.degrees([x, y, z])
    assert np.allclose(build.euler(angles), rotation, atol=1e-6)
    return angles


def placed_source(instance, world, name):
    """Forma source of one instance in world space, as a solid with this name."""
    frame_rotation, frame_position = world[instance.frame]
    angles = euler_angles(frame_rotation @ instance.rotation)
    x, y, z = frame_rotation @ instance.offset + frame_position
    source = (
        forma(instance.part)
        .replace("_t", f"_{name}t")
        .replace("p = p |", f"{name} = {name} |")
        .replace("\np = ", f"\n{name} = ")
    )
    mirror = " | mirror(y)" if instance.mirrored else ""
    turn = "rot({:.6f},{:.6f},{:.6f})".format(*angles)
    return source + f"{name} = {name}{mirror} | {turn} | move({x:.5f},{y:.5f},{z:.5f})\n"


def shared_volume(first, second, world, file_name):
    """Volume that two instances share, mm3. NaN if Forma could not tell."""
    path = os.path.join(build.WORK_DIR, f"{file_name}.forma")
    with open(path, "w") as file:
        file.write(placed_source(first, world, "aa"))
        file.write(placed_source(second, world, "bb"))
        file.write("cc = intersect(aa, bb)\n")
    command = ["node", build.FORMA, "eval", "--unit", "mm", "--no-strict", "--json", path]
    result = subprocess.run(command, capture_output=True, text=True)
    os.remove(path)
    try:
        return abs(build.forma_parts(result.stdout)["cc"]["volume"])
    except Exception:
        nothing_shared = "empty" in (result.stdout + result.stderr).lower()
        return 0.0 if nothing_shared else math.nan


def is_intended(first_id, second_id):
    return any(
        (first_id.startswith(a) and second_id.startswith(b))
        or (second_id.startswith(a) and first_id.startswith(b))
        for a, b in INTENDED
    )


def overlapping_boxes(instances, solids, world):
    """Index pairs of the instances whose bounding boxes overlap."""
    boxes = []
    for instance in instances:
        vertices = build.placed_vertices(solids[instance.part.id].vertices, world, instance)
        boxes.append((vertices.min(0), vertices.max(0)))
    pairs = []
    for i, j in itertools.combinations(range(len(instances)), 2):
        (low_i, high_i), (low_j, high_j) = boxes[i], boxes[j]
        if np.all(np.minimum(high_i, high_j) - np.maximum(low_i, low_j) > MIN_BOX_OVERLAP):
            pairs.append((i, j))
    return pairs


def tested_instances():
    """Everything but the right arm, the cables, which harness_check.py covers, and the screws, which fasteners.py covers.

    All four wheel corners are in, because each has different neighbours.
    """
    return [
        instance
        for instance in build.instances()
        if not instance.frame.endswith("_R") and not instance.part.id.startswith(NOT_TESTED)
    ]


def main():
    only = set(sys.argv[1:])
    solids = build.build()
    world = build.pose({"lift": robot.LIFT_TRAVEL})
    instances = tested_instances()
    pairs = overlapping_boxes(instances, solids, world)
    if only:
        pairs = [(i, j) for i, j in pairs if {instances[i].part.id, instances[j].part.id} & only]
    print("pairs", len(pairs))

    def test(pair):
        i, j = pair
        return shared_volume(instances[i], instances[j], world, f"pair{i}_{j}")

    with ThreadPoolExecutor(14) as pool:
        volumes = list(pool.map(test, pairs))

    # The ones Forma could not work out first, then the largest.
    results = sorted(
        zip(pairs, volumes), key=lambda result: -1e9 if math.isnan(result[1]) else -result[1]
    )
    overlaps = []
    for (i, j), volume in results:
        if volume < REPORTED_VOLUME:
            continue
        first, second = instances[i], instances[j]
        overlaps.append(
            dict(
                a=first.part.id,
                a_link=first.frame,
                b=second.part.id,
                b_link=second.frame,
                mm3=round(volume, 1),
                intended=is_intended(first.part.id, second.part.id),
            )
        )
    for overlap in overlaps:
        mark = "fit " if overlap["intended"] else "****"
        print(mark, *(overlap[key] for key in ("a", "a_link", "b", "b_link", "mm3")))
    if not only:
        with open(OUTPUT, "w") as file:
            json.dump(dict(pairs_tested=len(pairs), overlaps=overlaps), file, indent=1)


if __name__ == "__main__":
    main()
