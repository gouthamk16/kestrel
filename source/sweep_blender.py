"""Joint-range collision sweep. Run: blender -b --factory-startup --python sweep_blender.py -- <job> <npz> <out>"""

import json
import os
import sys

import numpy as np
from mathutils.bvhtree import BVHTree

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robot
from build import pose

UP = 520  # mm, the lift at its top


# ---- links ----
def left(*links):
    return [f"{link}_L" for link in links]


FOREARM = left("arm4", "arm5")
HAND = left("arm7", "jawL", "jawR")
CASTERS = [f"steer{i}" for i in range(4)] + [f"wheel{i}" for i in range(4)]
CASTER_MOUNTS = [f"mount{i}" for i in range(4)]


def outer_arm(side):
    """Everything past the shoulder that swings about. side: L or R."""
    links = ("arm3", "arm4", "arm5", "arm6", "arm7", "jawL", "jawR")
    return [f"{link}_{side}" for link in links]


# ---- collision test ----
class Collider:
    def __init__(self, path):
        self.meshes = np.load(path, allow_pickle=True)["data"].item()["mesh"]

    def _tree(self, links, world):
        """The links in world space, as one search tree."""
        all_vertices, all_triangles, count = [], [], 0
        for link in links:
            if link not in self.meshes:
                continue
            vertices, triangles = self.meshes[link]
            rotation, position = world[link]
            all_vertices.append(vertices @ rotation.T + position)
            all_triangles.append(triangles + count)
            count += len(vertices)
        return BVHTree.FromPolygons(
            np.vstack(all_vertices).tolist(), np.vstack(all_triangles).tolist()
        )

    def hit(self, moving, fixed, **joints):
        """Whether two groups of links touch. joints: deg, or mm for the lift and the jaws."""
        world = pose(
            {
                name: value if name == "lift" or "jaw" in name else np.radians(value)
                for name, value in joints.items()
            }
        )
        return len(self._tree(moving, world).overlap(self._tree(fixed, world))) > 0


# ---- sweeps ----
def steps(first, last, step):
    return np.arange(first, last + 0.1, step).tolist()


def sweep_j1(hit):
    body = ["carriage", "torso", *left("shoulder")]
    shoulder = left("arm1", "shoulder")
    arm = left("arm2", "arm3", "arm4")
    return {
        "j1": [(a, hit(left("arm1"), body, left_j1=a, lift=UP)) for a in steps(-180, 180, 7.5)],
        "j2": [
            (a, hit([*arm, "arm5_L"], shoulder, left_j2=a, lift=UP)) for a in steps(-60, 190, 2.5)
        ],
        "j2_j1fwd": [
            (a, hit(arm, [*shoulder, "carriage"], left_j1=90, left_j2=a, lift=UP))
            for a in steps(-60, 190, 5)
        ],
    }


def sweep_j3(hit):
    return {
        "j3": [
            (a, hit(left("arm3", "arm4"), left("arm1", "arm2"), left_j3=a, left_j4=90, lift=UP))
            for a in steps(-180, 180, 7.5)
        ],
        "j4": [
            (a, hit(FOREARM, left("arm2", "arm3"), left_j4=a, lift=UP))
            for a in steps(-20, 150, 2.5)
        ],
    }


def sweep_j45(hit):
    wrist, upper_arm = left("arm5", "arm6"), left("arm2", "arm3")
    return {
        "j45": [
            (j4, j5, hit(wrist, upper_arm, left_j4=j4, left_j5=j5, lift=UP))
            for j4 in steps(80, 135, 5)
            for j5 in steps(-180, 180, 22.5)
        ]
    }


def _sweep_wrist(hit, j6_angles):
    """Rows of (j6, j7, jaw opening, hit)."""
    wrist = [*left("arm6"), *HAND]
    rows = []
    for j6 in j6_angles:
        for j7 in steps(-60, 60, 5):
            for jaw in (0, 45):
                joints = dict(left_j6=j6, left_j7=j7, left_jaw_a=jaw, left_jaw_b=jaw)
                rows.append((j6, j7, jaw, hit(wrist, left("arm5"), lift=UP, **joints)))
    return rows


def sweep_j67a(hit):
    return {
        "j67a": _sweep_wrist(hit, steps(-100, 0, 10)),
        "j7": [(a, hit(HAND, left("arm6"), left_j7=a, lift=UP)) for a in steps(-80, 80, 2.5)],
    }


def sweep_j67b(hit):
    return {"j67b": _sweep_wrist(hit, steps(10, 100, 10))}


def sweep_misc(hit):
    """Casters, lift, head, waist, and the whole arm in its usual poses."""
    carriage = ["carriage", *left("shoulder", "arm1")]
    results = {
        "steer": [
            (a, hit(CASTERS, ["base", *CASTER_MOUNTS], **{f"steer_{i}": a for i in range(4)}))
            for a in steps(0, 360, 7.5)
        ],
        "lift": [
            (z, hit(carriage, ["torso", "base"], left_j1=90, lift=z)) for z in steps(0, UP, 20)
        ],
        "pan": [
            (a, hit(["pan", "tilt"], ["carriage", "torso"], head_pan=a, lift=z))
            for a in steps(-180, 180, 15)
            for z in (0, 300)
        ],
        "tilt": [(a, hit(["tilt"], ["pan", "carriage"], head_tilt=a)) for a in steps(-90, 90, 5)],
    }
    others = ["base", "torso", "carriage", "pan", "tilt", *outer_arm("R")]
    for name, angles in (("ready", robot.READY_POSE), ("stow", robot.STOW_POSE)):
        joints = {
            f"{side}_j{i}": angle for side in ("left", "right") for i, angle in enumerate(angles, 1)
        }
        results[name] = [
            (z, hit(outer_arm("L"), others, **joints, lift=z)) for z in steps(0, UP, 40)
        ]
    results["hang"] = [
        (z, hit(outer_arm("L"), ["base", "torso", "carriage"], lift=z)) for z in steps(0, UP, 20)
    ]
    results["waist"] = [(a, hit(["torso"], ["base"], waist=a)) for a in steps(-180, 180, 15)]
    return results


SWEEPS = {
    "j1": sweep_j1,
    "j3": sweep_j3,
    "j45": sweep_j45,
    "j67a": sweep_j67a,
    "j67b": sweep_j67b,
    "misc": sweep_misc,
}


def main():
    job, meshes_path, output = sys.argv[sys.argv.index("--") + 1 :]
    results = SWEEPS[job](Collider(meshes_path).hit)
    with open(output, "w") as file:
        json.dump(results, file)


if __name__ == "__main__":
    main()
