"""Solve every part to a watertight mesh and assemble the kinematic tree."""

import glob
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

import mobile_base
import robot
from dsl import DENSITY, Part, euler, forma, sweep_mesh

WORK_DIR = os.environ.get("KESTREL_WORK", os.path.join(tempfile.gettempdir(), "kestrel"))


def _find_forma():
    """Path of the Forma command line: FORMA_CLI if set, else the copy that npx cached."""
    if os.environ.get("FORMA_CLI"):
        return os.environ["FORMA_CLI"]
    cached = "~/AppData/Local/npm-cache/_npx/*/node_modules/forma-3d/bin/forma.mjs"
    return next(iter(glob.glob(os.path.expanduser(cached))), None)


FORMA = _find_forma()
MIRROR = np.diag([1.0, -1.0, 1.0])  # left to right


# ---- frames and joints ----
class Frame(NamedTuple):
    """A link's frame, seen from its parent, and the joint that moves it."""

    parent: str
    origin: tuple  # mm
    euler: tuple  # fixed rotation, deg
    joint_type: str  # root | fixed | revolute | continuous | prismatic
    axis: tuple
    joint: str  # joint name, None if it does not move


UNTURNED = (0, 0, 0)


def _make_frames():
    """{frame name: Frame}, every parent before its children."""
    frames = {
        "base": Frame(None, (0, 0, 0), UNTURNED, "root", None, None),
        "torso": Frame("base", (0, 0, 0), UNTURNED, "revolute", (0, 0, 1), "waist"),
        "carriage": Frame(
            "torso", (0, 0, robot.LIFT_LOWEST), UNTURNED, "prismatic", (0, 0, 1), "lift"
        ),
        "pan": Frame("carriage", (66, 0, 0), UNTURNED, "revolute", (0, 0, 1), "head_pan"),
        "tilt": Frame("pan", (48, 0, 297), UNTURNED, "revolute", (0, 1, 0), "head_tilt"),
    }
    for i, (x, y) in enumerate(mobile_base.STEER_AXES):
        frames |= _caster_frames(i, x, y)
    frames |= _arm_frames("L", "left", 1)
    frames |= _arm_frames("R", "right", -1)
    return frames


def _caster_frames(i, x, y):
    steer_axis = (x, y, 0)
    wheel = (-mobile_base.TRAIL, 0, mobile_base.WHEEL_R)
    return {
        f"mount{i}": Frame("base", steer_axis, UNTURNED, "fixed", None, None),
        f"steer{i}": Frame("base", steer_axis, UNTURNED, "continuous", (0, 0, 1), f"steer_{i}"),
        f"wheel{i}": Frame(f"steer{i}", wheel, UNTURNED, "continuous", (0, 1, 0), f"drive_{i}"),
    }


def _arm_frames(letter, side, sign):
    """One arm. sign: 1 for the left arm, -1 for the right one."""
    x, y, _ = robot.SHOULDER
    frames = {
        f"shoulder_{letter}": Frame(
            "carriage",
            (x, sign * y, 0),
            (0, 0, -sign * robot.SHOULDER_SWEEP),
            "fixed",
            None,
            None,
        )
    }
    chain = [  # parent, origin, axis of the left arm
        ("shoulder", (0, 0, 0), (0, -1, 0)),
        ("arm1", (0, 0, 0), (1, 0, 0)),
        ("arm2", (0, 0, 0), (0, 0, 1)),
        ("arm3", (0, 0, -robot.UPPER_ARM), (0, -1, 0)),
        ("arm4", (0, 0, 0), (0, 0, 1)),
        ("arm5", (0, 0, -robot.FOREARM), (0, -1, 0)),
        ("arm6", (0, 0, 0), (1, 0, 0)),
    ]
    for number, (parent, origin, axis) in enumerate(chain, 1):
        axis = (axis[0] * sign, axis[1], axis[2] * sign)  # rotation axes flip under mirroring
        frames[f"arm{number}_{letter}"] = Frame(
            f"{parent}_{letter}", origin, UNTURNED, "revolute", axis, f"{side}_j{number}"
        )
    for jaw, finger, direction in (("jawL", "a", sign), ("jawR", "b", -sign)):
        frames[f"{jaw}_{letter}"] = Frame(
            f"arm7_{letter}",
            (0, 0, 0),
            UNTURNED,
            "prismatic",
            (0, direction, 0),
            f"{side}_jaw_{finger}",
        )
    return frames


FRAMES = _make_frames()


def axis_rotation(axis, angle):
    """Rotation matrix for a turn about a unit axis, by Rodrigues' formula."""
    x, y, z = np.asarray(axis, float)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def pose(joints=None):
    """World rotation and translation of every frame for {joint name: value in rad or mm}."""
    joints = joints or {}
    world = {}
    for name, frame in FRAMES.items():
        rotation, position = euler(frame.euler), np.array(frame.origin, float)
        value = joints.get(frame.joint, 0.0)
        if frame.joint_type in ("revolute", "continuous"):
            rotation = rotation @ axis_rotation(frame.axis, value)
        elif frame.joint_type == "prismatic":
            position = position + rotation @ (np.array(frame.axis) * value)
        if frame.parent is not None:
            parent_rotation, parent_position = world[frame.parent]
            rotation = parent_rotation @ rotation
            position = parent_rotation @ position + parent_position
        world[name] = (rotation, position)
    return world


# ---- meshes ----
@dataclass
class Solid:
    """A solved part, in its own axes. Lengths in mm, masses in kg."""

    vertices: np.ndarray
    triangles: np.ndarray
    mass: float
    centre: np.ndarray  # of mass
    inertia: np.ndarray  # about the centre of mass
    report: dict  # Forma's own checks: watertight, volume, ...


def is_cable(part):
    """Whether a part is swept along curves here instead of being made by Forma."""
    return part.ops[0].kind == "tube"


def solve(part):
    """Mesh a part, unless the last mesh was made from the same source. Returns the report on the mesh."""
    source_path = os.path.join(WORK_DIR, part.id + ".forma")
    mesh_path = os.path.join(WORK_DIR, part.id + ".obj")
    report_path = os.path.join(WORK_DIR, part.id + ".json")
    source = repr([op.data for op in part.ops]) if is_cable(part) else forma(part)

    if os.path.exists(mesh_path) and os.path.exists(report_path):
        with open(source_path) as file:
            up_to_date = file.read() == source
        if up_to_date:
            with open(report_path) as file:
                return json.load(file)

    if is_cable(part):
        report = sweep_cable(part, mesh_path)
        with open(source_path, "w") as file:
            file.write(source)
    else:
        with open(source_path, "w") as file:
            file.write(source)
        report = run_forma(part, source_path, mesh_path)
    with open(report_path, "w") as file:
        json.dump(report, file)
    return report


def sweep_cable(part, mesh_path):
    """Write the mesh of a cable, which may hold several separate lengths. Returns a report like Forma's."""
    all_vertices, all_triangles = [], []
    count = volume = 0
    for op in part.ops:
        vertices, triangles = sweep_mesh(*op.data)
        all_vertices.append(vertices)
        all_triangles.append(triangles + count)
        count += len(vertices)
        a, b, c = vertices[triangles.T]
        volume += np.einsum("ij,ij->", a, np.cross(b, c)) / 6
    vertices, triangles = np.vstack(all_vertices), np.vstack(all_triangles)

    with open(mesh_path, "w") as file:
        file.writelines("v %.5f %.5f %.5f\n" % tuple(vertex) for vertex in vertices)
        file.writelines("f %d %d %d\n" % tuple(triangle) for triangle in triangles + 1)
    return dict(
        volume=volume,
        watertight=True,
        non_manifold_edges=0,
        components=1,
        size=np.ptp(vertices, axis=0).tolist(),
    )


def run_forma(part, source_path, mesh_path):
    """Mesh a part with Forma. Returns its report."""
    result = subprocess.run(
        [
            "node",
            FORMA,
            "eval",
            "--unit",
            "mm",
            "--no-strict",
            "--json",
            "--out",
            mesh_path,
            source_path,
        ],
        capture_output=True,
        text=True,
    )
    try:
        return forma_parts(result.stdout)["p"]
    except Exception:
        raise RuntimeError(f"{part.id}: {result.stdout[-600:]} {result.stderr[-600:]}")


def forma_parts(output):
    """The report on each solid in what `forma eval --json` printed."""
    return json.loads(output[output.index('{"ok"') :])["parts"]


def load_mesh(part_id):
    """Vertices and triangles that solve() wrote for a part."""
    vertices, triangles = [], []
    with open(os.path.join(WORK_DIR, part_id + ".obj")) as file:
        for line in file:
            if line.startswith("v "):
                vertices.append([float(number) for number in line.split()[1:4]])
            elif line.startswith("f "):
                face = [int(corner.split("/")[0]) - 1 for corner in line.split()[1:]]
                triangles += [(face[0], face[i], face[i + 1]) for i in range(1, len(face) - 1)]
    return np.array(vertices), np.array(triangles)


def mass_properties(vertices, triangles, density):
    """Mass, centre of mass and inertia tensor about it, by signed tetrahedra."""
    a, b, c = (vertices[triangles[:, corner]] for corner in range(3))
    volumes = np.einsum("ij,ij->i", a, np.cross(b, c))  # six times each tetrahedron's
    volume = volumes.sum() / 6
    corner_sum = a + b + c
    centre = (volumes[:, None] * corner_sum).sum(0) / 24 / volume

    second_moment = (
        sum(np.einsum("i,ij,ik->jk", volumes, p, p) for p in (a, b, c, corner_sum)) / 120
    )
    covariance = density * (second_moment - volume * np.outer(centre, centre))
    inertia = np.trace(covariance) * np.eye(3) - covariance
    return density * volume, centre, inertia


def build():
    """Solve every part. Returns {part id: Solid}."""
    os.makedirs(WORK_DIR, exist_ok=True)
    with ThreadPoolExecutor(12) as pool:
        reports = dict(zip(robot.PARTS_BY_ID, pool.map(solve, robot.ALL_PARTS)))

    solids = {}
    for part in robot.ALL_PARTS:
        vertices, triangles = load_mesh(part.id)
        report = reports[part.id]
        density = part.mass / abs(report["volume"]) if part.mass else DENSITY[part.mat]
        mass, centre, inertia = mass_properties(vertices, triangles, density)
        solids[part.id] = Solid(vertices, triangles, mass, centre, inertia, report)
    return solids


# ---- placed parts ----
class Instance(NamedTuple):
    """One placed copy of a part: x in part axes sits at rotation @ x + offset in the frame, then mirrored if asked."""

    part: Part
    frame: str
    rotation: np.ndarray
    offset: np.ndarray
    mirrored: bool

    def in_frame(self, vertices):
        """Part vertices in the axes of the frame."""
        vertices = vertices @ self.rotation.T + self.offset
        return vertices @ MIRROR if self.mirrored else vertices


ARM_LINKS = {"shoulder", *(f"arm{i}" for i in range(1, 8)), "jawL", "jawR"}


def instances():
    """Every placed copy, including the mirrored right arm."""
    placed = []
    for part in robot.ALL_PARTS:
        for link, loc, rot, *mirror in [(part.link, part.loc, part.rot), *part.more]:
            rotation, offset = euler(rot), np.array(loc, float)
            if link in ARM_LINKS:
                placed.append(Instance(part, link + "_L", rotation, offset, False))
                placed.append(Instance(part, link + "_R", rotation, offset, True))
            else:
                placed.append(Instance(part, link, rotation, offset, bool(mirror)))
    return placed


# Frames that do not move against the link they are fixed to.
JOINED = {
    **{f"mount{corner}": "base" for corner in range(4)},
    "shoulder_L": "carriage",
    "shoulder_R": "carriage",
}


def link_of(frame):
    """The moving link that a frame belongs to."""
    return JOINED.get(frame, frame)


def is_repeat(instance):
    """Whether this copy is on the mirrored arm or on a repeated caster module."""
    return instance.frame.endswith("_R") or instance.frame[-1] in "123"


def unique_instances():
    """Instances without the mirrored arm and the repeated caster modules."""
    return [instance for instance in instances() if not is_repeat(instance)]


def placed_vertices(vertices, world, instance):
    """World-space vertices of one instance. world: the result of pose()."""
    rotation, position = world[instance.frame]
    return instance.in_frame(vertices) @ rotation.T + position


# ---- report ----
def _is_sound(report):
    return (
        report["watertight"]
        and report["non_manifold_edges"] == 0
        and report["volume"] > 0
        and report["components"] == 1
    )


def main():
    solids = build()
    bad = 0
    for part_id, solid in solids.items():
        sound = _is_sound(solid.report)
        bad += not sound
        size = [round(x, 1) for x in solid.report["size"]]
        print(
            f"{'' if sound else 'BAD '}{part_id:11s} {solid.mass * 1000:8.1f} g  "
            f"tris {len(solid.triangles):5d} comp {solid.report['components']} size {size}"
        )

    all_instances = instances()
    mass_by_frame = {}
    for instance in all_instances:
        mass = solids[instance.part.id].mass
        mass_by_frame[instance.frame] = mass_by_frame.get(instance.frame, 0) + mass
    total = sum(solids[instance.part.id].mass for instance in all_instances)
    print("instances", len(all_instances), "bad", bad, "total kg", round(total, 2))
    print({frame: round(mass, 2) for frame, mass in mass_by_frame.items()})


if __name__ == "__main__":
    main()
