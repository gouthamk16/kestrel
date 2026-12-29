"""Writes assets/kestrel.xml (MuJoCo) and its meshes from the design source. Run with the main Python, from sim/."""

import os
import sys
import xml.etree.ElementTree as ET
from typing import NamedTuple

import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source"))
import build
import performance
import robot
from cables import capsules
from draw import PART_COLORS
from export import joint_limits, quaternion, shaded_mesh

OUT = "assets"
# How each part colour looks: (metallic, roughness).
FINISH = {
    "alu": (0.95, 0.38),
    "dark": (0.75, 0.45),
    "steel": (1, 0.28),
    "shell": (0, 0.42),
    "rubber": (0, 0.85),
    "motor": (0.6, 0.42),
    "accent": (0, 0.5),
    "red": (0, 0.35),
    "clear": (0, 0.1),
    "cable": (0, 0.6),
    "loop": (0, 0.6),
    "chain": (0, 0.7),
}
CLEAR_OPACITY = 0.35
# Parts without a contact hull: flexible, enclosed or given as exact boxes.
NO_HULL = (
    *("W-", "CH-", "BL-", "BR-", "EL-", "RL-", "SP-", "BS-", "CM-", "SC-"),
    *("GR-06", "GR-07", "TS-01", "TS-02", "TS-13", "TS-14", "TS-19", "SN-MID360"),
)
DRAWN_AS_CAPSULES = ("W-LOOP", "CH-")  # wiring that moves, see cables.py
# Contact boxes of the base: each is drawn round these parts. The corners come from the wheel modules.
BASE_BLOCKS = {
    "computer": ("EL-THOR", "EL-CLIP"),
    "CAN adapter": ("EL-CAN",),
    "contactor and stand": ("EL-CONT",),
    "stop button": ("EL-ESTOP",),
    "stop receiver": ("EL-WSTOP", "BS-11"),
    "main switch": ("BS-10", "EL-SWITCH"),
    "lidar": ("SN-MID360",),
    "waist housing": ("TS-02", "BS-08"),
}
BUMPER_HALF, BUMPER_LOW, BUMPER_HIGH = 0.33, 0.04, 0.06  # m
SHELF_HALF, SHELF_HIGH = 0.30, 0.212  # m, everything between the bumper and the top of the shelves
STAND_BOX = ((0.236, 0.304), (-0.054, 0.054), (0.212, 0.296))  # m, the front sensor stand
MIN_HULL_MASS = 0.02  # kg; lighter parts are too small to matter
# Motors that turn a joint directly, by the first word of the joint's name.
DIRECT_DRIVES = {"steer": "RS02", "drive": "RS06", "waist": "RS04", "head": "RS05"}
LIFT_PULLEY_RADIUS = 0.0191  # m
PINION_RADIUS = 0.010  # m
FRICTION = 0.01  # ASSUMED Coulomb loss, share of motor peak torque

# Contact settings of each class of shape. Group 2 is only seen, group 3 only touched.
GEOM_CLASSES = {
    "visual": dict(contype="0", conaffinity="0", group="2", mass="0"),
    "collision": dict(group="3", mass="0", friction=".5 .005 .0001"),
    "pad": dict(
        group="3", mass="0", friction="1 .01 .0002", condim="4", priority="1", solref=".006 1"
    ),
    "wheel": dict(group="3", mass="0", friction=".8 .004 .0002", condim="4", priority="1"),
}


# ---- writing XML ----
def numbers(values):
    return " ".join(f"{x:.6g}" for x in np.ravel(values))


def wxyz(rotation):
    """A rotation matrix as MuJoCo's quaternion."""
    return numbers(np.roll(quaternion(rotation), 1))


def add_geom(body, geom_class, **attributes):
    text = {name: v if isinstance(v, str) else numbers(v) for name, v in attributes.items()}
    return ET.SubElement(body, "geom", {"class": geom_class} | text)


# ---- meshes ----
def write_visual_meshes(solids):
    """One OBJ per link and colour, in metres and in the link frame. Returns the (link, colour) pairs."""
    pieces = {}
    for part, frame, rotation, offset, mirrored in build.instances():
        if part.id.startswith(DRAWN_AS_CAPSULES):
            continue
        solid = solids[part.id]
        points, normals, indices = shaded_mesh(solid.vertices, solid.triangles)
        points, normals = points @ rotation.T + offset, normals @ rotation.T
        triangles = indices.reshape(-1, 3)
        if mirrored:
            points, normals = points @ build.MIRROR, normals @ build.MIRROR
            triangles = triangles[:, ::-1]
        pieces.setdefault((frame, part.color), []).append((points / 1000, normals, triangles))
    for (frame, color), items in pieces.items():
        _write_obj(f"{OUT}/robot/{frame}_{color}.obj", items)
    return list(pieces)


def _write_obj(path, items):
    """items: (points, normals, triangles) of every piece."""
    with open(path, "w") as file:
        for points, normals, _ in items:
            file.writelines("v %.6f %.6f %.6f\n" % tuple(p) for p in points)
            file.writelines("vn %.4f %.4f %.4f\n" % tuple(n) for n in normals)
        first = 1  # OBJ counts from 1, through all the pieces
        for points, _, triangles in items:
            for a, b, c in triangles + first:
                file.write(f"f {a}//{a} {b}//{b} {c}//{c}\n")
            first += len(points)


class Hull(NamedTuple):
    part_id: str
    vertices: np.ndarray  # m, in the link frame


def contact_hulls(solids):
    """{link: [Hull]} of every part that can touch something."""
    hulls = {}
    for instance in build.instances():
        part_id = instance.part.id
        solid = solids[part_id]
        if part_id.startswith(NO_HULL) or solid.mass < MIN_HULL_MASS:
            continue
        vertices = instance.in_frame(solid.vertices)
        corners = vertices[ConvexHull(vertices).vertices] / 1000
        hulls.setdefault(instance.frame, []).append(Hull(part_id, corners))
    return hulls


# ---- links ----
def extents(solids, is_wanted):
    """The lowest and highest corner, in m, of the base's fixed parts that pass is_wanted(instance)."""
    world = build.pose()
    points = [
        build.placed_vertices(solids[instance.part.id].vertices, world, instance)
        for instance in build.instances()
        if is_wanted(instance)
    ]
    points = np.vstack(points) / 1000
    return points.min(0), points.max(0)


def base_boxes(solids):
    """(lowest corner, highest corner) of every contact box of the base, in m."""
    bumper = (-BUMPER_HALF, -BUMPER_HALF, BUMPER_LOW), (BUMPER_HALF, BUMPER_HALF, BUMPER_HIGH)
    shelves = (-SHELF_HALF, -SHELF_HALF, BUMPER_HIGH), (SHELF_HALF, SHELF_HALF, SHELF_HIGH)
    front = np.array(STAND_BOX).T
    rear = front * (-1, 1, 1)
    boxes = [bumper, shelves, front, (np.minimum(*rear), np.maximum(*rear))]
    for part_ids in BASE_BLOCKS.values():
        boxes.append(extents(solids, lambda instance: instance.part.id in part_ids))
    for corner in range(4):
        boxes.append(extents(solids, lambda instance: instance.frame == f"mount{corner}"))
    return boxes


def add_exact_shapes(name, body, solids):
    """Contact shapes that a hull would not get right."""
    if name == "base":
        for low, high in base_boxes(solids):
            low, high = np.array(low), np.array(high)
            add_geom(body, "collision", type="box", size=(high - low) / 2, pos=(low + high) / 2)
    if name.startswith("wheel"):  # rounded contact, so a steering wheel can pivot
        add_geom(body, "wheel", type="ellipsoid", size=(0.075, 0.025, 0.075))
    if name.startswith("jaw"):  # jawL_L, jawR_L, jawL_R, jawR_R
        jaw, side = name[3], name[-1]
        y = 1 if jaw == side else -1  # away from the other finger
        add_geom(body, "pad", type="box", size=(0.012, 0.003, 0.020), pos=(0, y * 0.003, -0.158))
        blade = dict(size=(0.012, 0.004, 0.0215), pos=(0, y * 0.010, -0.1565))
        foot = dict(size=(0.014, 0.0135, 0.003), pos=(0, y * 0.0175, -0.132))
        add_geom(body, "collision", type="box", **blade)
        add_geom(body, "collision", type="box", **foot)


def add_cameras(name, body):
    """RealSense cameras, with the fields of view the maker lists: D455 colour 90 x 65, D405 87 x 58 deg. Also marks the fingertip centre."""
    if name == "tilt":
        ET.SubElement(
            body, "camera", name="head", pos="0.061 0 0", xyaxes="0 -1 0 0 0 1", fovy="65"
        )
    if name.startswith("arm7"):
        side = name[-1]
        _, degrees, pivot = robot.CAMERA_TILT
        tilt = build.axis_rotation((0, 1, 0), np.radians(degrees))
        position = (np.array(pivot, float) + tilt @ (0, 0, -14)) / 1000
        axes = [0, -1, 0, *(tilt @ (1, 0, 0))]
        ET.SubElement(
            body,
            "camera",
            name=f"wrist_{side}",
            pos=numbers(position),
            xyaxes=numbers(axes),
            fovy="58",
        )
        fingertips = numbers((0, 0, -robot.HAND / 1000))
        ET.SubElement(body, "site", name=f"tcp_{side}", pos=fingertips, size=".004", group="4")


def rotor_inertia(joint):
    """Inertia of a joint's motor, as felt at the joint."""
    rotors = performance.ROTOR_INERTIA
    if joint[-3:-1] == "_j":  # an arm joint, such as left_j4
        return performance.JOINT_ROTOR_INERTIA[int(joint[-1]) - 1]
    if joint == "lift":
        return rotors["RS06"] / LIFT_PULLEY_RADIUS**2
    if "jaw" in joint:  # one pinion drives two racks
        return rotors["RS05"] / PINION_RADIUS**2 / 2
    return rotors[DIRECT_DRIVES[joint.split("_")[0]]]


def add_joint(body, frame):
    lower, upper, effort, _ = joint_limits(frame.joint)
    attributes = dict(name=frame.joint, axis=numbers(frame.axis))
    if frame.joint_type == "prismatic":
        attributes["type"] = "slide"
    if lower is not None:
        attributes["range"] = numbers((lower, upper))
    attributes["armature"] = numbers(rotor_inertia(frame.joint))
    attributes["frictionloss"] = numbers(FRICTION * effort)
    ET.SubElement(body, "joint", attributes)


def add_inertia(body, link):
    inertia = link.inertia
    entries = [inertia[i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
    ET.SubElement(
        body,
        "inertial",
        mass=numbers(link.mass),
        pos=numbers(link.centre),
        fullinertia=numbers(entries),
    )


def add_links(root, assets, visuals, hulls, links, solids):
    """Every link with its joint, inertia, looks, contact shapes and cameras."""
    bodies = {None: ET.SubElement(root, "worldbody")}
    for name, frame in build.FRAMES.items():
        body = bodies[name] = ET.SubElement(
            bodies[frame.parent],
            "body",
            name=name,
            pos=numbers(np.array(frame.origin) / 1000),
            quat=wxyz(build.euler(frame.euler)),
        )
        if frame.parent is None:
            ET.SubElement(body, "freejoint", name="root")
            ET.SubElement(body, "site", name="imu", pos="0 0 .25", group="4")
        if frame.joint:
            add_joint(body, frame)
        if name in links:
            add_inertia(body, links[name])
        for link, color in visuals:
            if link == name:
                mesh = f"{link}_{color}"
                add_geom(body, "visual", type="mesh", mesh=mesh, material=f"robot_{color}")
        for number, hull in enumerate(hulls.get(name, [])):
            mesh = f"hull_{name}_{hull.part_id}_{number}"
            vertices = numbers(hull.vertices)
            ET.SubElement(assets, "mesh", name=mesh, vertex=vertices, maxhullvert="32")
            add_geom(body, "collision", type="mesh", mesh=mesh)
        add_exact_shapes(name, body, solids)
        add_cameras(name, body)
    add_cable_capsules(bodies[None])


def add_cable_capsules(world):
    """Bodies that the controller moves, see cables.py. They start out of sight under the floor."""
    for name, radius, half_length, color in capsules():
        body = ET.SubElement(world, "body", name=name, mocap="true", pos="0 0 -1")
        size, material = (radius, half_length), f"robot_{color}"
        add_geom(body, "visual", type="capsule", size=size, material=material)


# ---- contact, actuators ----
def joints_between(first, second):
    """Joints between two links; links this close cannot be hit within the joint limits, which the design sweeps already checked."""

    def joints_up_to(name):
        """{ancestor: joints on the way there}"""
        distances, count = {name: 0}, 0
        while build.FRAMES[name].parent:
            count += build.FRAMES[name].joint is not None
            name = build.FRAMES[name].parent
            distances[name] = count
        return distances

    first, second = joints_up_to(first), joints_up_to(second)
    return min(first[name] + second[name] for name in first if name in second)


def add_contact_exclusions(root):
    contact = ET.SubElement(root, "contact")
    names = list(build.FRAMES)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            on_caster = {first[:5], second[:5]} & {"wheel", "steer", "mount"}
            if joints_between(first, second) <= 2 or on_caster:
                ET.SubElement(contact, "exclude", body1=first, body2=second)


def add_actuators(root):
    tendons = ET.SubElement(root, "tendon")
    equalities = ET.SubElement(root, "equality")
    actuators = ET.SubElement(root, "actuator")

    def add_motor(name, limit, **target):
        control_range = numbers((-limit, limit))
        ET.SubElement(actuators, "motor", name=name, ctrlrange=control_range, **target)

    for side in ("left", "right"):
        for i, limit in enumerate(performance.torque_limit("burst"), 1):
            add_motor(f"{side}_j{i}", limit, joint=f"{side}_j{i}")
    for side in ("left", "right"):
        tendon = ET.SubElement(tendons, "fixed", name=f"{side}_jaws")
        for finger in "ab":
            ET.SubElement(tendon, "joint", joint=f"{side}_jaw_{finger}", coef="1")
        fingers = dict(joint1=f"{side}_jaw_a", joint2=f"{side}_jaw_b")
        ET.SubElement(equalities, "joint", **fingers, solref=".004 1")
        add_motor(f"{side}_jaw", 140, tendon=f"{side}_jaws")
    add_motor("lift", 420, joint="lift")
    wheels = [f"{kind}_{i}" for kind in ("drive", "steer") for i in range(4)]
    for joint in ("waist", "head_pan", "head_tilt", *wheels):
        motor = performance.MOTORS[DIRECT_DRIVES[joint.split("_")[0]]]
        add_motor(joint, 0.8 * motor.peak, joint=joint)
    # Two 50 N strips a side, constant force.
    ET.SubElement(
        actuators,
        "general",
        name="lift_spring",
        joint="lift",
        gainprm="0",
        biastype="affine",
        biasprm="200 0 0",
    )


def add_settings(root):
    ET.SubElement(root, "compiler", angle="radian", meshdir="robot", autolimits="true")
    ET.SubElement(
        root,
        "option",
        timestep=".002",
        impratio="10",
        noslip_iterations="5",
        integrator="implicitfast",
        cone="elliptic",
    )
    defaults = ET.SubElement(root, "default")
    for name, attributes in GEOM_CLASSES.items():
        geom_class = ET.SubElement(defaults, "default", {"class": name})
        ET.SubElement(geom_class, "geom", attributes)


def add_assets(root, visuals):
    assets = ET.SubElement(root, "asset")
    for name, color in PART_COLORS.items():
        metallic, roughness = FINISH[name]
        ET.SubElement(
            assets,
            "material",
            name=f"robot_{name}",
            rgba=numbers((*color, CLEAR_OPACITY if name == "clear" else 1)),
            metallic=numbers(metallic),
            roughness=numbers(roughness),
        )
    for link, color in visuals:
        mesh = f"{link}_{color}"
        ET.SubElement(assets, "mesh", name=mesh, file=f"{mesh}.obj", inertia="shell")
    return assets


def main():
    os.makedirs(f"{OUT}/robot", exist_ok=True)
    solids = build.build()
    visuals = write_visual_meshes(solids)
    hulls = contact_hulls(solids)
    links = performance.links(solids)

    root = ET.Element("mujoco", model="kestrel")
    add_settings(root)
    assets = add_assets(root, visuals)
    add_links(root, assets, visuals, hulls, links, solids)
    add_contact_exclusions(root)
    add_actuators(root)
    ET.indent(root)
    ET.ElementTree(root).write(f"{OUT}/kestrel.xml")

    hull_count = sum(len(items) for items in hulls.values())
    mass = round(sum(link.mass for link in links.values()), 2)
    print(len(visuals), "visual meshes,", hull_count, "hulls, mass", mass)


if __name__ == "__main__":
    main()
