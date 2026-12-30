"""3D reference: jointed GLB, one STL per part, and a URDF with computed inertias."""

import json
import os
import struct
import xml.etree.ElementTree as ET

import numpy as np

import build
import kinematics
import performance
import robot
import screws
from draw import PART_COLORS

OUT = os.path.join("..", "reference")
TCP = (0, 0, -robot.HAND)  # tool centre point in the arm7 frame, mm


# ---- joints ----
def _motor_limits(name):
    motor = performance.MOTORS[name]
    return motor.peak, motor.no_load_rpm * performance.RPM


# (effort, speed) of every joint outside the arms.
EFFORT = {
    "waist": _motor_limits("RS04"),
    "head_pan": _motor_limits("RS05"),
    "head_tilt": _motor_limits("RS05"),
    "steer": _motor_limits("RS02"),
    "drive": _motor_limits("RS06"),
    # belt and pinion caps, N and m/s
    "lift": (420, 0.96),
    "jaw": (140, 0.5),
}


def joint_limits(joint):
    """(lower, upper, effort, speed) in SI for a joint name. Joints that turn forever have None for both ends."""
    if joint[-3:-1] == "_j":  # an arm joint, such as left_j4
        i = int(joint[-1]) - 1
        return (
            *kinematics.LIMITS[i],
            performance.PEAK_TORQUE[i],
            performance.NO_LOAD_SPEED[i],
        )
    if "_jaw_" in joint:
        joint = "jaw"
    if joint in robot.JOINT_RANGE:
        lower, upper = robot.JOINT_RANGE[joint]
        to_si = 0.001 if joint in ("lift", "jaw") else np.pi / 180
        return (lower * to_si, upper * to_si, *EFFORT[joint])
    kind, _ = joint.split("_")  # steer_0, drive_3
    return (None, None, *EFFORT[kind])


# ---- geometry ----
def quaternion(rotation):
    """A rotation matrix as [x, y, z, w]."""
    w = np.sqrt(max(0, 1 + np.trace(rotation))) / 2
    if w > 1e-6:
        twist = np.array(
            [
                rotation[2, 1] - rotation[1, 2],
                rotation[0, 2] - rotation[2, 0],
                rotation[1, 0] - rotation[0, 1],
            ]
        )
        return [*(twist / (4 * w)), w]
    # Half a turn: the axis is all there is.
    axis = np.sqrt(np.maximum(0, (np.diag(rotation) + 1) / 2))
    row = rotation[axis.argmax()]
    return [*(np.sign(row + (row == 0)) * axis), 0.0]


def shaded_mesh(vertices, triangles, crease=35):
    """Split vertices so faces meeting at more than the crease angle keep a hard edge.

    Returns points, their normals, and the index list of the triangles."""
    a, b, c = (vertices[triangles[:, corner]] for corner in range(3))
    normals = np.cross(b - a, c - a)
    area = np.linalg.norm(normals, axis=1)
    keep = area > 1e-9
    triangles, normals = triangles[keep], normals[keep]
    unit_normals = normals / area[keep][:, None]

    # Faces that touch each point, whatever the vertex numbers say.
    _, point_of_vertex = np.unique(np.round(vertices, 4), axis=0, return_inverse=True)
    corners = point_of_vertex.ravel()[triangles]
    faces_at = {}
    for face, points in enumerate(corners):
        for point in points:
            faces_at.setdefault(point, []).append(face)
    faces_at = {point: np.array(faces) for point, faces in faces_at.items()}

    smooth_limit = np.cos(np.radians(crease))
    corner_normals = []
    for face, points in enumerate(corners):
        for point in points:
            nearby = faces_at[point]
            smooth = unit_normals[nearby] @ unit_normals[face] > smooth_limit
            corner_normals.append(normals[nearby][smooth].sum(0))
    corner_normals = np.array(corner_normals)
    corner_normals /= np.linalg.norm(corner_normals, axis=1)[:, None]

    merged, indices = np.unique(
        np.round(np.hstack([vertices[triangles].reshape(-1, 3), corner_normals]), 5),
        axis=0,
        return_inverse=True,
    )
    points, point_normals = merged[:, :3], merged[:, 3:]
    return points, point_normals / np.linalg.norm(point_normals, axis=1)[:, None], indices.ravel()


def mirrored_mesh(vertices, triangles):
    """The mirror image, with its triangles turned the right way out again."""
    return vertices @ build.MIRROR, triangles[:, ::-1]


# ---- GLB ----
Y_UP = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]])  # Z-up to glTF Y-up
# Codes from the glTF standard.
FLOAT, UINT32 = 5126, 5125
VERTEX_BUFFER, INDEX_BUFFER = 34962, 34963


class GlbWriter:
    """Collects a glTF scene and its binary data."""

    def __init__(self):
        self.data = bytearray()
        self.gltf = dict(
            asset=dict(version="2.0", generator="KESTREL export.py"),
            scene=0,
            scenes=[dict(name="KESTREL", nodes=[0])],
            nodes=[],
            meshes=[],
            materials=[],
            accessors=[],
            bufferViews=[],
            buffers=[],
        )

    def add(self, kind, item):
        """Append to one of the lists. Returns the item's number."""
        self.gltf[kind].append(item)
        return len(self.gltf[kind]) - 1

    def add_child(self, parent, node):
        self.gltf["nodes"][parent]["children"].append(self.add("nodes", node))

    def add_array(self, array, item_type, component_type, target):
        while len(self.data) % 4:
            self.data.append(0)
        view = self.add(
            "bufferViews",
            dict(buffer=0, byteOffset=len(self.data), byteLength=array.nbytes, target=target),
        )
        self.data.extend(array.tobytes())
        accessor = dict(
            bufferView=view, componentType=component_type, count=len(array), type=item_type
        )
        if item_type == "VEC3":
            accessor.update(min=array.min(0).tolist(), max=array.max(0).tolist())
        return self.add("accessors", accessor)

    def add_mesh(self, name, vertices, triangles, material):
        """vertices: mm, Z up."""
        points, normals, indices = shaded_mesh(vertices, triangles)
        points, normals = ((a @ Y_UP.T).astype("<f4") for a in (points, normals))
        attributes = dict(
            POSITION=self.add_array(points * np.float32(0.001), "VEC3", FLOAT, VERTEX_BUFFER),
            NORMAL=self.add_array(normals, "VEC3", FLOAT, VERTEX_BUFFER),
        )
        indices = self.add_array(indices.astype("<u4"), "SCALAR", UINT32, INDEX_BUFFER)
        primitive = dict(attributes=attributes, indices=indices, material=material)
        return self.add("meshes", dict(name=name, primitives=[primitive]))

    def write(self, path):
        for node in self.gltf["nodes"]:
            if not node.get("children", True):
                del node["children"]
        self.gltf["buffers"] = [dict(byteLength=len(self.data))]
        text = json.dumps(self.gltf, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 4)
        data = self.data + b"\0" * (-len(self.data) % 4)
        with open(path, "wb") as file:
            file.write(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(data)))
            file.write(struct.pack("<I4s", len(text), b"JSON") + text)
            file.write(struct.pack("<I4s", len(data), b"BIN\0") + data)


def _in_metres(position):
    return (Y_UP @ np.array(position) / 1000).tolist()


def _y_up_quaternion(rotation):
    return quaternion(Y_UP @ rotation @ Y_UP.T)


def write_glb(solids, path):
    """The whole robot as a tree of joints with the parts hanging from them."""
    glb = GlbWriter()
    materials = {}
    for name, color in PART_COLORS.items():
        look = dict(
            baseColorFactor=[*(float(x) ** 2.2 for x in color), 1.0],
            metallicFactor=0.6 if name in ("alu", "steel") else 0.0,
            roughnessFactor=0.45,
        )
        materials[name] = glb.add("materials", dict(name=name, pbrMetallicRoughness=look))

    instances = build.instances()
    meshes = {}
    for part in robot.ALL_PARTS:
        for mirrored in sorted({i.mirrored for i in instances if i.part.id == part.id}):
            vertices, triangles = solids[part.id].vertices, solids[part.id].triangles
            if mirrored:  # real mirrored geometry, so no negative scales in Blender
                vertices, triangles = mirrored_mesh(vertices, triangles)
            name = part.id + ("_mirror" if mirrored else "")
            meshes[part.id, mirrored] = glb.add_mesh(
                name, vertices, triangles, materials[part.color]
            )

    joints = {}
    for name, frame in build.FRAMES.items():
        lower, upper, *_ = joint_limits(frame.joint) if frame.joint else (None, None)
        node = dict(
            name=f"JOINT_{name}",
            translation=_in_metres(frame.origin),
            rotation=_y_up_quaternion(build.euler(frame.euler)),
            children=[],
            extras=dict(
                joint=frame.joint or "fixed",
                type=frame.joint_type,
                axis_zup=list(frame.axis or ()),
                lower=lower,
                upper=upper,
            ),
        )
        joints[name] = glb.add("nodes", node)
        if frame.parent:
            glb.gltf["nodes"][joints[frame.parent]]["children"].append(joints[name])
    for name in ("arm7_L", "arm7_R"):
        glb.add_child(joints[name], dict(name=f"TCP_{name[-1]}", translation=_in_metres(TCP)))

    copies = {}
    for part, frame, rotation, offset, mirrored in instances:
        if mirrored:
            rotation = build.MIRROR @ rotation @ build.MIRROR
            offset = build.MIRROR @ offset
        copies[part.id] = copies.get(part.id, 0) + 1
        node = dict(
            name=f"{part.id}.{frame}.{copies[part.id]}",
            mesh=meshes[part.id, mirrored],
            translation=_in_metres(offset),
            rotation=_y_up_quaternion(rotation),
            extras=dict(part=part.name, material=part.mat, make=part.make),
        )
        glb.add_child(joints[frame], node)
    glb.write(path)


# ---- STL ----
def write_stl(vertices, triangles, path):
    corners = vertices[triangles].astype("<f4")
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-12)[:, None]
    records = np.zeros(
        len(triangles),
        dtype=[("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attributes", "<u2")],
    )
    records["normal"], records["corners"] = normals, corners
    with open(path, "wb") as file:
        file.write(b"KESTREL part, millimetres".ljust(80))
        file.write(struct.pack("<I", len(triangles)) + records.tobytes())


# ---- URDF ----
def _numbers(values):
    return " ".join(f"{x:.6g}" for x in values)


def write_urdf(solids, path):
    """The robot for other simulators, with one mesh per link."""
    os.makedirs(f"{OUT}/urdf_meshes", exist_ok=True)
    properties = performance.links(solids)
    instances_on = {name: [] for name in build.FRAMES}
    for instance in build.instances():
        instances_on[instance.frame].append(instance)

    root = ET.Element("robot", name="kestrel")
    for name, instances in instances_on.items():
        link = ET.SubElement(root, "link", name=name)
        if instances:
            _add_inertia(link, properties[name])
            write_stl(*_link_mesh(solids, instances), f"{OUT}/urdf_meshes/{name}.stl")
            for tag in ("visual", "collision"):
                geometry = ET.SubElement(ET.SubElement(link, tag), "geometry")
                ET.SubElement(geometry, "mesh", filename=f"urdf_meshes/{name}.stl")
    for name, frame in build.FRAMES.items():
        if frame.parent:
            _add_joint(root, name, frame)
    for side in "LR":
        ET.SubElement(root, "link", name=f"tcp_{side}")
        mount = ET.SubElement(root, "joint", name=f"tcp_{side}_mount", type="fixed")
        ET.SubElement(mount, "parent", link=f"arm7_{side}")
        ET.SubElement(mount, "child", link=f"tcp_{side}")
        ET.SubElement(mount, "origin", xyz=_numbers(np.array(TCP) / 1000), rpy="0 0 0")
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _link_mesh(solids, instances):
    """Everything on one link as a single mesh in metres."""
    all_vertices, all_triangles, count = [], [], 0
    for instance in instances:
        solid = solids[instance.part.id]
        vertices, triangles = instance.in_frame(solid.vertices), solid.triangles
        if instance.mirrored:
            triangles = triangles[:, ::-1]
        all_vertices.append(vertices)
        all_triangles.append(triangles + count)
        count += len(vertices)
    return np.vstack(all_vertices) / 1000, np.vstack(all_triangles)


def _add_inertia(link, properties):
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz=_numbers(properties.centre), rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=f"{properties.mass:.6g}")
    entries = {
        f"i{a}{b}": f"{properties.inertia['xyz'.index(a), 'xyz'.index(b)]:.6g}"
        for a, b in ("xx", "xy", "xz", "yy", "yz", "zz")
    }
    ET.SubElement(inertial, "inertia", **entries)


def _add_joint(root, name, frame):
    joint = ET.SubElement(root, "joint", name=frame.joint or f"{name}_mount", type=frame.joint_type)
    ET.SubElement(joint, "parent", link=frame.parent)
    ET.SubElement(joint, "child", link=name)
    ET.SubElement(
        joint,
        "origin",
        xyz=_numbers(np.array(frame.origin) / 1000),
        rpy=_numbers(np.radians(frame.euler)),
    )
    if frame.axis:
        ET.SubElement(joint, "axis", xyz=_numbers(frame.axis))
    if frame.joint:
        lower, upper, effort, speed = joint_limits(frame.joint)
        limits = dict(effort=f"{effort:g}", velocity=f"{speed:g}")
        if lower is not None:
            limits |= dict(lower=f"{lower:.6g}", upper=f"{upper:.6g}")
        ET.SubElement(joint, "limit", **limits)
        if frame.joint.endswith("jaw_b"):  # the two fingers move together
            ET.SubElement(joint, "mimic", joint=frame.joint[:-1] + "a")


def main():
    solids = build.build()
    os.makedirs(f"{OUT}/stl", exist_ok=True)
    write_glb(solids, f"{OUT}/KESTREL.glb")
    write_urdf(solids, f"{OUT}/kestrel.urdf")
    made = {
        part.id
        for part in robot.ALL_PARTS
        if not build.is_cable(part) and not screws.is_screw(part.id)
    }
    for name in os.listdir(f"{OUT}/stl"):
        if name.removesuffix(".stl") not in made:  # a part that no longer exists
            os.remove(f"{OUT}/stl/{name}")
    for part_id, solid in solids.items():
        if part_id in made:
            write_stl(solid.vertices, solid.triangles, f"{OUT}/stl/{part_id}.stl")
    print(
        {name: os.path.getsize(f"{OUT}/{name}") for name in ("KESTREL.glb", "kestrel.urdf")},
        len(os.listdir(f"{OUT}/stl")),
        "STL parts",
        len(os.listdir(f"{OUT}/urdf_meshes")),
        "URDF meshes",
    )


if __name__ == "__main__":
    main()
