"""Exact solid models for machining: one STEP file per made part, and one STEP assembly per moving link.

The meshes used for pictures and simulation replace every curve with short straight lines, so a bearing bore measures
about 0.1 mm small in them. Here circles are true circles. Needs `pip install cadquery-ocp==8.0.1.2.0`.

    python step.py                    every made part
    python step.py CM-01 BS-01        only these
    python step.py links FOLDER       one assembly per moving link
"""

import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby

import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Transform,
)
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.collections import List_TopoDS_Shape
from OCP.GC import GC_MakeArcOfCircle
from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopLoc import TopLoc_Location
from OCP.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_DocumentTool

import build
import robot
from draw import PART_COLORS
from dsl import AXES, centres, hull, outline

OUT = os.path.join("..", "reference", "step")
WORKERS = 3
HULL_SAMPLES = 720  # points on each circle, to find which circles the hull touches
SMALLEST_EDGE = 1e-7  # mm
SMALLEST_ARC = 1e-6  # rad
FUZZY = 1e-4  # mm; faces closer than this count as touching when solids are combined
LARGEST_ERROR = 0.02  # of the volume, between a solid and its mesh


def _static(owner, name):
    """A static method of an OCP class: some releases add _s to its name."""
    return getattr(owner, name + "_s", None) or getattr(owner, name)


_volume_properties = _static(BRepGProp, "VolumeProperties")
_shape_tool = _static(XCAFDoc_DocumentTool, "ShapeTool")
_color_tool = _static(XCAFDoc_DocumentTool, "ColorTool")
_set_name = _static(TDataStd_Name, "Set")


# ---- profiles ----
def point_at(axis, u, v, along):
    """A profile point (u, v), this far along the extrusion axis."""
    coordinates = [0.0, 0.0, 0.0]
    for index, value in zip(AXES[axis], (u, v, along)):
        coordinates[index] = float(value)
    return gp_Pnt(*coordinates)


def along_axis(axis, length):
    """x, y and z of a vector of this length along an axis."""
    vector = [0.0, 0.0, 0.0]
    vector[AXES[axis][2]] = float(length)
    return vector


def make_wire(edges):
    builder = BRepBuilderAPI_MakeWire()
    for edge in edges:
        builder.Add(edge)
    return builder.Wire()


def line(start, end):
    return BRepBuilderAPI_MakeEdge(start, end).Edge()


def circle_wire(axis, u, v, radius, along):
    plane = gp_Ax2(point_at(axis, u, v, along), gp_Dir(*along_axis(axis, 1)))
    return make_wire([BRepBuilderAPI_MakeEdge(gp_Circ(plane, float(radius))).Edge()])


def polygon_wire(axis, points, along):
    corners = [point_at(axis, u, v, along) for u, v in points]
    return make_wire(
        line(start, end)
        for start, end in zip(corners, corners[1:] + corners[:1])
        if start.Distance(end) > SMALLEST_EDGE
    )


def _circles_on_hull(circles):
    """Indices of the circles that the convex hull touches, in order round it. Empty when one circle holds all the others."""
    circle_of = {}
    for index, (u, v, radius) in enumerate(circles):
        for sample in range(HULL_SAMPLES):
            angle = 2 * math.pi * sample / HULL_SAMPLES
            point = u + radius * math.cos(angle), v + radius * math.sin(angle)
            circle_of.setdefault((round(point[0], 6), round(point[1], 6)), index)
    touched = [circle_of[point] for point in hull(list(circle_of))]
    order = [index for i, index in enumerate(touched) if index != touched[i - 1]]
    return order or touched[:1]


def hull_wire(axis, circles, along):
    """Outline of the convex hull of circles, as true arcs joined by their common tangents."""
    circles = list(dict.fromkeys(circles))
    circles = [circles[index] for index in _circles_on_hull(circles)]
    if len(circles) == 1:
        return circle_wire(axis, *circles[0], along)
    following = circles[1:] + circles[:1]

    # Direction from the centres to the tangent that joins each circle to the next.
    tangents = []
    for (u, v, radius), (next_u, next_v, next_radius) in zip(circles, following):
        distance = math.hypot(next_u - u, next_v - v)
        heading = math.atan2(next_v - v, next_u - u)
        tangents.append(heading - math.acos((radius - next_radius) / distance))

    def on_circle(circle, angle):
        u, v, radius = circle
        return point_at(axis, u + radius * math.cos(angle), v + radius * math.sin(angle), along)

    edges = []
    for i, (circle, next_circle) in enumerate(zip(circles, following)):
        start = tangents[i - 1]
        sweep = (tangents[i] - start) % (2 * math.pi)
        if SMALLEST_ARC < sweep < 2 * math.pi - SMALLEST_ARC:
            angles = start, start + sweep / 2, start + sweep
            arc = GC_MakeArcOfCircle(*(on_circle(circle, angle) for angle in angles))
            edges.append(BRepBuilderAPI_MakeEdge(arc.Value()).Edge())
        edges.append(line(on_circle(circle, tangents[i]), on_circle(next_circle, tangents[i])))
    return make_wire(edges)


# ---- solids ----
def transform(rotation, offset):
    """The OpenCascade transform for rotation @ x + offset."""
    rows = np.column_stack([rotation, offset])
    result = gp_Trsf()
    result.SetValues(*(float(value) for value in rows.ravel()))
    return result


def moved(shape, rotation, offset):
    return BRepBuilderAPI_Transform(shape, transform(rotation, offset), True).Shape()


def step_solids(op):
    """The solids that one build step adds or cuts away: more than one for a pattern."""
    if op.kind == "cyl":
        radius = op.data[2]
        wires = [circle_wire(op.axis, u, v, radius, op.lo) for u, v in centres(op)]
    elif op.kind == "plate":
        wires = [hull_wire(op.axis, op.data, op.lo)]
    else:
        wires = [polygon_wire(op.axis, outline(op), op.lo)]

    extrusion = gp_Vec(*along_axis(op.axis, op.hi - op.lo))
    faces = [BRepBuilderAPI_MakeFace(wire, True).Face() for wire in wires]
    solids = [BRepPrimAPI_MakePrism(face, extrusion).Shape() for face in faces]
    if op.turn:
        axis, degrees, pivot = op.turn
        rotation = build.euler([degrees if name == axis else 0 for name in "xyz"])
        pivot = np.array(pivot, float)
        solids = [moved(solid, rotation, pivot - rotation @ pivot) for solid in solids]
    return solids


def combine(operation, base, tools):
    """Fuse the tools with the base, or cut them from it."""
    arguments, others = List_TopoDS_Shape(), List_TopoDS_Shape()
    arguments.Append(base)
    for tool in tools:
        others.Append(tool)
    builder = operation()
    builder.SetArguments(arguments)
    builder.SetTools(others)
    builder.SetFuzzyValue(FUZZY)
    builder.Build()
    assert builder.IsDone()
    return builder.Shape()


def exact_solid(part):
    """The part as one exact solid. Cables stay meshes: they are cut to length, not machined."""
    shape = None
    # Steps of one kind in a row are done together: the order inside such a run does not matter.
    for is_cut, ops in groupby(part.ops, key=lambda op: op.cut):
        tools = [solid for op in ops for solid in step_solids(op)]
        if shape is None:
            shape, *tools = tools
        if tools:
            shape = combine(BRepAlgoAPI_Cut if is_cut else BRepAlgoAPI_Fuse, shape, tools)
    unified = ShapeUpgrade_UnifySameDomain(shape, True, True, True)
    unified.Build()
    return unified.Shape()


def volume(shape):
    """Volume of a solid in mm3."""
    properties = GProp_GProps()
    _volume_properties(shape, properties)
    return properties.Mass()


# ---- files ----
class StepDocument:
    """A STEP assembly with part names and colours."""

    def __init__(self, name):
        self.document = TDocStd_Document(TCollection_ExtendedString("XmlXCAF"))
        self.shapes = _shape_tool(self.document.Main())
        self.colors = _color_tool(self.document.Main())
        self.shape_labels = {}  # one for each different shape
        self.root = self.shapes.NewShape()
        self._name(self.root, name)

    @staticmethod
    def _name(label, name):
        _set_name(label, TCollection_ExtendedString(name))

    def add(self, key, shape, name, color, placement):
        """Place a copy of a shape. Copies with the same key share one shape in the file."""
        if key not in self.shape_labels:
            label = self.shapes.AddShape(shape, False)
            self._name(label, name)
            rgb = Quantity_Color(*map(float, PART_COLORS[color]), Quantity_TOC_RGB)
            self.colors.SetColor(label, rgb, XCAFDoc_ColorType.XCAFDoc_ColorSurf)
            self.shape_labels[key] = label
        location = TopLoc_Location(placement)
        copy = self.shapes.AddComponent(self.root, self.shape_labels[key], location)
        self._name(copy, name)

    def write(self, path):
        self.shapes.UpdateAssemblies()
        writer = STEPCAFControl_Writer()
        writer.SetNameMode(True)
        writer.SetColorMode(True)
        writer.Transfer(self.document, STEPControl_AsIs)
        writer.Write(path)


def write_part(part_id):
    """Write one part and compare its volume with the mesh. Returns (id, exact volume, mesh volume)."""
    part = robot.PARTS_BY_ID[part_id]
    solid = exact_solid(part)
    title = f"{part_id} {part.name}"
    document = StepDocument(title)
    document.add(part_id, solid, title, part.color, gp_Trsf())
    document.write(f"{OUT}/parts/{part_id}.step")
    with open(os.path.join(build.WORK_DIR, f"{part_id}.json")) as file:
        mesh_volume = abs(json.load(file)["volume"])
    return part_id, volume(solid), mesh_volume


# Frames that do not move against the link they are fixed to.
JOINED = {
    **{f"mount{corner}": "base" for corner in range(4)},
    "shoulder_L": "carriage",
    "shoulder_R": "carriage",
}


def link_of(frame):
    return JOINED.get(frame, frame)


def write_link(link, folder, skipped):
    """One moving link as a STEP assembly, every part placed where it stands with all joints at zero.

    Leaves out parts whose id starts with one of `skipped`. Returns (link, number of parts, bytes).
    """
    world = build.pose()
    document = StepDocument(link)
    solids = {}  # (part id, mirrored): shape
    count = 0
    for instance in build.instances():
        part = instance.part
        if link_of(instance.frame) != link or part.id.startswith(skipped):
            continue

        if (part.id, False) not in solids:
            solids[part.id, False] = exact_solid(part)
        rotation, offset = instance.rotation, np.array(instance.offset, float)
        if instance.mirrored:
            if (part.id, True) not in solids:
                solid = solids[part.id, False]
                solids[part.id, True] = moved(solid, build.MIRROR, np.zeros(3))
            rotation = build.MIRROR @ rotation @ build.MIRROR
            offset = build.MIRROR @ offset

        frame_rotation, frame_position = world[instance.frame]
        placement = transform(frame_rotation @ rotation, frame_rotation @ offset + frame_position)
        key = part.id, instance.mirrored
        name = f"{part.name} {part.id}".replace(":", "")
        document.add(key, solids[key], name, part.color, placement)
        count += 1
    path = os.path.join(folder, link.lower() + ".step")
    document.write(path)
    return link, count, os.path.getsize(path)


def write_links(folder, skipped=("W-", "CH-")):
    """Every link, without its cables, for a CAD assembly with working joints."""
    os.makedirs(folder, exist_ok=True)
    links = list(dict.fromkeys(link_of(instance.frame) for instance in build.instances()))
    count = len(links)
    with ProcessPoolExecutor(WORKERS) as pool:
        return list(pool.map(write_link, links, [folder] * count, [tuple(skipped)] * count))


def is_made(part):
    """Whether we make the part, so that it needs a STEP file. Bought parts and cables do not."""
    is_harness = part.mat == "CABLE" or part.id.startswith("W-")
    return part.make != "buy" and not is_harness


def write_parts(part_ids):
    os.makedirs(f"{OUT}/parts", exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        results = list(pool.map(write_part, part_ids))
    errors = []
    for part_id, exact, mesh in results:
        errors.append(abs(exact / mesh - 1))
        if errors[-1] > LARGEST_ERROR:
            print("CHECK", part_id, round(exact), round(mesh))
    print(
        f"{len(results)} parts, largest volume difference from the mesh {100 * max(errors):.2f} %"
    )


def main():
    build.build()
    arguments = sys.argv[1:]
    if arguments[:1] == ["links"]:
        print(*write_links(arguments[1]), sep="\n")
        return
    write_parts(arguments or [part.id for part in robot.ALL_PARTS if is_made(part)])


if __name__ == "__main__":
    main()
