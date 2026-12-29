"""Exact solid models for machining: one STEP file per made part, and one STEP assembly per moving link.

The meshes used for pictures and simulation replace every curve with short straight lines, so a bearing bore measures
about 0.1 mm small in them. Here circles are true circles. Needs `pip install cadquery-ocp==8.0.1.2.0`.
"""
import math, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire, BRepBuilderAPI_Transform
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.GC import GC_MakeArcOfCircle
from OCP.GProp import GProp_GProps
from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopLoc import TopLoc_Location
from OCP.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_DocumentTool
from OCP.collections import List_TopoDS_Shape
from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
import build as b, robot as rb
from draw import COL
from dsl import AX, centres, hull, outline

OUT = os.path.join("..", "reference", "step")


def to_xyz(axis, u, v, w):
    """A profile point (u, v) at height w along the axis."""
    i, j, k = AX[axis]; p = [0., 0., 0.]; p[i], p[j], p[k] = u, v, w; return gp_Pnt(*map(float, p))


def wire(edges):
    m = BRepBuilderAPI_MakeWire()
    for e in edges: m.Add(e)
    return m.Wire()


def line(p, q): return BRepBuilderAPI_MakeEdge(p, q).Edge()


def circle(axis, u, v, r, w):
    d = [0., 0., 0.]; d[AX[axis][2]] = 1.
    return wire([BRepBuilderAPI_MakeEdge(gp_Circ(gp_Ax2(to_xyz(axis, u, v, w), gp_Dir(*d)), float(r))).Edge()])


def hull_wire(axis, circles, w):
    """Outline of the convex hull of circles, as true arcs joined by their common tangents."""
    circles = list(dict.fromkeys(circles)); n = 720; owner = {}
    for k, (u, v, r) in enumerate(circles):
        for t in range(n): a = 2*math.pi*t/n; owner.setdefault((round(u + r*math.cos(a), 6), round(v + r*math.sin(a), 6)), k)
    seq = [owner[p] for p in hull(list(owner))]; order = [k for i, k in enumerate(seq) if k != seq[i-1]]
    if not order: return circle(axis, *circles[seq[0]], w)
    normal = []
    for i, k in enumerate(order):                                    # outward normal of the tangent from circle k to the next
        (u0, v0, r0), (u1, v1, r1) = circles[k], circles[order[(i + 1) % len(order)]]
        d = math.hypot(u1 - u0, v1 - v0); normal.append(math.atan2(v1 - v0, u1 - u0) - math.acos((r0 - r1)/d))
    edges = []; at = lambda k, a: to_xyz(axis, circles[k][0] + circles[k][2]*math.cos(a), circles[k][1] + circles[k][2]*math.sin(a), w)
    for i, k in enumerate(order):
        a0 = normal[i-1]; sweep = (normal[i] - a0) % (2*math.pi)
        if sweep > 1e-6 and sweep < 2*math.pi - 1e-6: edges.append(BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(at(k, a0), at(k, a0 + sweep/2), at(k, a0 + sweep)).Value()).Edge())
        edges.append(line(at(k, normal[i]), at(order[(i + 1) % len(order)], normal[i])))
    return wire(edges)


def move(shape, R, t, mirror=False):
    """Moved copy of a shape, or just the transform when shape is None."""
    T = gp_Trsf(); M = np.diag([1., -1., 1.]) @ R if mirror else R; t = np.array(t, float)*([1, -1, 1] if mirror else 1)
    T.SetValues(*[float(x) for i in range(3) for x in (*M[i], t[i])]); return T if shape is None else BRepBuilderAPI_Transform(shape, T, True).Shape()


def solids(op):
    if op.kind == "cyl": wires = [circle(op.axis, u, v, op.data[2], op.lo) for u, v in centres(op)]
    elif op.kind == "plate": wires = [hull_wire(op.axis, op.data, op.lo)]
    else:
        P = [to_xyz(op.axis, u, v, op.lo) for u, v in outline(op)]; wires = [wire([line(p, q) for p, q in zip(P, P[1:] + P[:1]) if p.Distance(q) > 1e-7])]
    up = [0., 0., 0.]; up[AX[op.axis][2]] = float(op.hi - op.lo); out = [BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(w, True).Face(), gp_Vec(*up)).Shape() for w in wires]
    if op.turn:
        a, d, c = op.turn; R = b.euler([d if a == k else 0 for k in "xyz"]); c = np.array(c, float); out = [move(s, R, c - R @ c) for s in out]
    return out


def combine(kind, base, tools):
    A, B = List_TopoDS_Shape(), List_TopoDS_Shape(); A.Append(base); [B.Append(t) for t in tools]
    k = kind(); k.SetArguments(A); k.SetTools(B); k.SetFuzzyValue(1e-4); k.Build(); assert k.IsDone(); return k.Shape()


def solid(p):
    """The part as one exact solid. Cables stay meshes: they are cut to length, not machined."""
    shape, pending, mode = None, [], None
    def flush(shape):
        return shape if not pending else combine(BRepAlgoAPI_Cut if mode else BRepAlgoAPI_Fuse, shape, pending)
    for op in p.ops:                                                 # steps of one kind in a row are done together: the order inside such a run does not matter
        s = solids(op)
        if shape is None: shape, *rest = s; mode = op.cut; pending = rest; continue
        if op.cut != mode: shape = flush(shape); pending = []; mode = op.cut
        pending += s
    shape = flush(shape); u = ShapeUpgrade_UnifySameDomain(shape, True, True, True); u.Build(); return u.Shape()


def volume(s): g = GProp_GProps(); (BRepGProp.VolumeProperties_s if hasattr(BRepGProp, "VolumeProperties_s") else BRepGProp.VolumeProperties)(s, g); return g.Mass()


class Doc:
    """A STEP assembly with part names and colours."""
    def __init__(self, name):
        self.doc = TDocStd_Document(TCollection_ExtendedString("XmlXCAF")); tool = lambda f: getattr(XCAFDoc_DocumentTool, f + "_s", None) or getattr(XCAFDoc_DocumentTool, f)
        self.shapes, self.colors = tool("ShapeTool")(self.doc.Main()), tool("ColorTool")(self.doc.Main()); self.known = {}; self.root = self.shapes.NewShape(); self.label(self.root, name)

    @staticmethod
    def label(l, name): (getattr(TDataStd_Name, "Set_s", None) or TDataStd_Name.Set)(l, TCollection_ExtendedString(name))

    def add(self, key, shape, name, color, T):
        if key not in self.known:
            l = self.known[key] = self.shapes.AddShape(shape, False); self.label(l, name)
            self.colors.SetColor(l, Quantity_Color(*map(float, COL[color]), Quantity_TOC_RGB), XCAFDoc_ColorType.XCAFDoc_ColorSurf)
        self.label(self.shapes.AddComponent(self.root, self.known[key], TopLoc_Location(T)), name)

    def write(self, path):
        self.shapes.UpdateAssemblies(); w = STEPCAFControl_Writer(); w.SetNameMode(True); w.SetColorMode(True); w.Transfer(self.doc, STEPControl_AsIs); w.Write(path)


def one(pid):
    """Write one part and compare its volume with the mesh. Returns (id, exact volume, mesh volume)."""
    import json
    p = rb.PARTS[pid]; s = solid(p); d = Doc(f"{pid} {p.name}"); d.add(pid, s, f"{pid} {p.name}", p.color, gp_Trsf()); d.write(f"{OUT}/parts/{pid}.step")
    return pid, volume(s), abs(json.load(open(os.path.join(b.WORK, pid + ".json")))["volume"])


JOINED = {"mount0": "base", "mount1": "base", "mount2": "base", "mount3": "base", "shoulder_L": "carriage", "shoulder_R": "carriage"}


def link_file(job):
    """One moving link as a STEP assembly, every part placed where it stands with all joints at zero."""
    link, folder, skip = job; W = b.pose(); d = Doc(link); shapes = {}; n = 0
    for p, f, R, t, mir in b.instances():
        if JOINED.get(f, f) != link or p.id.startswith(skip): continue
        if p.id not in shapes: shapes[p.id] = solid(p)
        key = (p.id, mir); s = shapes[p.id]
        if mir and key not in shapes: shapes[key] = BRepBuilderAPI_Transform(s, move(None, np.eye(3), np.zeros(3), True), True).Shape()
        Rw, tw = W[f]
        if mir: A, o = b.M @ R @ b.M, b.M @ np.array(t, float); s = shapes[key]
        else: A, o = R, np.array(t, float)
        d.add(key, s, f"{p.name} {p.id}".replace(":", ""), p.color, move(None, Rw @ A, Rw @ o + tw)); n += 1
    path = os.path.join(folder, link.lower() + ".step"); d.write(path); return link, n, os.path.getsize(path)


def links(folder, skip=("W-", "CH-")):
    """Every link, without its cables, for a CAD assembly with working joints."""
    os.makedirs(folder, exist_ok=True); names = dict.fromkeys(JOINED.get(i[1], i[1]) for i in b.instances())
    with ProcessPoolExecutor(3) as ex: return list(ex.map(link_file, [(l, folder, tuple(skip)) for l in names]))


if __name__ == "__main__":
    b.build(); os.makedirs(f"{OUT}/parts", exist_ok=True)
    if sys.argv[1:2] == ["links"]: print(*links(sys.argv[2]), sep="\n"); sys.exit()
    ids = sys.argv[1:] or [p.id for p in rb.P if p.mat not in ("BUY", "CABLE") and not p.id.startswith("W-")]
    with ProcessPoolExecutor(3) as ex: res = list(ex.map(one, ids))
    for pid, v, m in res: abs(v/m - 1) > .02 and print("CHECK", pid, round(v), round(m))
    print(len(res), "parts, largest volume difference from the mesh %.2f %%" % max(100*abs(v/m - 1) for _, v, m in res))
