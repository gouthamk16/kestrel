"""Tiny solid-modelling vocabulary. Every part is an ordered list of add/cut steps; the same
list produces the mesh (via Forma), the drawing callouts and the Blender build table.

Axis convention for profiles: axis z -> (u,v)=(x,y); axis y -> (u,v)=(x,z); axis x -> (u,v)=(y,z).
"""
import math
import numpy as np
from dataclasses import dataclass, field

AX = {"x": (1, 2, 0), "y": (0, 2, 1), "z": (0, 1, 2)}   # indices of u, v, w
DENS = {"AL7075": 2.81e-6, "AL6061": 2.70e-6, "STEEL": 7.85e-6, "PA12-CF": 1.10e-6, "TPU": 1.20e-6,
        "PU": 1.20e-6, "ABS": 1.05e-6, "RUBBER": 1.30e-6}


@dataclass
class Op:
    kind: str            # plate | cyl | box | poly
    axis: str
    data: tuple          # plate: circles (u,v,r); cyl: (u,v,r); box: sizes; poly: points
    lo: float
    hi: float
    label: str
    cut: bool = False
    n: int = 1           # circular pattern count
    bc: float = 0.0      # circular pattern radius
    a0: float = 0.0      # first hole angle, degrees from +u towards +v
    at: tuple = ()       # hole angles in degrees, for patterns that are not evenly spaced
    turn: tuple = None   # (axis, degrees, pivot) applied last


@dataclass
class Part:
    id: str
    name: str
    mat: str
    link: str
    ops: list
    loc: tuple = (0, 0, 0)       # placement of the part origin in the link frame, mm
    rot: tuple = (0, 0, 0)       # XYZ Euler, degrees (Blender order XYZ)
    more: list = field(default_factory=list)   # further placements (link, loc, rot)
    mass: float = None           # kg, bought-in parts only
    color: str = "alu"
    note: str = ""
    make: str = "CNC"
    sec: str = "y"               # section plane normal, through the part origin or sec_at
    sec_at: float = 0.0


def plate(axis, circles, lo, hi, label, **k): return Op("plate", axis, tuple(circles), lo, hi, label, **k)
def cyl(axis, u, v, r, lo, hi, label, **k): return Op("cyl", axis, (u, v, r), lo, hi, label, **k)
def poly(axis, pts, lo, hi, label, **k): return Op("poly", axis, tuple(pts), lo, hi, label, **k)


def box(x, y, z, label, **k):
    """x, y, z are (min, max) ranges."""
    return Op("box", "z", (x, y, z), z[0], z[1], label, **k)


def cut(op):
    op.cut = True
    return op


def hull(pts):
    pts = sorted(set((round(x, 6), round(y, 6)) for x, y in pts))
    def half(ps):
        h = []
        for p in ps:
            while len(h) > 1 and (h[-1][0]-h[-2][0])*(p[1]-h[-2][1]) - (h[-1][1]-h[-2][1])*(p[0]-h[-2][0]) <= 1e-9:
                h.pop()
            h.append(p)
        return h[:-1]
    return half(pts) + half(pts[::-1])


def segs(r): return 16 if r < 3 else 24 if r < 12 else 48 if r < 45 else 72


def outline(op):
    if op.kind == "plate":
        return hull([(u + r*math.cos(2*math.pi*i/s), v + r*math.sin(2*math.pi*i/s))
                     for u, v, r in op.data for s in [segs(r)] for i in range(s)])
    if op.kind == "poly":
        return list(op.data)
    (x0, x1), (y0, y1), _ = op.data
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def ccw(p):
    a = sum(p[i-1][0]*p[i][1] - p[i][0]*p[i-1][1] for i in range(len(p)))
    return p if a > 0 else p[::-1]


def euler(d):
    x, y, z = np.radians(d); c, s = np.cos, np.sin
    Rx = np.array([[1,0,0],[0,c(x),-s(x)],[0,s(x),c(x)]]); Ry = np.array([[c(y),0,s(y)],[0,1,0],[-s(y),0,c(y)]])
    Rz = np.array([[c(z),-s(z),0],[s(z),c(z),0],[0,0,1]])
    return Rz @ Ry @ Rx


def aim(out, cable):
    """XYZ Euler angles that point a motor's +Z along out and its +X, the cable side, along cable."""
    z, x = np.array(out, float), np.array(cable, float); R = np.column_stack([x, np.cross(z, x), z])
    if abs(R[2,0]) > .9999: a, c = math.atan2(-R[1,2], R[1,1]), 0.0
    else: a, c = math.atan2(R[2,1], R[2,2]), math.atan2(R[1,0], R[0,0])
    e = tuple(round(math.degrees(v), 6) + 0.0 for v in (a, -math.asin(max(-1, min(1, R[2,0]))), c)); assert np.allclose(euler(e), R, atol=1e-6)
    return e


def centres(op):
    if op.kind != "cyl": return []
    u, v, _ = op.data
    if op.n == 1 and not op.bc: return [(u, v)]
    return [(u + op.bc*math.cos(math.radians(a)), v + op.bc*math.sin(math.radians(a)))
            for a in op.at or [op.a0 + 360*i/op.n for i in range(op.n)]]


def forma(part):
    """Forma-Pipe source for one part, in millimetres."""
    out = []
    for i, op in enumerate(part.ops):
        profs = ([[(cu + op.data[2]*math.cos(2*math.pi*(k+.5)/s), cv + op.data[2]*math.sin(2*math.pi*(k+.5)/s))
                   for k in range(s)] for cu, cv in centres(op) for s in [segs(op.data[2])]]
                 if op.kind == "cyl" else [ccw(outline(op))])
        for j, p in enumerate(profs):
            lo, hi = (-op.hi, -op.lo) if op.axis == "y" else (op.lo, op.hi)
            e = f"extrude2d([{','.join(f'({u:.4f},{v:.4f})' for u, v in p)}],{lo:.4f},{hi:.4f})"
            if op.axis == "y":
                # (x, z) profile: rotating +90 about X maps profile v to +z and extrusion to -y
                e += " | rot(90,0,0)"
            elif op.axis == "x":
                e += " | rot(90,0,90)"
            if op.turn:
                a, d, (px, py, pz) = op.turn
                e += (f" | move({-px:.4f},{-py:.4f},{-pz:.4f}) | rot({','.join(str(d if a == c else 0) for c in 'xyz')})"
                      f" | move({px:.4f},{py:.4f},{pz:.4f})")
            out.append(f"_t{i}_{j} = {e}")
            out.append(f"p = _t{i}_{j}" if not (i or j) else f"p = p | {'cut' if op.cut else 'add'}(_t{i}_{j})")
    return "\n".join(out) + "\n"


def describe(op):
    """Plain-language dimensions for the build table."""
    f = lambda v: f"{v:.2f}".rstrip("0").rstrip(".").replace("-0", "0") if abs(v) < 5e-3 else f"{v:.2f}".rstrip("0").rstrip(".")
    u, v = {"x": "yz", "y": "xz", "z": "xy"}[op.axis]
    span = f"{op.axis} {f(op.lo)} to {f(op.hi)}"
    if op.kind == "cyl":
        cu, cv, r = op.data
        s = f"D{f(2*r)} cylinder along {op.axis.upper()}, {span}"
        s += f"; centre {u}={f(cu)}, {v}={f(cv)}"
        if op.bc: s += f"; {op.n} off on PCD {f(2*op.bc)}, " + (f"at {', '.join(f(a) for a in op.at)}" if op.at else f"first at {f(op.a0)}") + f" deg from +{u} to +{v}"
    elif op.kind == "box":
        (x0, x1), (y0, y1), (z0, z1) = op.data
        s = f"Box {f(x1-x0)} x {f(y1-y0)} x {f(z1-z0)}; x {f(x0)} to {f(x1)}, y {f(y0)} to {f(y1)}, z {f(z0)} to {f(z1)}"
    elif op.kind == "plate":
        s = f"Plate {span}; outline = hull of circles ({u},{v},R): " + " ".join(f"({f(a)},{f(b)},{f(c)})" for a, b, c in op.data)
    elif len(op.data) > 14:
        s = f"Toothed/curved profile, {len(op.data)} points, extruded {span}"
    else:
        s = f"Prism {span}; ({u},{v}) points: " + " ".join(f"({f(a)},{f(b)})" for a, b in op.data)
    if op.turn: s += f"; then rotate {f(op.turn[1])} deg about {op.turn[0].upper()} at ({', '.join(f(c) for c in op.turn[2])})"
    return s
