"""Tiny solid-modelling vocabulary. Every part is an ordered list of add/cut steps; the same
list produces the mesh (via Forma), the drawing callouts and the Blender build table.

Shapes are drawn as a flat profile in (u, v) and extruded along an axis from `lo` to `hi`, in mm:
axis z -> (u, v) = (x, y); axis y -> (u, v) = (x, z); axis x -> (u, v) = (y, z).

Shapes: plate (hull of circles), cyl, poly, box. Wrap one in cut() to remove it instead of adding it.
A tube is a cable: it is swept along a curve here, not made by Forma.
"""

import math
from dataclasses import dataclass, field

import numpy as np

# Which of x, y, z are the profile's u and v, and the extrusion axis itself.
AXES = {"x": (1, 2, 0), "y": (0, 2, 1), "z": (0, 1, 2)}
DENSITY = {  # kg/mm3
    "AL7075": 2.81e-6,
    "AL6061": 2.70e-6,
    "STEEL": 7.85e-6,
    "PA12-CF": 1.10e-6,
    "TPU": 1.20e-6,
    "PU": 1.20e-6,
    "ABS": 1.05e-6,
    "RUBBER": 1.30e-6,
    "PC": 1.20e-6,
    "CABLE": 2.6e-6,
}


@dataclass
class Op:
    """One step in making a part: a shape that is added, or cut away."""

    kind: str  # plate | cyl | box | poly | tube
    axis: str
    # plate: circles (u, v, r); cyl: (u, v, r); box: (min, max) for x, y, z; poly: points;
    # tube: (points (x, y, z), r)
    data: tuple
    lo: float
    hi: float
    label: str
    cut: bool = False
    n: int = 1  # circular pattern count
    bc: float = 0.0  # circular pattern radius ("bolt circle")
    a0: float = 0.0  # first hole angle, degrees from +u towards +v
    at: tuple = ()  # hole angles in degrees, for patterns that are not evenly spaced
    turn: tuple = None  # (axis, degrees, pivot) applied last


@dataclass
class Part:
    """A part: how it is made, and every place it is used."""

    id: str
    name: str
    mat: str
    link: str  # the frame it is fixed to
    ops: list
    loc: tuple = (0, 0, 0)  # placement of the part origin in the link frame, mm
    rot: tuple = (0, 0, 0)  # XYZ Euler, degrees (Blender order XYZ)
    more: list = field(default_factory=list)  # further placements (link, loc, rot[, "mirror"])
    mass: float = None  # kg, bought-in parts only
    color: str = "alu"
    note: str = ""
    make: str = "CNC"
    sec: str = "y"  # section plane normal, through the part origin or sec_at
    sec_at: float = 0.0


# ---- shapes ----
def plate(axis, circles, lo, hi, label, **options):
    """A plate whose outline is a belt stretched round some circles (u, v, radius)."""
    return Op("plate", axis, tuple(circles), lo, hi, label, **options)


def cyl(axis, u, v, r, lo, hi, label, **options):
    """A cylinder, or a ring of `n` of them on a circle of radius `bc`."""
    return Op("cyl", axis, (u, v, r), lo, hi, label, **options)


def poly(axis, pts, lo, hi, label, **options):
    """A prism with these corner points (u, v)."""
    return Op("poly", axis, tuple(pts), lo, hi, label, **options)


def box(x, y, z, label, **options):
    """x, y, z are (min, max) ranges."""
    return Op("box", "z", (x, y, z), z[0], z[1], label, **options)


INSIDE_CORNER = 3  # mm, the radius a 6 mm cutter leaves


def window(axis, u, v, lo, hi, label, r=INSIDE_CORNER):
    """Cut a rectangular opening with round corners. u, v are (min, max) ranges."""
    corners = [(a, b, r) for a in (u[0] + r, u[1] - r) for b in (v[0] + r, v[1] - r)]
    return cut(plate(axis, corners, lo, hi, label))


def tube(path, r, label, **options):
    """A round cable of radius r along a smooth curve through path, a list of (x, y, z)."""
    points = tuple(tuple(float(c) for c in point) for point in path)
    return Op("tube", "z", (points, r), 0, 0, label, **options)


def cut(op):
    """Remove this shape instead of adding it."""
    op.cut = True
    return op


# ---- outlines ----
def hull(points):
    """Convex hull of 2-D points, by Andrew's monotone chain."""
    points = sorted(set((round(x, 6), round(y, 6)) for x, y in points))

    def turns_right(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) <= 1e-9

    def half(ordered):
        chain = []
        for point in ordered:
            while len(chain) > 1 and turns_right(chain[-2], chain[-1], point):
                chain.pop()
            chain.append(point)
        return chain[:-1]

    return half(points) + half(points[::-1])


def segments(radius):
    """How many straight edges stand in for a circle."""
    if radius < 3:
        return 16
    if radius < 12:
        return 24
    if radius < 45:
        return 48
    return 72


def outline(op):
    """Corner points (u, v) of a plate, poly or box."""
    if op.kind == "plate":
        points = []
        for u, v, r in op.data:
            count = segments(r)
            for i in range(count):
                angle = 2 * math.pi * i / count
                points.append((u + r * math.cos(angle), v + r * math.sin(angle)))
        return hull(points)
    if op.kind == "poly":
        return list(op.data)
    (x0, x1), (y0, y1), _ = op.data
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def counterclockwise(points):
    """The same outline, running counterclockwise."""
    twice_area = sum(
        points[i - 1][0] * points[i][1] - points[i][0] * points[i - 1][1]
        for i in range(len(points))
    )
    return points if twice_area > 0 else points[::-1]


def centres(op):
    """Centre (u, v) of every cylinder in a cyl step."""
    if op.kind != "cyl":
        return []
    u, v, _ = op.data
    if op.n == 1 and not op.bc:
        return [(u, v)]
    angles = op.at or [op.a0 + 360 * i / op.n for i in range(op.n)]
    return [
        (u + op.bc * math.cos(math.radians(a)), v + op.bc * math.sin(math.radians(a)))
        for a in angles
    ]


# ---- rotations ----
def euler(degrees):
    """Rotation matrix for XYZ Euler angles in degrees."""
    x, y, z = np.radians(degrees)
    cos, sin = np.cos, np.sin
    about_x = np.array([[1, 0, 0], [0, cos(x), -sin(x)], [0, sin(x), cos(x)]])
    about_y = np.array([[cos(y), 0, sin(y)], [0, 1, 0], [-sin(y), 0, cos(y)]])
    about_z = np.array([[cos(z), -sin(z), 0], [sin(z), cos(z), 0], [0, 0, 1]])
    return about_z @ about_y @ about_x


def aim(out, cable):
    """XYZ Euler angles that point a motor's +Z along out and its +X, the cable side, along cable."""
    z, x = np.array(out, float), np.array(cable, float)
    x = x / np.linalg.norm(x)
    rotation = np.column_stack([x, np.cross(z, x), z])
    if abs(rotation[2, 0]) > 0.9999:  # pointing straight up or down: x and z turn the same way
        about_x, about_z = math.atan2(-rotation[1, 2], rotation[1, 1]), 0.0
    else:
        about_x = math.atan2(rotation[2, 1], rotation[2, 2])
        about_z = math.atan2(rotation[1, 0], rotation[0, 0])
    about_y = -math.asin(max(-1, min(1, rotation[2, 0])))
    # Adding 0.0 turns -0.0 into 0.0.
    angles = tuple(round(math.degrees(a), 6) + 0.0 for a in (about_x, about_y, about_z))
    assert np.allclose(euler(angles), rotation, atol=1e-6)
    return angles


# ---- cables ----
LEAST_BEND = 3.0  # least bend radius of a bundle along its centre line, in bundle radii


def bend_radii(points):
    """Bend radius at every inner point of a polyline: that of the circle through it and its neighbours."""

    def length(vectors):
        return np.linalg.norm(vectors, axis=1)

    a, b, c = points[:-2], points[1:-1], points[2:]
    twice_area = length(np.cross(b - a, c - a))
    return length(b - a) * length(c - b) * length(c - a) / np.maximum(2 * twice_area, 1e-9)


def distances_along(points):
    """How far along a polyline each of its points is."""
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def resampled(points, distances):
    """Points at these distances along a polyline."""
    along = distances_along(points)
    return np.column_stack([np.interp(distances, along, points[:, i]) for i in range(3)])


def curve(path, step=4.0, bend=0.0):
    """Points about step mm apart on a smooth curve through path.

    Corners tighter than the bend radius are relaxed, as a real cable would.
    """
    points = _spline(path, step)
    if not bend:
        return points
    length = distances_along(points)[-1]
    points = resampled(points, np.linspace(0, length, max(4, int(length / step) + 1)))
    for _ in range(3000):
        too_tight = bend_radii(points) < bend
        if not too_tight.any():
            break
        # Pull each tight corner, and two points either side of it, halfway towards a straight line.
        pulled = np.convolve(too_tight, [1, 1, 1, 1, 1], "same") > 0
        midpoints = (points[:-2] + points[2:]) / 2
        points[1:-1] += 0.5 * pulled[:, None] * (midpoints - points[1:-1])
    return points


def _spline(path, step):
    """Centripetal Catmull-Rom curve through path. This form has no loops or overshoot."""
    path = np.array(path, float)
    before, after = 2 * path[0] - path[1], 2 * path[-1] - path[-2]
    path = np.vstack([before, path, after])
    points = [path[1]]
    for a, b, c, d in zip(path, path[1:], path[2:], path[3:]):
        ab, bc, cd = (
            max(np.linalg.norm(end - start), 1e-9) ** 0.5 for start, end in ((a, b), (b, c), (c, d))
        )
        slope_b = bc * ((b - a) / ab - (c - a) / (ab + bc) + (c - b) / bc)
        slope_c = bc * ((c - b) / bc - (d - b) / (bc + cd) + (d - c) / cd)
        count = max(2, int(np.ceil(np.linalg.norm(c - b) / step)))
        for t in np.arange(1, count + 1) / count:
            points.append(
                (2 * t**3 - 3 * t * t + 1) * b
                + (t**3 - 2 * t * t + t) * slope_b
                + (3 * t * t - 2 * t**3) * c
                + (t**3 - t * t) * slope_c
            )
    return np.array(points)


def sweep_mesh(path, r, sides=10):
    """Closed tube mesh around a curve: vertices and triangles."""
    points = curve(path, bend=LEAST_BEND * r)
    count = len(points)
    tangents = np.gradient(points, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1)[:, None]

    # Carry one sideways direction along the curve, so that the rings do not twist.
    is_upright = abs(tangents[0][2]) >= 0.9
    sideways = np.cross(tangents[0], [1.0, 0, 0] if is_upright else [0, 0, 1.0])
    angles = 2 * np.pi * np.arange(sides) / sides
    rings = []
    for point, tangent in zip(points, tangents):
        sideways = sideways - tangent * (sideways @ tangent)
        sideways /= np.linalg.norm(sideways)
        across = np.cross(tangent, sideways)
        circle = np.cos(angles)[:, None] * sideways + np.sin(angles)[:, None] * across
        rings.append(point + r * circle)
    vertices = np.vstack([*rings, points[0], points[-1]])

    triangles = []
    for ring in range(count - 1):
        for side in range(sides):
            p = ring * sides + side
            q = ring * sides + (side + 1) % sides
            triangles += [(p, q, q + sides), (p, q + sides, p + sides)]
    first_centre, last_centre = count * sides, count * sides + 1
    last_ring = (count - 1) * sides
    for side in range(sides):
        following = (side + 1) % sides
        triangles.append((first_centre, following, side))
        triangles.append((last_centre, last_ring + side, last_ring + following))
    return vertices, np.array(triangles)


# ---- output ----
def _profiles(op):
    """The closed outlines a step extrudes: one for each cylinder, else just one."""
    if op.kind != "cyl":
        return [counterclockwise(outline(op))]
    radius = op.data[2]
    count = segments(radius)
    angles = [2 * math.pi * (k + 0.5) / count for k in range(count)]
    return [
        [(u + radius * math.cos(a), v + radius * math.sin(a)) for a in angles]
        for u, v in centres(op)
    ]


def _forma_extrusion(op, profile):
    """A Forma-Pipe expression for one extruded outline."""
    # On axis y the (x, z) profile is rotated +90 about X, which maps profile v to +z and extrusion to -y.
    lo, hi = (-op.hi, -op.lo) if op.axis == "y" else (op.lo, op.hi)
    points = ",".join(f"({u:.4f},{v:.4f})" for u, v in profile)
    expression = f"extrude2d([{points}],{lo:.4f},{hi:.4f})"
    if op.axis == "y":
        expression += " | rot(90,0,0)"
    elif op.axis == "x":
        expression += " | rot(90,0,90)"
    if op.turn:
        axis, degrees, (x, y, z) = op.turn
        angles = ",".join(str(degrees if axis == name else 0) for name in "xyz")
        expression += (
            f" | move({-x:.4f},{-y:.4f},{-z:.4f}) | rot({angles}) | move({x:.4f},{y:.4f},{z:.4f})"
        )
    return expression


def forma(part):
    """Forma-Pipe source for one part, in millimetres."""
    lines = []
    for i, op in enumerate(part.ops):
        for j, profile in enumerate(_profiles(op)):
            shape = f"_t{i}_{j}"
            lines.append(f"{shape} = {_forma_extrusion(op, profile)}")
            if i == j == 0:
                lines.append(f"p = {shape}")
            else:
                lines.append(f"p = p | {'cut' if op.cut else 'add'}({shape})")
    return "\n".join(lines) + "\n"


def _number(value):
    """A dimension to at most two decimals, without trailing zeros."""
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _point(values):
    return "(" + ",".join(_number(v) for v in values) + ")"


def describe(op):
    """Plain-language dimensions for the build table."""
    if op.kind == "tube":
        path, radius = op.data
        points = " ".join("(%g, %g, %g)" % point for point in path)
        return f"Cable D{2 * radius:g} through {points}"
    u, v = {"x": "yz", "y": "xz", "z": "xy"}[op.axis]
    span = f"{op.axis} {_number(op.lo)} to {_number(op.hi)}"
    if op.kind == "cyl":
        text = _describe_cylinder(op, u, v, span)
    elif op.kind == "box":
        size = " x ".join(_number(high - low) for low, high in op.data)
        ranges = ", ".join(
            f"{axis} {_number(low)} to {_number(high)}" for axis, (low, high) in zip("xyz", op.data)
        )
        text = f"Box {size}; {ranges}"
    elif op.kind == "plate":
        circles = " ".join(_point(circle) for circle in op.data)
        text = f"Plate {span}; outline = hull of circles ({u},{v},R): {circles}"
    elif len(op.data) > 14:
        text = f"Toothed/curved profile, {len(op.data)} points, extruded {span}"
    else:
        text = f"Prism {span}; ({u},{v}) points: " + " ".join(_point(p) for p in op.data)
    if op.turn:
        axis, degrees, pivot = op.turn
        where = ", ".join(_number(c) for c in pivot)
        text += f"; then rotate {_number(degrees)} deg about {axis.upper()} at ({where})"
    return text


def _describe_cylinder(op, u, v, span):
    centre_u, centre_v, radius = op.data
    text = (
        f"D{_number(2 * radius)} cylinder along {op.axis.upper()}, {span}"
        f"; centre {u}={_number(centre_u)}, {v}={_number(centre_v)}"
    )
    if op.bc:
        if op.at:
            where = f"at {', '.join(_number(a) for a in op.at)}"
        else:
            where = f"first at {_number(op.a0)}"
        text += f"; {op.n} off on PCD {_number(2 * op.bc)}, {where} deg from +{u} to +{v}"
    return text
