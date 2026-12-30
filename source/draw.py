"""Hidden-line drawing engine: depth-buffer visibility, vector edges, hatched sections, dimensions.

A Scene holds solid bodies in model millimetres. Scene.render() looks at them from one side, and the
functions below place the result on a sheet, whose axes are in sheet millimetres.
"""

from typing import NamedTuple

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import PathPatch
from matplotlib.path import Path

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "hatch.linewidth": 0.35})

INK, HIDDEN_INK, DIMENSION_INK, RED = "#15202b", "#9fb0bd", "#0b5fa5", "#c0392b"
PART_COLORS = {
    "alu": (0.80, 0.83, 0.86),
    "dark": (0.36, 0.41, 0.47),
    "steel": (0.68, 0.70, 0.73),
    "shell": (0.93, 0.92, 0.88),
    "rubber": (0.27, 0.28, 0.30),
    "motor": (0.22, 0.25, 0.30),
    "accent": (0.95, 0.55, 0.16),
    "clear": (0.78, 0.88, 0.93),
    "cable": (0.10, 0.10, 0.12),
    "loop": (0.13, 0.42, 0.72),
    "chain": (0.20, 0.20, 0.22),
    "red": (0.84, 0.18, 0.15),
}


# ---- directions to look from ----
class View(NamedTuple):
    right: tuple  # on the screen
    up: tuple
    toward: tuple  # the viewer
    caption: str


VIEWS = {
    "-Y": View((1, 0, 0), (0, 0, 1), (0, -1, 0), "from -Y  (Numpad 1)"),
    "+Y": View((-1, 0, 0), (0, 0, 1), (0, 1, 0), "from +Y  (Ctrl+Numpad 1)"),
    "+X": View((0, 1, 0), (0, 0, 1), (1, 0, 0), "from +X  (Numpad 3)"),
    "-X": View((0, -1, 0), (0, 0, 1), (-1, 0, 0), "from -X  (Ctrl+Numpad 3)"),
    "+Z": View((1, 0, 0), (0, 1, 0), (0, 0, 1), "from +Z  (Numpad 7)"),
    "-Z": View((1, 0, 0), (0, -1, 0), (0, 0, -1), "from -Z  (Ctrl+Numpad 7)"),
}


def iso(x, y, z):
    """The view from a direction, with z up."""
    toward = np.array([x, y, z], float)
    toward /= np.linalg.norm(toward)
    right = np.cross([0, 0, 1], toward)
    right /= np.linalg.norm(right)
    return right, np.cross(toward, right), toward


def basis(view):
    """Rows right, up and toward of a view: a name from VIEWS, or the result of iso()."""
    if isinstance(view, str):
        return np.array(VIEWS[view][:3], float)
    return np.array(view, float)


# ---- hidden-line rendering ----
class Body(NamedTuple):
    """A solid with its edges worked out: each edge has two faces."""

    vertices: np.ndarray
    triangles: np.ndarray
    color: np.ndarray
    name: str
    edges: np.ndarray
    face_a: np.ndarray
    face_b: np.ndarray
    normals: np.ndarray


class Render(NamedTuple):
    """One view of a scene. Segments and extent are in model mm, on the plane of the view."""

    image: np.ndarray  # RGBA
    tag: np.ndarray  # number of the body in each pixel, -1 for none
    visible: np.ndarray  # line segments
    hidden: np.ndarray
    extent: tuple  # of the image: left, right, bottom, top
    low: np.ndarray  # corner of the scene, along right, up and toward
    high: np.ndarray
    scale: float  # pixels per mm
    pad: int  # empty pixels round the image


def _with_edges(vertices, triangles, color, name):
    a, b, c = (vertices[triangles[:, corner]] for corner in range(3))
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    # Every edge turns up twice, once for each of its faces. Sorting puts the two together.
    edges = np.sort(np.vstack([triangles[:, pair] for pair in ([0, 1], [1, 2], [2, 0])]), 1)
    faces = np.tile(np.arange(len(triangles)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, faces = edges[order], faces[order]
    first = np.flatnonzero(np.all(edges[1:] == edges[:-1], 1))
    return Body(
        vertices,
        triangles,
        np.array(color),
        name,
        edges[first],
        faces[first],
        faces[first + 1],
        normals,
    )


LIGHT = np.array([-0.35, 0.5, 0.79])
SHARP_EDGE = 0.87  # edges are drawn where the cosine between their faces is below this


class Canvas:
    """A depth-buffered image."""

    def __init__(self, width, height, depth_limit=None):
        self.depth = np.full((height, width), -np.inf)
        self.image = np.ones((height, width, 4), np.float32)
        self.image[..., 3] = 0
        self.tag = np.full((height, width), -1, int)
        self.depth_limit = depth_limit

    def fill(self, corners, low, high, color, tag):
        """Draw a triangle of (x, y, depth) corners. low, high: the pixels it may cover."""
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = corners
        (x0, y0), (x1, y1) = low, high
        twice_area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(twice_area) < 1e-9:
            return
        x, y = np.arange(x0, x1 + 1), np.arange(y0, y1 + 1)[:, None]
        u = ((x - ax) * (cy - ay) - (cx - ax) * (y - ay)) / twice_area
        v = ((bx - ax) * (y - ay) - (x - ax) * (by - ay)) / twice_area
        depth = az + u * (bz - az) + v * (cz - az)

        window = slice(y0, y1 + 1), slice(x0, x1 + 1)
        inside = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        drawn = inside & (depth > self.depth[window])
        if self.depth_limit is not None:
            drawn &= depth <= self.depth_limit + 1e-6
        if not drawn.any():
            return
        self.depth[window][drawn] = depth[drawn]
        self.tag[window][drawn] = tag
        self.image[window][drawn] = (*color, 1)

    def farthest_neighbour(self):
        """For each pixel the farthest depth among itself and its eight neighbours."""
        height, width = self.depth.shape
        padded = np.pad(self.depth, 1, constant_values=-np.inf)
        shifted = [
            padded[1 + dy : height + 1 + dy, 1 + dx : width + 1 + dx]
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
        ]
        return np.min(shifted, 0)


def _shade(color, normal):
    """Colour of a face under the drawing's light, whichever side is seen."""
    if not normal[2] > 0:
        normal = -normal
    return np.clip(color * (0.62 + 0.42 * max(0, normal @ LIGHT)) + 0.05, 0, 1)


class Scene:
    """bodies: list of (vertices, triangles, colour, name) in one coordinate system."""

    def __init__(self, bodies):
        self.bodies = [_with_edges(*body) for body in bodies]

    def bounds(self, axes):
        """Lowest and highest corner along the rows of `axes`."""
        points = np.vstack([body.vertices @ axes.T for body in self.bodies])
        return points.min(0), points.max(0)

    def render(self, view, scale, clip=None, pad=2):
        """scale: pixels per mm. clip: keep only depth <= clip."""
        axes = basis(view)
        low, high = self.bounds(axes)
        width, height = np.ceil((high[:2] - low[:2]) * scale).astype(int) + 2 * pad + 1
        canvas = Canvas(width, height, clip)

        projected = []  # vertices as (pixel x, pixel y, depth in mm)
        for tag, body in enumerate(self.bodies):
            points = body.vertices @ axes.T
            points = np.column_stack([(points[:, :2] - low[:2]) * scale + pad, points[:, 2]])
            projected.append(points)
            self._fill_body(canvas, tag, body, points, body.normals @ axes.T)

        # A line counts as visible if it is no farther than this behind the surface around it.
        surface = canvas.farthest_neighbour() - (0.08 + 0.7 / scale)
        visible, hidden = [], []
        for body, points in zip(self.bodies, projected):
            edges = _drawn_edges(body, axes[2])
            _split_by_visibility(points, edges, surface, clip, visible, hidden)

        def in_mm(segments):
            pixels = np.concatenate([np.zeros((0, 2, 2)), *segments])
            return (pixels - pad) / scale + low[:2]

        extent = (
            low[0] - (pad + 0.5) / scale,
            low[0] + (width - pad - 0.5) / scale,
            low[1] - (pad + 0.5) / scale,
            low[1] + (height - pad - 0.5) / scale,
        )
        return Render(
            canvas.image, canvas.tag, in_mm(visible), in_mm(hidden), extent, low, high, scale, pad
        )

    @staticmethod
    def _fill_body(canvas, tag, body, points, normals):
        if canvas.depth_limit is None:
            faces = np.flatnonzero(normals[:, 2] > 1e-6)
        else:  # clipped open, so inner faces show too
            faces = np.flatnonzero(np.abs(normals[:, 2]) > 1e-6)
        corners = points[body.triangles[faces]][:, :, :2]
        low = np.ceil(corners.min(1) - 1e-6).astype(int)
        high = np.floor(corners.max(1) + 1e-6).astype(int)
        covers = np.all(high >= low, 1)  # skip triangles that cover no pixel centre
        for face, start, end in zip(faces[covers], low[covers].tolist(), high[covers].tolist()):
            color = _shade(body.color, normals[face])
            canvas.fill(points[body.triangles[face]].tolist(), start, end, color, tag)

    def section(self, view, depth):
        """Outlines of every body cut at a depth along the view normal: list of (body index, loops)."""
        axes = basis(view)
        cuts = []
        for index, body in enumerate(self.bodies):
            points = body.vertices @ axes.T
            heights = points[:, 2] - depth - 1.37e-4  # a little off, to miss flat faces
            loops = _cut_loops(points, body.triangles, heights)
            if loops:
                cuts.append((index, loops))
        return cuts


def _drawn_edges(body, toward):
    """Edges worth a line in a view: sharp ones, and the silhouette."""
    normals = body.normals
    sharp = (normals[body.face_a] * normals[body.face_b]).sum(1) < SHARP_EDGE
    facing = normals @ toward > 1e-6
    silhouette = facing[body.face_a] != facing[body.face_b]
    return body.edges[sharp | silhouette]


def _split_by_visibility(points, edges, surface, clip, visible, hidden):
    """Cut edges into visible and hidden segments (pixels), by sampling them about every 1.5 pixels."""
    start = points[edges[:, 0]]
    along = points[edges[:, 1]] - start
    length = np.hypot(along[:, 0], along[:, 1])
    long_enough = length >= 0.3
    if not long_enough.any():
        return
    start, along = start[long_enough], along[long_enough]
    counts = np.maximum(2, (length[long_enough] / 1.5).astype(int) + 1)

    # All samples of all edges in one row: which edge each belongs to, and its number on that edge.
    edge = np.repeat(np.arange(len(counts)), counts)
    number = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    is_first, is_last = number == 0, number == counts[edge] - 1
    samples = start[edge] + ((number + 0.5) / counts[edge])[:, None] * along[edge]

    height, width = surface.shape
    x = np.clip(np.rint(samples[:, 0]).astype(int), 0, width - 1)
    y = np.clip(np.rint(samples[:, 1]).astype(int), 0, height - 1)
    is_visible = samples[:, 2] >= surface[y, x]
    kept = np.ones(len(samples), bool) if clip is None else samples[:, 2] <= clip + 1e-6

    for wanted, segments in ((is_visible & kept, visible), (~is_visible & kept, hidden)):
        # A segment is a run of wanted samples on one edge.
        begins = np.flatnonzero(wanted & (is_first | ~np.r_[False, wanted[:-1]]))
        ends = np.flatnonzero(wanted & (is_last | ~np.r_[wanted[1:], False]))
        on = edge[begins]
        origin, direction = start[on, :2], along[on, :2]
        from_share = (number[begins] / counts[on])[:, None]
        to_share = ((number[ends] + 1) / counts[on])[:, None]
        segments.append(
            np.stack([origin + from_share * direction, origin + to_share * direction], 1)
        )


def _cut_loops(points, triangles, heights):
    """Closed outlines where triangles cross height zero."""
    above = heights[triangles] > 0
    crossing = triangles[above.any(1) & ~above.all(1)]

    # Each crossed triangle leads from one crossed edge to the next.
    next_edge = {}
    for triangle in crossing:
        crossed = []
        for i in range(3):
            a, b = triangle[i], triangle[(i + 1) % 3]
            if (heights[a] > 0) != (heights[b] > 0):
                crossed.append((tuple(sorted((a, b))), heights[a] > 0))
        (first, goes_down), (second, _) = crossed
        if goes_down:
            next_edge[first] = second
        else:
            next_edge[second] = first

    def crossing_point(edge):
        a, b = edge
        along = points[b] - points[a]
        return (points[a] + along * heights[a] / (heights[a] - heights[b]))[:2]

    loops = []
    while next_edge:
        start, edge = next_edge.popitem()
        loop = [crossing_point(start)]
        while edge != start and edge in next_edge:
            loop.append(crossing_point(edge))
            edge = next_edge.pop(edge)
        if len(loop) > 2:
            loops.append(np.array(loop))
    return loops


# ---- placing renders on a sheet ----
def paint(ax, render, at, scale, shade=1.0, hidden=True, lw=0.45):
    """Place a render with its model origin (0,0) at sheet point `at` (sheet mm), scale = sheet mm per model mm."""
    left, right, bottom, top = np.array(render.extent) * scale + [at[0], at[0], at[1], at[1]]
    image = render.image.copy()
    image[..., :3] = 1 - shade * (1 - image[..., :3])
    ax.imshow(
        image, extent=(left, right, bottom, top), origin="lower", interpolation="none", zorder=2
    )
    if hidden and len(render.hidden):
        dashed = LineCollection(
            render.hidden * scale + at,
            colors=HIDDEN_INK,
            linewidths=0.22,
            linestyles=(0, (3, 2)),
            zorder=3,
        )
        ax.add_collection(dashed)
    solid = LineCollection(
        render.visible * scale + at, colors=INK, linewidths=lw, capstyle="round", zorder=4
    )
    ax.add_collection(solid)


HATCHES = ("////", "\\\\\\\\", "xxxx", "----")


def hatch(ax, loops, at, scale, pattern=0, face="#ffffff"):
    """Fill the cut face of one body in a section."""
    points, codes = [], []
    for loop in loops:
        outline = loop * scale + at
        points += [*outline, outline[0]]
        codes += [Path.MOVETO] + [Path.LINETO] * (len(outline) - 1) + [Path.CLOSEPOLY]
    ax.add_patch(
        PathPatch(
            Path(points, codes),
            facecolor=face,
            edgecolor=RED,
            hatch=HATCHES[pattern % len(HATCHES)],
            lw=0.6,
            zorder=5,
        )
    )


def dimension(ax, start, end, offset, text, fontsize=5.2):
    """Linear dimension between two sheet points; offset = perpendicular vector to the dimension line."""
    start, end, offset = map(np.array, (start, end, offset))
    line_start, line_end = start + offset, end + offset
    outward = offset / np.linalg.norm(offset)
    for point, line_point in ((start, line_start), (end, line_end)):
        extension = zip(point + outward * 0.8, line_point + outward * 1.2)
        ax.plot(*extension, color=DIMENSION_INK, lw=0.25, zorder=6)
    arrow = dict(
        arrowstyle="<|-|>,head_width=.09,head_length=.22",
        color=DIMENSION_INK,
        lw=0.4,
        shrinkA=0,
        shrinkB=0,
    )
    ax.annotate("", line_start, line_end, arrowprops=arrow, zorder=6)
    ax.text(
        *((line_start + line_end) / 2 + outward * 1.4),
        text,
        color=DIMENSION_INK,
        fontsize=fontsize,
        ha="center",
        va="center",
        rotation=90 if abs(offset[0]) > abs(offset[1]) else 0,
        zorder=7,
    )


def _spread_out(positions, gap):
    """Push labels apart until neighbours are at least `gap` from each other."""
    positions = positions.copy()
    for _ in range(300):
        too_close = np.flatnonzero(np.diff(positions) < gap - 1e-3)
        if not len(too_close):
            break
        for i in too_close:
            push = (gap - (positions[i + 1] - positions[i])) / 2
            positions[i] -= push
            positions[i + 1] += push
    return positions


def ordinates(ax, values, at, scale, edge, along, side, fontsize=3.9, gap=1.75, reach=6):
    """Coordinate labels read from the part origin. along: 0 = horizontal axis, 1 = vertical; side: -1 below/left, +1 above/right."""
    values = sorted(set(round(v, 2) for v in values))
    if not values:
        return
    positions = np.array(values) * scale + at[along]
    vertical = along == 1
    if vertical:
        align = dict(rotation=0, ha="left" if side > 0 else "right", va="center")
    else:
        align = dict(rotation=90, ha="center", va="bottom" if side > 0 else "top")

    for value, position, label in zip(values, positions, _spread_out(positions, gap)):
        leader = [
            (position, edge + side * 0.6),
            (position, edge + side * reach * 0.35),
            (label, edge + side * reach * 0.75),
            (label, edge + side * reach),
        ]
        if vertical:
            leader = [(y, x) for x, y in leader]
        ax.plot(*zip(*leader), color=DIMENSION_INK, lw=0.18, zorder=6)
        x, y = leader[-1]
        if vertical:
            x = x + side * 0.4
        else:
            y = y + side * 0.4
        text = f"{value:.2f}".rstrip("0").rstrip(".")
        ax.text(
            x,
            y,
            "0" if text == "-0" else text,
            fontsize=fontsize,
            color=DIMENSION_INK,
            zorder=7,
            **align,
        )


def label_points(render, at, scale, names):
    """{name: (pixels, sheet point)}: a point on the largest visible patch of each named body."""
    points = {}
    for tag in np.unique(render.tag):
        if tag < 0:
            continue
        y, x = np.nonzero(render.tag == tag)
        if len(x) < 25:
            continue
        name = names[tag]
        middle = np.argmin((x - np.median(x)) ** 2 + (y - np.median(y)) ** 2)
        if name not in points or len(x) > points[name][0]:
            pixel = np.array([x[middle], y[middle]])
            in_mm = (pixel - render.pad) / render.scale + render.low[:2]
            points[name] = (len(x), in_mm * scale + at)
    return points


def balloons(ax, points, box, fontsize=5):
    """Labels in two side columns with leaders. points: name -> (weight, sheet point); box: left, right, bottom, top."""
    labels = sorted(
        ((name, point) for name, (_, point) in points.items()), key=lambda label: label[1][0]
    )
    half = (len(labels) + 1) // 2
    left, right, bottom, top = box
    for column, x, on_left in ((labels[:half], left, True), (labels[half:], right, False)):
        column.sort(key=lambda label: label[1][1])
        heights = _label_heights([point[1] for _, point in column], bottom, top)
        for (name, point), y in zip(column, heights):
            knee = x + (3 if on_left else -3)
            ax.plot([point[0], knee, x], [point[1], y, y], color=RED, lw=0.35, zorder=8)
            ax.plot(*point, "o", color=RED, ms=1.3, zorder=8)
            ax.text(
                x + (-0.8 if on_left else 0.8),
                y,
                name,
                fontsize=fontsize,
                ha="right" if on_left else "left",
                va="center",
                color=INK,
                zorder=9,
            )


def _label_heights(wanted, bottom, top):
    """Heights near the wanted ones (ascending), far enough apart to read and not above the top."""
    count = len(wanted)
    gap = min(7.5, (top - bottom) / max(count, 1))
    heights = np.array(wanted)
    for i in range(1, count):
        heights[i] = max(heights[i], heights[i - 1] + gap)
    if count and heights[-1] > top:
        heights[-1] = top
    for i in range(count - 2, -1, -1):
        heights[i] = min(heights[i], heights[i + 1] - gap)
    return heights


# ---- sheets ----
SHEET_WIDTH, SHEET_HEIGHT = 420, 297  # A3


def sheet(title, number, subtitle="", scale=""):
    """Blank A3 sheet with border and title strip; axes are in sheet millimetres."""
    w, h = SHEET_WIDTH, SHEET_HEIGHT
    fig = plt.figure(figsize=(w / 25.4, h / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.axis("off")
    ax.set_aspect("equal")
    ax.add_patch(plt.Rectangle((6, 6), w - 12, h - 12, fill=False, ec=INK, lw=0.9))
    ax.plot([6, w - 6], [h - 18, h - 18], color=INK, lw=0.6)

    style = dict(va="center", color=INK)
    ax.text(10, h - 12, title, fontsize=13, weight="bold", **style)
    ax.text(w - 10, h - 9.6, number, fontsize=9, weight="bold", ha="right", **style)
    strip = f"KESTREL bi-arm robot  |  mm, third angle  |  {scale or 'not to scale'}"
    ax.text(w - 10, h - 14.6, strip, fontsize=5.6, ha="right", **style)
    if subtitle:
        ax.text(w / 2, h - 12, subtitle, fontsize=6.4, ha="center", **style)
    return fig, ax


STANDARD_SCALES = [0.05, 0.1, 0.125, 0.2, 0.25, 1 / 3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5]


def nice_scale(limit):
    """Largest standard sheet scale not above a limit, and its name."""
    scale = max([s for s in STANDARD_SCALES if s <= limit], default=limit)
    return scale, (f"scale {scale:g}:1" if scale >= 1 else f"scale 1:{1 / scale:.3g}")
