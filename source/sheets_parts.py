"""One A3 sheet per part: six views, two isometrics, a section, coordinates and the full build table."""

import os
import sys
import textwrap
from concurrent.futures import ProcessPoolExecutor
from typing import NamedTuple

import numpy as np

import build
import robot
import screws
from draw import (
    INK,
    PART_COLORS,
    RED,
    VIEWS,
    Scene,
    basis,
    dimension,
    hatch,
    iso,
    nice_scale,
    ordinates,
    paint,
    plt,
    sheet,
)
from dsl import AXES, DENSITY, centres, describe

OUT = os.path.join("..", "drawings", "parts")
MATERIAL_NAMES = {
    "AL7075": "7075-T6",
    "AL6061": "6061-T6",
    "STEEL": "42CrMo4",
    "PA12-CF": "PA12-CF (MJF)",
    "TPU": "TPU 85A",
    "PU": "PU 90A",
    "ABS": "ABS 4 mm",
    "RUBBER": "rubber, 70 Shore A",
    "PC": "Polycarbonate",
    "BUY": "bought in",
}

# The orthographic views share the left of the sheet. Sizes in sheet mm.
VIEW_AREA = 262  # width and height
GAP = 17  # between views
# Where each view goes: (column, row).
#            +Z
#      -X    -Y    +X    +Y
#            -Z
LAYOUT = {"-X": (0, 1), "-Y": (1, 1), "+X": (2, 1), "+Y": (3, 1), "+Z": (1, 0), "-Z": (1, 2)}
SMALL_TEXT = 5  # pt, the size below which a build table is reported


# ---- what to write ----
def feature_coordinates(part, axis):
    """Feature coordinates along a part axis (0, 1, 2) worth reading off a view."""
    found = []
    for op in part.ops:
        if op.turn:
            continue
        u_axis, _, depth_axis = AXES[op.axis]
        if op.kind == "box":
            found += op.data[axis]
            continue
        if axis == depth_axis:
            found += [] if op.cut else [op.lo, op.hi]
            continue
        side = 0 if axis == u_axis else 1
        if op.kind == "cyl":
            if op.n == 1 or not op.bc or op.n <= 8:
                found.append(op.data[side])
        elif op.kind == "plate" or len(op.data) <= 14:
            found += [point[side] for point in op.data]
    return found


def thinned(values, low, high, limit):
    """At most `limit` of the values between two ends, evenly picked."""
    values = sorted({round(x, 1) for x in values if low - 0.06 <= x <= high + 0.06})
    if len(values) > limit:
        picked = np.unique(np.linspace(0, len(values) - 1, limit).round().astype(int))
        values = [values[i] for i in picked]
    return values


def build_steps(part):
    """Build steps, with identical holes at different centres merged: a list of lists of steps."""
    groups, last_key = [], None
    for op in part.ops:
        key = None
        if op.kind == "cyl":
            radius = op.data[2]
            pattern = (op.n, op.bc, op.a0, op.at, op.turn)
            key = (op.axis, radius, op.lo, op.hi, op.label, op.cut, *pattern)
        if key and key == last_key:
            groups[-1].append(op)
        else:
            groups.append([op])
        last_key = key
    return groups


def step_text(group):
    text = describe(group[0])
    if len(group) == 1:
        return text
    u, v = {"x": "yz", "y": "xz", "z": "xy"}[group[0].axis]
    head, rest = text.split("; centre ", 1)
    tail = "; " + rest.split("; ", 1)[1] if "; " in rest else ""
    points = " ".join(f"({op.data[0]:g},{op.data[1]:g})" for op in group)
    return f"{head}; {len(group)} centres ({u},{v}): {points}{tail}"


def _tuple_text(values):
    return "(" + ", ".join(f"{x:g}" for x in values) + ")"


def table_lines(part, steps):
    """The right-hand column as (text, is a heading)."""
    lines = [("BUILD TABLE: do these in order, in part coordinates (mm)", True)]
    for number, group in enumerate(steps, 1):
        action = "CUT" if group[0].cut else "ADD"
        lines.append((f"{number}. {action}  {group[0].label}: {step_text(group)}", False))

    lines.append(("PLACEMENT: location, XYZ rotation in deg, parent frame", True))
    for link, loc, rot, *mirror in [(part.link, part.loc, part.rot), *part.more]:
        text = f"{link}: loc {_tuple_text(loc)}  rot {_tuple_text(rot)}"
        lines.append((text + ("  mirrored in Y" if mirror else ""), False))
    if part.link in ("shoulder", "jawL", "jawR") or part.link.startswith("arm"):
        text = "Left arm shown. Right arm: mirror each location and the mesh in Y."
        lines.append((text, False))

    if part.note:
        lines += [("NOTES", True), (part.note, False)]
    if part.mat != "BUY":
        text = (
            "General tolerance ISO 2768-mK; bearing seats as labelled; break edges 0.3; "
            "internal corners R3 min unless the function needs less."
        )
        lines.append((text, False))
    return lines


def draw_table(ax, lines):
    """Write the lines in the largest type that fits the column. Returns the type size."""
    fontsize = 7.2
    while True:
        characters = int(128 / (fontsize * 0.176))
        rows = [
            (row, heading)
            for text, heading in lines
            for row in textwrap.wrap(text, characters, subsequent_indent="" if heading else "    ")
        ]
        line_height = fontsize * 0.44
        if len(rows) * line_height < 262 or fontsize < 3.4:
            break
        fontsize -= 0.15

    ax.plot([282, 282], [6, 279], color=INK, lw=0.6)
    y = 274
    for text, heading in rows:
        weight = "bold" if heading else "normal"
        ax.text(286, y, text, fontsize=fontsize, weight=weight, va="top", color=INK)
        y -= line_height
    return fontsize


def _subtitle(part, mass, size):
    instances = [i for i in build.instances() if i.part.id == part.id]
    is_handed = (
        part.mat != "BUY"
        and any(i.mirrored for i in instances)
        and "ymmetric" not in part.note
        and "One part number" not in part.note
    )
    return "  |  ".join(
        [
            MATERIAL_NAMES[part.mat],
            part.make,
            f"{mass * 1000:,.0f} g each",
            f"{len(instances)} per robot{' (half mirrored)' if is_handed else ''}",
            f"{size[0]:.1f} x {size[1]:.1f} x {size[2]:.1f}",
        ]
    )


# ---- the drawing ----
class Layout(NamedTuple):
    """Centres and sizes of the view columns and rows on the sheet."""

    column_x: np.ndarray
    column_width: np.ndarray
    row_y: np.ndarray
    row_height: np.ndarray


def _view_scale(size):
    """The largest scale at which all the views fit, and its name."""
    x, y, z = size
    exact = min(
        (VIEW_AREA - 4 * GAP - 8) / (2 * x + 2 * y), (VIEW_AREA - 3 * GAP - 12) / (z + 2 * y), 5
    )
    scale, name = nice_scale(exact)
    if scale < exact * 0.72:  # a standard scale would waste too much of the sheet
        return exact, f"scale {exact:.3g}:1"
    return scale, name


def _layout(size, scale):
    x, y, z = size
    width = np.array([y, x, y, x]) * scale
    left = 8 + GAP / 2 + 4 + (VIEW_AREA - 8 - (width.sum() + 3 * GAP)) / 2
    column_x = left + np.cumsum(np.r_[0, width[:3] + GAP]) + width / 2
    height = np.array([y, z, y]) * scale
    top = 279 - 7 - (VIEW_AREA - 8 - (height.sum() + 2 * GAP)) / 2
    row_y = top - np.cumsum(np.r_[0, height[:2] + GAP]) - height / 2
    return Layout(column_x, width, row_y, height)


class PartSheet:
    """Draws one part on its sheet."""

    def __init__(self, part):
        self.part = part
        self.vertices, triangles = build.load_mesh(part.id)
        volume, *_ = build.mass_properties(self.vertices, triangles, 1.0)
        mass = part.mass or volume * DENSITY[part.mat]
        self.scene = Scene([(self.vertices, triangles, PART_COLORS[part.color], part.id)])
        self.low, self.high = self.vertices.min(0), self.vertices.max(0)
        self.size = self.high - self.low
        self.steps = build_steps(part)
        self.scale, scale_name = _view_scale(self.size)
        self.layout = _layout(self.size, self.scale)
        subtitle = _subtitle(part, mass, self.size)
        self.fig, self.ax = sheet(part.name, part.id, subtitle, scale_name)

    # ---- the six views ----
    def draw_view(self, name):
        column, row = LAYOUT[name]
        axes = basis(name)
        middle = axes @ ((self.low + self.high) / 2)
        centre = np.array([self.layout.column_x[column], self.layout.row_y[row]])
        origin = centre - middle[:2] * self.scale
        render = self.scene.render(name, 12 * self.scale)
        paint(self.ax, render, origin, self.scale, shade=0.45)

        low = render.low[:2] * self.scale + origin
        high = render.high[:2] * self.scale + origin
        self.ax.text(
            centre[0],
            high[1] + (2.2 if name != "+Z" else 9.6),
            VIEWS[name].caption,
            fontsize=5,
            ha="center",
            color=INK,
            weight="bold",
        )
        self._draw_datum_lines(origin, low, high)
        self._number_steps(name, axes, origin)
        if name in ("-Y", "+Z", "+X"):
            self._draw_coordinates(name, axes, origin, low, high)

    def _draw_datum_lines(self, origin, low, high):
        """Chain lines through the part origin."""
        style = dict(color=RED, lw=0.25, dashes=(8, 2, 2, 2), zorder=6)
        if low[0] - 1 <= origin[0] <= high[0] + 1:
            self.ax.plot([origin[0]] * 2, [low[1] - 1.5, high[1] + 1.5], **style)
        if low[1] - 1 <= origin[1] <= high[1] + 1:
            self.ax.plot([low[0] - 1.5, high[0] + 1.5], [origin[1]] * 2, **style)

    def _number_steps(self, name, axes, origin):
        """Red step numbers beside each hole or boss."""
        view_axis = int(np.argmax(np.abs(axes[2])))
        for number, group in enumerate(self.steps, 1):
            op = group[0]
            if op.kind != "cyl" or op.turn:
                continue
            u_axis, v_axis, depth_axis = AXES[op.axis]
            if depth_axis != view_axis or (name in ("+Y", "-X", "-Z") and not op.cut):
                continue
            centre = np.zeros(3)
            centre[u_axis], centre[v_axis] = centres(op)[0]
            beside = op.data[2] * self.scale * 0.72 + 0.2
            self.ax.text(
                *((axes @ centre)[:2] * self.scale + origin + beside),
                str(number),
                fontsize=4,
                color=RED,
                zorder=8,
                ha="left",
                va="bottom",
                clip_on=True,
            )

    def _draw_coordinates(self, name, axes, origin, low, high):
        """Coordinates along two edges of a view."""

        def values(direction, length):
            """Coordinates along a direction of the view, as many as a length has room for."""
            axis = int(np.argmax(np.abs(axes[direction])))
            sign = axes[direction][axis]
            ends = self.low[axis], self.high[axis]
            found = feature_coordinates(self.part, axis) + list(ends)
            return [sign * x for x in thinned(found, *ends, max(4, int(length / 1.9)))]

        across = values(0, high[0] - low[0] + 8)
        if name == "+Z":
            ordinates(self.ax, across, origin, self.scale, high[1], 0, 1)
        else:
            ordinates(self.ax, across, origin, self.scale, low[1], 0, -1)
        upwards = values(1, high[1] - low[1] + 8)
        if name == "-Y":
            ordinates(self.ax, upwards, origin, self.scale, low[0], 1, -1)
        else:
            ordinates(self.ax, upwards, origin, self.scale, high[0], 1, 1)

    def draw_overall_dimensions(self):
        x, y, z = self.size
        column_x, width, row_y, height = self.layout
        bottom, top = row_y[1] - height[1] / 2, row_y[1] + height[1] / 2
        left, right = column_x - width / 2, column_x + width / 2
        dimension(self.ax, (left[3], bottom), (right[3], bottom), (0, -5), f"X {x:.1f}")
        dimension(self.ax, (right[3], bottom), (right[3], top), (5, 0), f"Z {z:.1f}")
        dimension(self.ax, (left[0], bottom), (right[0], bottom), (0, -5), f"Y {y:.1f}")

    # ---- isometrics and section, in the corners ----
    def draw_corners(self):
        column_x, width, row_y, height = self.layout
        above = row_y[1] + height[1] / 2 + 7
        below = row_y[1] - height[1] / 2 - 9
        left_width = max(column_x[1] - width[1] / 2 - 14 - 10, 30)
        right_x = column_x[1] + width[1] / 2 + 13
        right_width = 276 - right_x
        top_height, bottom_height = 274 - above - 6, below - 14

        front, rear = iso(1, -1.2, 0.8), iso(-1.2, 1, -0.8)
        box = (10, above + 4, left_width, top_height)
        self._draw_in_box(self._large_render(front), box, "isometric, front-right above")
        box = (10, 13, left_width, bottom_height)
        self._draw_in_box(self._large_render(rear), box, "isometric, rear-left below")
        box = (right_x + right_width * 0.5, 13, right_width * 0.48, bottom_height)
        render = self._large_render(iso(1.2, 1, 0.7))
        self._draw_in_box(render, box, "isometric, front-left above")
        self._draw_section((right_x, above + 4, right_width * 0.98, top_height))

        legend = (
            "Red chain lines = part origin (0,0,0).\nBlue numbers are coordinates\n"
            "from that origin, not spacings.\nRed numbers are build-table steps."
        )
        x, y = right_x + right_width * 0.24, 13 + bottom_height * 0.55
        self.ax.text(x, y, legend, fontsize=5.2, ha="center", va="center", color=RED)

    def _large_render(self, view, clip=None):
        extent = np.ptp(self.vertices @ basis(view).T, axis=0)[:2]
        return self.scene.render(view, 700 / max(extent), clip=clip)

    def _draw_in_box(self, render, box, caption, cuts=()):
        """Fit a render into a sheet box (x, y, width, height)."""
        x, y, width, height = box
        extent = render.high[:2] - render.low[:2]
        largest = 4 * self.scale if self.scale < 1 else 5
        scale = min(width / extent[0], height / extent[1], largest)
        middle = (render.high + render.low)[:2] / 2
        origin = np.array([x + width / 2, y + height / 2]) - middle * scale
        shade = 0.4 if cuts else 1
        paint(self.ax, render, origin, scale, shade=shade, hidden=False, lw=0.4)
        for _, loops in cuts:
            hatch(self.ax, loops, origin, scale)
        style = dict(fontsize=5, ha="center", weight="bold", color=INK)
        self.ax.text(x + width / 2, y - 3, caption, **style)

    def _draw_section(self, box):
        part = self.part
        axis = "xyz".index(part.sec)
        view = ("+X", "-Y", "+Z")[axis]
        position = part.sec_at
        if not self.low[axis] < position < self.high[axis]:
            position = ((self.low + self.high) / 2)[axis]
        depth = position * basis(view)[2][axis]
        seen_from = VIEWS[view].caption.split("  ")[0]
        caption = f"SECTION at {part.sec.upper()} = {position:g}, {seen_from}"
        cuts = self.scene.section(view, depth)
        self._draw_in_box(self._large_render(view, clip=depth), box, caption, cuts)

    def save(self):
        os.makedirs(OUT, exist_ok=True)
        self.fig.savefig(f"{OUT}/{self.part.id}.pdf", dpi=300)
        self.fig.savefig(f"{OUT}/{self.part.id}.png", dpi=170)
        plt.close(self.fig)


def draw_part(part_id):
    """Draw and save one sheet. Returns the part id and the type size of its build table."""
    drawing = PartSheet(robot.PARTS_BY_ID[part_id])
    for view in LAYOUT:
        drawing.draw_view(view)
    drawing.draw_overall_dimensions()
    drawing.draw_corners()
    fontsize = draw_table(drawing.ax, table_lines(drawing.part, drawing.steps))
    drawing.save()
    return part_id, round(fontsize, 2)


def main():
    # Cables, their clips, the cable chain and the screws have no sheets.
    part_ids = sys.argv[1:] or [
        part.id
        for part in robot.ALL_PARTS
        if not build.is_cable(part) and not screws.is_screw(part.id)
    ]
    with ProcessPoolExecutor(12) as pool:
        results = list(pool.map(draw_part, part_ids))
    small = [result for result in results if result[1] < SMALL_TEXT]
    print(len(part_ids), "sheets; small text:", small)


if __name__ == "__main__":
    main()
