"""Bending check of the chassis plate: a thin-plate finite element model clamped under the waist housing and loaded at one wheel.

Prints the corner stiffness, how uneven a floor the four rigid wheels can follow, the rocking frequency and the peak stress.

Every node of the grid has three unknowns: the deflection w, and the slopes dw/dy and -dw/dx.
Units are N, mm and MPa unless a name says otherwise.
"""

import json
import math
from typing import NamedTuple

import numpy as np
from matplotlib.path import Path
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

import robot
from dsl import centres, outline
from mobile_base import CASTER, STEER_AXES

ELEMENT_SIZE = 6.0
PLATE_WIDTH = 2 * 276  # of the square that the grid covers
CLAMP_RADIUS = 98  # the waist housing holds the plate inside this
HOUSING_RADIUS = 60  # of the disc that each steer housing keeps rigid

YOUNGS_MODULUS, POISSON, YIELD = 69e3, 0.33, 240  # 6061-T6
GRAVITY = 9.81
ROBOT_MASS = 82.0  # kg
UPPER_BODY_INERTIA = 40.0  # kg m2, ASSUMED, of the upper robot about the deck
DECK_HEIGHT = 204  # of the plate's middle above the floor
GRIP = 0.8  # friction of a tyre on the floor

OUTPUT = "../analysis/base_plate.json"


# ---- the plate ----
def has_material(points):
    """True where the chassis plate is solid."""
    solid = np.zeros(len(points), bool)
    for op in robot.PARTS_BY_ID["BS-01"].ops:
        if op.kind == "cyl":
            radius = op.data[2]
            offsets = [points - centre for centre in np.array(centres(op))]
            inside = np.any([np.hypot(*offset.T) < radius for offset in offsets], 0)
        else:
            inside = Path(outline(op)).contains_points(points)
        solid = solid & ~inside if op.cut else solid | inside
    return solid


# ---- one element ----
# The deflection of an element is a polynomial: these are the powers of x and y in its twelve terms.
POWERS = [
    (0, 0),
    (1, 0),
    (0, 1),
    (2, 0),
    (1, 1),
    (0, 2),
    (3, 0),
    (2, 1),
    (1, 2),
    (0, 3),
    (3, 1),
    (1, 3),
]


def derivative(x, y, times_x, times_y):
    """Every term of the polynomial at (x, y), differentiated this many times by x and by y."""
    terms = []
    for p, q in POWERS:
        factor = math.perm(p, times_x) * math.perm(q, times_y)
        terms.append(factor * x ** (p - times_x) * y ** (q - times_y) if factor else 0.0)
    return np.array(terms)


def element(size, thickness):
    """Stiffness of a square Kirchhoff element, and the matrix that gives the bending moments at its centre."""
    corners = [(0, 0), (size, 0), (size, size), (0, size)]
    unknowns_from_terms = np.array(
        [
            row
            for x, y in corners
            for row in (
                derivative(x, y, 0, 0),
                derivative(x, y, 0, 1),
                -derivative(x, y, 1, 0),
            )
        ]
    )
    terms_from_unknowns = np.linalg.inv(unknowns_from_terms)
    bending = (
        YOUNGS_MODULUS
        * thickness**3
        / 12
        / (1 - POISSON**2)
        * np.array([[1, POISSON, 0], [POISSON, 1, 0], [0, 0, (1 - POISSON) / 2]])
    )

    def curvature(x, y):
        rows = [
            -derivative(x, y, 2, 0),
            -derivative(x, y, 0, 2),
            -2 * derivative(x, y, 1, 1),
        ]
        return np.array(rows) @ terms_from_unknowns

    positions, weights = np.polynomial.legendre.leggauss(3)  # on -1 to 1
    positions, weights = (positions + 1) * size / 2, weights * size / 2
    stiffness = sum(
        weight_x * weight_y * curvature(x, y).T @ bending @ curvature(x, y)
        for x, weight_x in zip(positions, weights)
        for y, weight_y in zip(positions, weights)
    )
    return stiffness, bending @ curvature(size / 2, size / 2)


# ---- the whole plate ----
class Grid(NamedTuple):
    """The solid elements of the plate and the nodes they join."""

    node_x: np.ndarray
    node_y: np.ndarray
    unknowns: np.ndarray  # the twelve unknowns of each element
    used: np.ndarray  # nodes that an element touches


def make_grid():
    count = int(round(PLATE_WIDTH / ELEMENT_SIZE))
    lines = (np.arange(count + 1) - count / 2) * ELEMENT_SIZE
    middles = (lines[:-1] + lines[1:]) / 2
    x, y = np.meshgrid(middles, middles, indexing="ij")
    solid = has_material(np.column_stack([x.ravel(), y.ravel()])).reshape(count, count)

    i, j = np.argwhere(solid).T
    across = count + 1  # nodes along one side
    nodes = np.column_stack(
        [i * across + j, (i + 1) * across + j, (i + 1) * across + j + 1, i * across + j + 1]
    )
    unknowns = (nodes[:, :, None] * 3 + np.arange(3)).reshape(-1, 12)
    node_x, node_y = np.meshgrid(lines, lines, indexing="ij")
    return Grid(node_x.ravel(), node_y.ravel(), unknowns, np.unique(nodes))


def assemble(grid, element_stiffness):
    """Stiffness matrix of all the elements together."""
    elements, size = len(grid.unknowns), 3 * len(grid.node_x)
    rows = np.repeat(grid.unknowns, 12, 1).ravel()
    columns = np.tile(grid.unknowns, 12).ravel()
    values = np.tile(element_stiffness.ravel(), elements)
    return coo_matrix((values, (rows, columns)), shape=(size, size)).tocsc()


def constraints(grid):
    """The matrix that gives every unknown from the free ones.

    The waist housing clamps the middle. Each steer housing keeps a disc of the deck rigid, so its nodes follow
    the three motions of that corner: those are the first twelve free unknowns.
    """
    used_x, used_y = grid.node_x[grid.used], grid.node_y[grid.used]
    corner_of = np.full(len(grid.node_x), -1)
    for corner, (x, y) in enumerate(STEER_AXES):
        corner_of[grid.used[np.hypot(used_x - x, used_y - y) < HOUSING_RADIUS]] = corner
    moving = grid.used[np.hypot(used_x, used_y) >= CLAMP_RADIUS]

    entries = []  # (unknown, free unknown, factor)
    free = 12
    for node in moving:
        corner = corner_of[node]
        deflection, slope_y, slope_x = 3 * node, 3 * node + 1, 3 * node + 2
        if corner < 0:
            for unknown in (deflection, slope_y, slope_x):
                entries.append((unknown, free, 1.0))
                free += 1
            continue
        x, y = STEER_AXES[corner]
        entries += [
            (deflection, 3 * corner, 1.0),
            (deflection, 3 * corner + 1, grid.node_y[node] - y),
            (deflection, 3 * corner + 2, x - grid.node_x[node]),
            (slope_y, 3 * corner + 1, 1.0),
            (slope_x, 3 * corner + 2, 1.0),
        ]
    rows, columns, factors = zip(*entries)
    return coo_matrix((factors, (rows, columns)), shape=(3 * len(grid.node_x), free)).tocsc()


class Plate:
    """The chassis plate, ready to be loaded at its corners."""

    def __init__(self):
        plate = robot.PARTS_BY_ID["BS-01"].ops[0]
        self.thickness = float(plate.hi - plate.lo)
        self.grid = make_grid()
        stiffness, self.moments = element(ELEMENT_SIZE, self.thickness)
        self.constraints = constraints(self.grid)
        self.free_count = self.constraints.shape[1]
        reduced = self.constraints.T @ assemble(self.grid, stiffness) @ self.constraints
        self.factorised = splu(reduced.tocsc())

    def deflect(self, loads):
        """Free unknowns under a force and two moments at each corner: a 4 x 3 array."""
        forces = np.zeros(self.free_count)
        forces[:12] = np.ravel(loads)
        return self.factorised.solve(forces)

    def corner_flexibility(self):
        """Deflection of each corner (column) for 1 N at each corner (row), mm/N."""
        loads = np.zeros((4, 4, 3))
        loads[range(4), range(4), 0] = 1
        return np.array([self.deflect(load)[[0, 3, 6, 9]] for load in loads])

    def peak_stress(self, loads):
        """Von Mises stress at the surface, leaving out the highest 0.2 % of the elements."""
        displacement = self.constraints @ self.deflect(loads)
        moments = np.einsum("ij,ej->ei", self.moments, displacement[self.grid.unknowns])
        x, y, shear = (6 * moments / self.thickness**2).T
        von_mises = np.sqrt(x**2 - x * y + y**2 + 3 * shear**2)
        return float(np.percentile(von_mises, 99.8))


# ---- what the robot does to it ----
def load_cases(wheel_load):
    """{name: force and moments at each corner} for three hard moments."""
    standing = [(wheel_load, 0, 0)] * 4

    bump = np.zeros((4, 3))
    bump[0] = (3 * wheel_load, 0, 0)

    # Two wheels' load on one, with the tyre pushed outwards along the diagonal.
    x, y = STEER_AXES[0]
    moment = 2 * wheel_load * GRIP * DECK_HEIGHT / math.sqrt(2)
    tipping = np.zeros((4, 3))
    tipping[0] = (2 * wheel_load, -moment * np.sign(y), moment * np.sign(x))
    return dict(standing=standing, bump=bump, tipping=tipping)


def check_plate():
    plate = Plate()
    flexibility = plate.corner_flexibility()
    wheel_load = ROBOT_MASS * GRAVITY / 4
    stresses = {
        name: round(plate.peak_stress(loads), 1) for name, loads in load_cases(wheel_load).items()
    }

    # When one wheel lifts by h, the corners take a twist of h/4 each. A wheel leaves the floor when that uses up its load.
    twist = np.array([1, -1, -1, 1.0])
    floor_step = 4 * wheel_load * float((flexibility @ twist)[0])
    rocking = np.array([1, 1, -1, -1.0])
    rocking_stiffness = 4 * CASTER**2 / (flexibility @ rocking)[0]  # N mm/rad
    frequency = math.sqrt(rocking_stiffness / 1e3 / UPPER_BODY_INERTIA) / 2 / math.pi

    return dict(
        corner_stiffness_N_per_mm=round(1 / flexibility[0, 0], 1),
        floor_step_followed_mm=round(floor_step, 2),
        rocking_Hz=round(frequency, 1),
        stress_standing_MPa=stresses["standing"],
        stress_one_wheel_bump_3x_MPa=stresses["bump"],
        stress_tipping_on_one_wheel_with_side_grip_MPa=stresses["tipping"],
        yield_MPa=YIELD,
        wheel_load_N=round(wheel_load, 1),
    )


def main():
    result = check_plate()
    print(json.dumps(result, indent=1))
    with open(OUTPUT, "w") as file:
        json.dump(result, file, indent=1)


if __name__ == "__main__":
    main()
