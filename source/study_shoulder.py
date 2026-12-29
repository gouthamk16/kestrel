"""Shoulder orientation study: how much of the two-hand work volume both arms can really use."""

import itertools
import json
from multiprocessing import Pool

import numpy as np

from kinematics import LIMITS, fk, ik, jacobian, rot, shoulder_rotation

OUTPUT = "../analysis/shoulder_study.json"
SWEEPS = (0, 10, 20, 30)  # deg
DROOPS = (-20, -10, 0, 10, 20, 30)
SWIVELS = np.linspace(-np.pi, np.pi, 36, endpoint=False)  # elbow positions to try
ROTATION_WEIGHT = np.array([[1]] * 3 + [[0.25]] * 3)  # 1 rad counts as much as 0.25 m

rng = np.random.default_rng(0)


# ---- hand poses to reach ----
def tool_rotation(forward, roll=0.0):
    """A hand rotation with the fingers pointing along `forward`."""
    z = -np.asarray(forward, float) / np.linalg.norm(forward)
    y = np.cross(z, [1, 0, 0]) if abs(z[0]) < 0.9 else np.cross(z, [0, 0, 1.0])
    y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], -1) @ rot("z", roll)


DIRECTIONS = [(0, 0, -1), (1, 0, 0), (1, 0, -1), (0, -1, 0), (0.7, -0.7, 0), (0, -0.7, -0.7)]
TOOLS = [tool_rotation(forward, roll) for forward in DIRECTIONS for roll in (0, np.pi / 2)]
POINTS = np.array(
    list(
        itertools.product(
            np.linspace(0.25, 0.65, 5), np.linspace(-0.30, 0.30, 7), np.linspace(-0.5, 0.2, 6)
        )
    )
)


# ---- score of one shoulder ----
def isotropy(q, shoulder):
    """Smallest over largest singular value of the Jacobian: how evenly the hand can move."""
    singular_values = np.linalg.svd(jacobian(q, shoulder) * ROTATION_WEIGHT, compute_uv=False)
    return singular_values[-1] / singular_values[0]


def score(angles):
    """Share of the hand poses that one arm, and both arms, can reach with a (sweep, droop) in degrees."""
    shoulder = shoulder_rotation(*np.radians(angles))
    reached = np.zeros((len(POINTS), len(TOOLS)))
    isotropies = []
    for i, point in enumerate(POINTS):
        for j, tool in enumerate(TOOLS):
            solutions, valid = ik(point, tool, shoulder, SWIVELS)
            if not valid.any():
                continue
            reached[i, j] = 1
            tried = solutions[valid][rng.integers(valid.sum(), size=min(6, valid.sum()))]
            isotropies.append(max(isotropy(q, shoulder) for q in tried))
    # The other arm reaches a point if this one reaches its mirror image.
    mirrored = [
        int(np.argmin(np.linalg.norm(POINTS - point * [1, -1, 1], axis=1))) for point in POINTS
    ]
    both = reached * reached[mirrored]
    return dict(
        sweep=angles[0],
        droop=angles[1],
        single=reached.mean(),
        both=both.mean(),
        iso=float(np.mean(isotropies)),
    )


def check_kinematics():
    """The inverse kinematics must reproduce the forward ones, and the Jacobian their slope."""
    shoulder = shoulder_rotation(0.2, 0.3)
    worst, solved, step = 0, 0, 1e-6
    for _ in range(300):
        q = rng.uniform(LIMITS[:, 0] * 0.95, LIMITS[:, 1] * 0.95)
        position, rotation, *_ = fk(q, shoulder)
        solutions, valid = ik(position, rotation, shoulder, np.linspace(-np.pi, np.pi, 24))
        solved += valid.any()
        if len(solutions):
            positions, rotations, *_ = fk(solutions, shoulder)
            worst = max(
                worst,
                np.abs(positions - position).max(),
                np.abs(rotations - rotation).max(),
            )
        slope = np.array(
            [(fk(q + step * np.eye(7)[k], shoulder)[0] - position) / step for k in range(7)]
        ).T
        assert np.abs(slope - jacobian(q, shoulder)[:3]).max() < 1e-4
    print("IK/FK worst error", worst, "solved", solved, "/300")


def main():
    check_kinematics()
    with Pool(14) as pool:
        results = pool.map(score, itertools.product(SWEEPS, DROOPS))
    for result in sorted(results, key=lambda r: -r["both"]):
        print({name: round(value, 3) for name, value in result.items()})
    with open(OUTPUT, "w") as file:
        json.dump(results, file, indent=1)


if __name__ == "__main__":
    main()
