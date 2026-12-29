"""KESTREL arm kinematics: FK, Jacobian and closed-form SRS inverse kinematics (metres, radians).

Zero pose: arm hangs straight down, every link frame parallel to the torso frame
(x forward, y left, z up). The right arm is the left arm mirrored across y = 0, and
the same joint vector produces the mirrored pose.
"""

import numpy as np

import robot

UPPER_ARM = robot.UPPER_ARM / 1e3
FOREARM = robot.FOREARM / 1e3
HAND = robot.HAND / 1e3
SHOULDER = np.array(robot.SHOULDER) / 1e3
LIMITS = np.radians(  # lower and upper, J1 to J7
    [[-60, 180], [-20, 170], [-150, 150], [0, 120], [-160, 160], [-80, 80], [-40, 35]]
)


def rot(axis, angle):
    """Rotation matrices about x, y or z, for one angle or an array of them."""
    angle = np.asarray(angle, float)
    c, s, o, i = np.cos(angle), np.sin(angle), np.zeros_like(angle), np.ones_like(angle)
    rows = {
        "x": [i, o, o, o, c, -s, o, s, c],
        "y": [c, o, s, o, i, o, -s, o, c],
        "z": [c, -s, o, s, c, o, o, o, i],
    }[axis]
    return np.stack(rows, -1).reshape(angle.shape + (3, 3))


def shoulder_rotation(sweep, droop):
    """sweep: J1 axis yawed forward; droop: outer end of the J1 axis tipped down."""
    return rot("z", -sweep) @ rot("x", -droop)


SHOULDER_ROTATION = shoulder_rotation(np.radians(robot.SHOULDER_SWEEP), 0)


def fk(q, shoulder):
    """Returns TCP position, TCP rotation, elbow and wrist positions of the left arm in the carriage frame."""
    q = np.asarray(q, float)
    upper_arm = shoulder @ rot("y", -q[..., 0]) @ rot("x", q[..., 1]) @ rot("z", q[..., 2])
    forearm = upper_arm @ rot("y", -q[..., 3])
    hand = forearm @ rot("z", q[..., 4]) @ rot("y", -q[..., 5]) @ rot("x", q[..., 6])
    # Every bone hangs along -z of its own frame.
    elbow = SHOULDER - UPPER_ARM * upper_arm[..., :, 2]
    wrist = elbow - FOREARM * forearm[..., :, 2]
    tcp = wrist - HAND * hand[..., :, 2]
    return tcp, hand, elbow, wrist


def axes(q, shoulder):
    """Joint axes (7,3) and origins (7,3) of the left arm for one configuration, and the TCP position."""
    names, signs = "yxzyzyx", (-1, 1, 1, -1, 1, -1, 1)
    tcp, _, elbow, wrist = fk(q, shoulder)
    origins = [SHOULDER] * 3 + [elbow] * 2 + [wrist] * 2
    rotation, directions = shoulder, []
    for name, sign, angle in zip(names, signs, q):
        directions.append(sign * rotation[:, "xyz".index(name)])
        rotation = rotation @ rot(name, sign * angle)
    return np.array(directions), np.array(origins), tcp


def jacobian(q, shoulder):
    """How fast the TCP moves and turns (6 rows) for each joint's speed (7 columns)."""
    directions, origins, tcp = axes(q, shoulder)
    return np.vstack([np.cross(directions, tcp - origins).T, directions.T])


def _elbow_circle(wrist, swivel):
    """Elbow positions relative to the shoulder that reach a wrist position, for each swivel angle.

    Also returns the sideways direction the swivel is measured from."""
    distance = np.linalg.norm(wrist)
    direction = wrist / distance
    reference = np.array([-1.0, 0, 0]) if abs(direction[0]) < 0.95 else np.array([0, 0, 1.0])
    sideways = np.cross(direction, reference)
    sideways /= np.linalg.norm(sideways)
    across = np.cross(sideways, direction)

    cos_shoulder = (UPPER_ARM * UPPER_ARM + distance * distance - FOREARM * FOREARM) / (
        2 * UPPER_ARM * distance
    )
    radius = UPPER_ARM * np.sqrt(max(0, 1 - cos_shoulder * cos_shoulder))
    on_circle = np.cos(swivel)[:, None] * across + np.sin(swivel)[:, None] * sideways
    return UPPER_ARM * cos_shoulder * direction + radius * on_circle, sideways


def _upper_arm_frames(elbow, wrist, sideways):
    """Upper-arm rotation for each elbow position: -z along the bone, +x towards the side the elbow flexes to."""
    z = -elbow / UPPER_ARM
    forearm = (wrist - elbow) / FOREARM
    x = forearm - (forearm * z).sum(1, keepdims=True) * z
    length = np.linalg.norm(x, axis=1, keepdims=True)
    # With the arm straight the elbow has no side, so take any.
    x = np.where(length > 1e-9, x / np.maximum(length, 1e-9), np.cross(sideways, z))
    return np.stack([x, np.cross(z, x), z], -1)


def ik(position, rotation, shoulder, swivel):
    """Closed-form IK for the left arm. swivel (N,) sweeps the elbow circle.

    Returns q (N*4, 7) and a mask of rows inside LIMITS."""
    wrist = position + HAND * rotation[:, 2] - SHOULDER
    distance = np.linalg.norm(wrist)
    cos_elbow = (distance * distance - UPPER_ARM * UPPER_ARM - FOREARM * FOREARM) / (
        2 * UPPER_ARM * FOREARM
    )
    if abs(cos_elbow) > 1 or distance < 1e-6:
        return np.empty((0, 7)), np.empty(0, bool)
    q4 = np.arccos(cos_elbow)

    elbow, sideways = _elbow_circle(wrist, np.atleast_1d(swivel))
    upper_arm = _upper_arm_frames(elbow, wrist, sideways)
    A = shoulder.T @ upper_arm  # Ry(-q1) Rx(q2) Rz(q3)
    B = np.swapaxes(upper_arm @ rot("y", -q4), 1, 2) @ rotation  # Rz(q5) Ry(-q6) Rx(q7)

    # The shoulder and the wrist can each reach the same rotation in two ways.
    solutions = []
    for s in (1, -1):
        q2 = np.arctan2(-A[:, 1, 2], s * np.hypot(A[:, 0, 2], A[:, 2, 2]))
        q1 = -np.arctan2(s * A[:, 0, 2], s * A[:, 2, 2])
        q3 = np.arctan2(s * A[:, 1, 0], s * A[:, 1, 1])
        for t in (1, -1):
            q6 = np.arctan2(B[:, 2, 0], t * np.hypot(B[:, 0, 0], B[:, 1, 0]))
            q5 = np.arctan2(t * B[:, 1, 0], t * B[:, 0, 0])
            q7 = np.arctan2(t * B[:, 2, 1], t * B[:, 2, 2])
            solutions.append(np.stack([q1, q2, q3, np.full_like(q1, q4), q5, q6, q7], -1))
    q = np.concatenate(solutions)
    for joint in (0, 1):  # their ranges reach past half a turn
        below = q[:, joint] < LIMITS[joint, 0]
        q[:, joint] = np.where(below, q[:, joint] + 2 * np.pi, q[:, joint])
    return q, np.all((q >= LIMITS[:, 0]) & (q <= LIMITS[:, 1]), 1)
