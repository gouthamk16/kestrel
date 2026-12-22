"""KESTREL arm kinematics: FK, Jacobian and closed-form SRS inverse kinematics (metres, radians).

Zero pose: arm hangs straight down, every link frame parallel to the torso frame
(x forward, y left, z up). The right arm is the left arm mirrored across y = 0, and
the same joint vector produces the mirrored pose.
"""
import numpy as np
import robot as rb

L1, L2, LT = rb.L1/1e3, rb.L2/1e3, rb.LT/1e3
SHOULDER = np.array(rb.S)/1e3
LIMITS = np.radians([[-60, 180], [-20, 170], [-150, 150], [0, 120],
                     [-160, 160], [-80, 80], [-40, 35]])


def rot(axis, a):
    a = np.asarray(a, float)
    c, s, o, i = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    rows = {"x": [i, o, o, o, c, -s, o, s, c],
            "y": [c, o, s, o, i, o, -s, o, c],
            "z": [c, -s, o, s, c, o, o, o, i]}[axis]
    return np.stack(rows, -1).reshape(a.shape + (3, 3))


def shoulder_rot(sweep, droop):
    """sweep: J1 axis yawed forward; droop: outer end of the J1 axis tipped down."""
    return rot("z", -sweep) @ rot("x", -droop)


RS = shoulder_rot(np.radians(rb.SWEEP), 0)


def fk(q, Rs):
    """Returns TCP position, TCP rotation, elbow and wrist positions of the left arm in the carriage frame."""
    q = np.asarray(q, float)
    R4 = Rs @ rot("y", -q[..., 0]) @ rot("x", q[..., 1]) @ rot("z", q[..., 2])
    R5 = R4 @ rot("y", -q[..., 3])
    R7 = R5 @ rot("z", q[..., 4]) @ rot("y", -q[..., 5]) @ rot("x", q[..., 6])
    e = SHOULDER - L1 * R4[..., :, 2]
    w = e - L2 * R5[..., :, 2]
    p = w - LT * R7[..., :, 2]
    return p, R7, e, w


def axes(q, Rs):
    """Joint axes (7,3) and origins (7,3) of the left arm for one configuration."""
    seq, sign = "yxzyzyx", (-1, 1, 1, -1, 1, -1, 1)
    p, _, e, w = fk(q, Rs)
    org = [SHOULDER] * 3 + [e] * 2 + [w] * 2
    R, ax = Rs, []
    for a, s, qi in zip(seq, sign, q):
        ax.append(s * R[:, "xyz".index(a)])
        R = R @ rot(a, s * qi)
    return np.array(ax), np.array(org), p


def jacobian(q, Rs):
    ax, org, p = axes(q, Rs)
    return np.vstack([np.cross(ax, p - org).T, ax.T])


def ik(p, R, Rs, swivel):
    """Closed-form IK for the left arm. swivel (N,) sweeps the elbow circle.

    Returns q (N*4, 7) and a mask of rows inside LIMITS."""
    w = p + LT * R[:, 2]
    d = w - SHOULDER
    r = np.linalg.norm(d)
    c4 = (r * r - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    swivel = np.atleast_1d(swivel)
    if abs(c4) > 1 or r < 1e-6:
        return np.empty((0, 7)), np.empty(0, bool)
    q4 = np.arccos(c4)
    u = d / r
    ref = np.array([-1.0, 0, 0]) if abs(u[0]) < 0.95 else np.array([0, 0, 1.0])
    a = np.cross(u, ref); a /= np.linalg.norm(a)
    b = np.cross(a, u)
    ca = (L1 * L1 + r * r - L2 * L2) / (2 * L1 * r)
    h = L1 * np.sqrt(max(0, 1 - ca * ca))
    e = L1 * ca * u + h * (np.cos(swivel)[:, None] * b + np.sin(swivel)[:, None] * a)
    # Upper-arm frame: -z along the bone, +x towards the side the elbow flexes to.
    z = -e / L1
    f = (d - e) / L2
    x = f - (f * z).sum(1, keepdims=True) * z
    n = np.linalg.norm(x, axis=1, keepdims=True)
    x = np.where(n > 1e-9, x / np.maximum(n, 1e-9), np.cross(a, z))
    R4 = np.stack([x, np.cross(z, x), z], -1)
    A = Rs.T @ R4                                         # Ry(-q1) Rx(q2) Rz(q3)
    B = np.swapaxes(R4 @ rot("y", -q4), 1, 2) @ R         # Rz(q5) Ry(-q6) Rx(q7)
    out = []
    for s in (1, -1):
        q2 = np.arctan2(-A[:, 1, 2], s * np.hypot(A[:, 0, 2], A[:, 2, 2]))
        q1 = -np.arctan2(s * A[:, 0, 2], s * A[:, 2, 2])
        q3 = np.arctan2(s * A[:, 1, 0], s * A[:, 1, 1])
        for t in (1, -1):
            q6 = np.arctan2(B[:, 2, 0], t * np.hypot(B[:, 0, 0], B[:, 1, 0]))
            q5 = np.arctan2(t * B[:, 1, 0], t * B[:, 0, 0])
            q7 = np.arctan2(t * B[:, 2, 1], t * B[:, 2, 2])
            out.append(np.stack([q1, q2, q3, np.full_like(q1, q4), q5, q6, q7], -1))
    q = np.concatenate(out)
    q[:, 0] = np.where(q[:, 0] < LIMITS[0, 0], q[:, 0] + 2 * np.pi, q[:, 0])
    q[:, 1] = np.where(q[:, 1] < LIMITS[1, 0], q[:, 1] + 2 * np.pi, q[:, 1])
    return q, np.all((q >= LIMITS[:, 0]) & (q <= LIMITS[:, 1]), 1)
