"""Moves the wiring with the robot: the loops round each joint and the cable chain on the lift.

The loops are drawn, not simulated: they have no weight or contact here. Each is a row of capsules on moving bodies,
placed on the circle the real loop follows, so what you see is where the cable has to be at that joint angle.
"""

import math
import os
import sys
from typing import NamedTuple

import mujoco
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source"))
import harness
from dsl import distances_along, resampled

CAPSULES_PER_LOOP = 12
CHAIN_CAPSULES = 18
CHAIN_RADIUS = 0.0125  # m
LIFT_TRAVEL = 0.52  # m
CHAIN_SHAPES_PER_METRE = 100  # the chain is worked out once for every centimetre of lift


# ---- what there is to draw ----
class JointLoop(NamedTuple):
    """One loop on the robot. The arms have two of each, the right one mirrored."""

    name: str
    joint: str  # in the simulator
    design_joint: str  # its key in harness.LOOPS
    parent: str  # link that carries it
    mirrored: bool

    @property
    def shape(self):
        return harness.LOOPS[self.design_joint]


def joint_loops():
    loops = []
    for joint, loop in harness.LOOPS.items():
        is_arm_joint = joint[0] == "j" and joint[1:].isdigit()
        if not is_arm_joint:
            loops.append(JointLoop(joint, joint, joint, loop.link, False))
            continue
        for suffix, side in (("L", "left"), ("R", "right")):
            name, parent = f"{joint}_{suffix}", f"{loop.link}_{suffix}"
            loops.append(JointLoop(name, f"{side}_{joint}", joint, parent, suffix == "R"))
    return loops


class Capsule(NamedTuple):
    """A moving body for make_robot.py to create. Sizes in m."""

    body: str
    radius: float
    half_length: float
    color: str


def capsules():
    from harness_check import (
        joint_range,
    )  # only here: it needs trimesh, which the simulator does without

    result = []
    for loop in joint_loops():
        wrap = harness.widest_wrap(loop.design_joint, *joint_range(loop.design_joint))
        half_length = loop.shape.radius * math.radians(wrap) / CAPSULES_PER_LOOP / 2000
        result += [
            Capsule(f"cable_{loop.name}_{i}", loop.shape.bundle / 1000, half_length, "loop")
            for i in range(CAPSULES_PER_LOOP)
        ]
    half_length = harness.CHAIN_LENGTH / CHAIN_CAPSULES / 2000
    result += [
        Capsule(f"cable_chain_{i}", CHAIN_RADIUS, half_length, "chain")
        for i in range(CHAIN_CAPSULES)
    ]
    return result


# ---- moving it ----
class Cables:
    """Places the capsules of every loop and of the chain where the joints put them."""

    def __init__(self, model):
        self.model = model
        self._read_loops(joint_loops())
        self._read_chain()
        capsule_ids = np.r_[self.loop_capsules, self.chain_capsules]
        self.bodies = np.flatnonzero(np.isin(model.body_mocapid, capsule_ids))

    def _mocap_ids(self, names):
        return np.array([self.model.body(name).mocapid[0] for name in names])

    def _read_loops(self, loops):
        """Collect the loops in arrays with one row for each."""
        model = self.model
        shapes = [loop.shape for loop in loops]
        self.parents = np.array([model.body(loop.parent).id for loop in loops])
        self.joint_qpos = np.array([model.joint(loop.joint).qposadr[0] for loop in loops])
        self.loop_capsules = self._mocap_ids(
            f"cable_{loop.name}_{i}" for loop in loops for i in range(CAPSULES_PER_LOOP)
        )

        # Each loop follows a circle: a centre, a radius, and the directions of 0 and 90 deg. In mm.
        axes = np.array([shape.axis for shape in shapes], float)
        offsets = np.array([[shape.offset] for shape in shapes])
        self.zero = np.array([shape.zero for shape in shapes], float)
        self.quarter = np.cross(axes, self.zero)
        self.centres = np.array([shape.centre for shape in shapes], float) + axes * offsets
        self.radii = np.array([shape.radius for shape in shapes], float)
        self.starts = np.radians([shape.parent_clamp for shape in shapes])
        self.ends = np.radians([shape.child_clamp for shape in shapes])
        self.mirror = np.array([[1, -1 if loop.mirrored else 1, 1] for loop in loops])

    def _read_chain(self):
        self.chain_capsules = self._mocap_ids(f"cable_chain_{i}" for i in range(CHAIN_CAPSULES))
        self.torso = self.model.body("torso").id
        self.lift_qpos = self.model.joint("lift").qposadr[0]
        lifts = np.linspace(0, 1000 * LIFT_TRAVEL, round(LIFT_TRAVEL * CHAIN_SHAPES_PER_METRE) + 1)
        paths = [_evenly_spaced(harness.chain_path(lift), CHAIN_CAPSULES + 1) for lift in lifts]
        self.chain_shapes = np.array(paths) / 1000  # m, in the torso frame

    def update(self, data):
        """Place every capsule for the present joint angles."""
        loop_points = self._loop_points(data)
        starts, ends = loop_points[:, :-1].reshape(-1, 3), loop_points[:, 1:].reshape(-1, 3)
        _place_capsules(data, self.loop_capsules, starts, ends)

        chain_points = self._chain_points(data)
        _place_capsules(data, self.chain_capsules, chain_points[:-1], chain_points[1:])

    def place(self, data):
        """Update, and make the capsules' poses current too."""
        self.update(data)
        mujoco.mj_kinematics(self.model, data)

    def _loop_points(self, data):
        """World positions of the capsule ends, loop by loop, in m."""
        along = np.linspace(0, 1, CAPSULES_PER_LOOP + 1)
        wrapped = self.ends + data.qpos[self.joint_qpos] - self.starts
        angles = (self.starts[:, None] + wrapped[:, None] * along)[..., None]
        around = np.cos(angles) * self.zero[:, None] + np.sin(angles) * self.quarter[:, None]
        points = self.centres[:, None] + self.radii[:, None, None] * around
        points = points * self.mirror[:, None] / 1000
        rotations = data.xmat[self.parents].reshape(-1, 3, 3)
        return data.xpos[self.parents][:, None] + np.einsum("lij,lnj->lni", rotations, points)

    def _chain_points(self, data):
        lift = np.clip(data.qpos[self.lift_qpos], 0, LIFT_TRAVEL)
        shape = self.chain_shapes[int(round(lift * CHAIN_SHAPES_PER_METRE))]
        return shape @ data.xmat[self.torso].reshape(3, 3).T + data.xpos[self.torso]


def _evenly_spaced(path, count):
    """This many points along a path, the same distance apart."""
    points = np.array(path, float)
    return resampled(points, np.linspace(0, distances_along(points)[-1], count))


def _place_capsules(data, mocap_ids, starts, ends):
    """Centre each capsule between its two points, with its long axis, z, along the line."""
    along = ends - starts
    along = along / np.maximum(np.linalg.norm(along, axis=1), 1e-9)[:, None]
    points_down = along[:, 2:] < -0.999999  # no single shortest turn: lean it a little
    along = np.where(points_down, [[1e-3, 0, -1]], along)

    # The shortest turn from z to that direction.
    x, y, z = along.T
    quaternions = np.column_stack([1 + z, -y, x, np.zeros(len(along))])
    data.mocap_pos[mocap_ids] = (starts + ends) / 2
    data.mocap_quat[mocap_ids] = quaternions / np.linalg.norm(quaternions, axis=1)[:, None]
