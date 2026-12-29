"""Keeps the robot from hitting itself: arm against arm, arms against the base, the column and the cables.

The guard holds a private copy of the robot without the world around it. For any joint positions it says which links are
closer than they may be. The controller asks it about the pose the robot could still stop in, and holds the joints that
would bring two links closer; joints that move them apart stay free, so the robot can always back out.
"""

import math
import os
import sys

import mujoco
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "source"))
import harness
from dsl import curve, distances_along, resampled

ROBOT_FILE = os.path.join(ROOT, "sim", "assets", "kestrel.xml")
CLEARANCE = 0.010  # m kept between two links; the arms track their reference to within this
CABLE_CLEARANCE = 0.0  # m; a cable may be touched but not pressed
CLOSER = 1e-5  # m; smaller changes of a gap do not count
ATTEMPTS = 3  # at finding a few joints to hold, before every joint of the two links is held

LOOP_CAPSULES = 10  # that stand in for a full turn of a joint loop
CABLE_STEP = 45.0  # mm, length of the capsules along a cable
GUARDED_LINKS = ("torso", "carriage", "shoulder", "arm1", "arm2", "arm3", "arm4", "arm5", "arm6")
ARM_LINKS = ("shoulder", "arm")  # how the names of links that each arm has begin
# The cable chain and its cables fill this box behind the column, whatever the lift height.
CHAIN_BOX = ((-0.140, -0.112), (-0.052, 0.052), (0.640, 1.250))  # m, in the torso frame


def _capsule_paths():
    """(link, points in mm, radius in mm) of every cable that something could press on."""
    paths = []
    for run in harness.RUNS.values():
        if run.link not in GUARDED_LINKS:
            continue
        points = curve(run.points)
        length = distances_along(points)[-1]
        count = max(2, math.ceil(length / CABLE_STEP) + 1)
        paths.append((run.link, resampled(points, np.linspace(0, length, count)), run.radius))
    for loop in harness.LOOPS.values():
        if loop.link not in GUARDED_LINKS:
            continue
        circle = [harness.point_on(loop, a) for a in np.linspace(0, 360, LOOP_CAPSULES + 1)]
        paths.append((loop.link, np.array(circle), loop.bundle))
    return paths


def _add_cables(spec):
    """Add the cables as shapes that touch the robot but not each other."""
    settings = dict(contype=2, conaffinity=1, margin=CABLE_CLEARANCE)
    for link, points, radius in _capsule_paths():
        sides = {"_L": 1, "_R": -1} if link.startswith(ARM_LINKS) else {"": 1}
        for suffix, sign in sides.items():
            placed = points * (1, sign, 1) / 1000
            for start, end in zip(placed, placed[1:]):
                spec.body(link + suffix).add_geom(
                    type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                    fromto=[*start, *end],
                    size=[radius / 1000, 0, 0],
                    **settings,
                )
    low, high = np.array(CHAIN_BOX).T
    spec.body("torso").add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX, pos=(low + high) / 2, size=(high - low) / 2, **settings
    )


def _robot_alone():
    """The robot's contact shapes and cables in an empty world."""
    spec = mujoco.MjSpec.from_file(ROBOT_FILE)
    for geom in list(spec.geoms):
        is_only_seen = geom.contype == 0 and geom.conaffinity == 0
        if is_only_seen:
            spec.delete(geom)
        else:
            geom.margin = CLEARANCE
    _add_cables(spec)
    return spec.compile()


def _deeper_than(here, found):
    """The intrusions that are deeper than they are here."""
    return {pair: gap for pair, gap in found.items() if gap < here.get(pair, 0) - CLOSER}


class Guard:
    """Tells which links of the robot are too close to each other. joints: the names of the joints it is asked about."""

    def __init__(self, joints):
        self.model = _robot_alone()
        self.data = mujoco.MjData(self.model)
        ids = [self.model.joint(name).id for name in joints]
        self.qpos = self.model.jnt_qposadr[ids]
        fingers = [f"{side}_jaw_{finger}" for side in ("left", "right") for finger in "ab"]
        self.finger_qpos = np.array([self.model.joint(name).qposadr[0] for name in fingers])
        self.is_cable = self.model.geom_contype == 2
        self.moved_by = self._joints_between(ids)

    def _joints_between(self, joint_ids):
        """For every pair of bodies, which of the joints change the distance between them."""
        model = self.model
        above = np.zeros((model.nbody, len(joint_ids)), bool)
        for body in range(1, model.nbody):
            above[body] = above[model.body_parentid[body]]
            above[body] |= model.jnt_bodyid[joint_ids] == body
        return above[:, None] ^ above[None, :]

    def set_fingers(self, positions):
        """Say how far open the fingers are: left a, left b, right a, right b, in m."""
        self.data.qpos[self.finger_qpos] = positions

    def intrusions(self, joint_positions):
        """{(body, body): how far, in m, they are inside each other's clearance} as negative numbers."""
        self.data.qpos[self.qpos] = joint_positions
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)
        contact = self.data.contact
        if not len(contact.dist):
            return {}
        with_cable = self.is_cable[contact.geom].any(1)
        gaps = contact.dist - np.where(with_cable, CABLE_CLEARANCE, CLEARANCE)
        bodies = np.sort(self.model.geom_bodyid[contact.geom], axis=1)
        found = {}
        for pair, gap in zip(map(tuple, bodies.tolist()), gaps.tolist()):
            if gap < found.get(pair, 0):
                found[pair] = gap
        return found

    def describe(self, pair):
        first, second = (self.model.body(body).name for body in reversed(pair))
        return f"{first} would touch {second}"

    def clash(self, joint_positions):
        """The two links that come closest to each other, in words, or an empty string when all keep their distance."""
        found = self.intrusions(joint_positions)
        return self.describe(min(found, key=found.get)) if found else ""

    def held_joints(self, now, stopping_path):
        """Which joints must brake at once for the robot to stay clear of itself, and why, in words.

        now: the joint positions. stopping_path(held): the poses on the way to rest if the held joints brake now and
        the others only after the next look. A robot that can always still stop never gets into trouble.
        """
        held = np.zeros(len(self.qpos), bool)
        why = ""
        here = None
        for _ in range(ATTEMPTS):
            path = stopping_path(held)
            ahead = [self.intrusions(pose) for pose in path]
            if not any(ahead):
                return held, why
            if here is None:
                here = self.intrusions(now)
            closing = [_deeper_than(here, found) for found in ahead]
            if not any(closing):
                return held, why
            worst = min(range(len(path)), key=lambda i: min(closing[i].values(), default=0))
            pair = min(closing[worst], key=closing[worst].get)
            why = why or self.describe(pair)
            held |= self._to_blame(closing[worst], now, path[worst], held)
        return held | self._involved(closing[worst]), why

    def _involved(self, pairs):
        """The joints that change the distance between any of these pairs of links."""
        return np.any([self.moved_by[pair] for pair in pairs], axis=0)

    def _to_blame(self, closing, now, pose, held):
        """The joints without whose move from `now` to `pose` the links would be further apart."""
        blamed = np.zeros(len(now), bool)
        for joint in np.flatnonzero(self._involved(closing) & ~held & (now != pose)):
            without = pose.copy()
            without[joint] = now[joint]
            gaps = self.intrusions(without)
            blamed[joint] = any(gaps.get(pair, 0) > gap + CLOSER for pair, gap in closing.items())
        return blamed
