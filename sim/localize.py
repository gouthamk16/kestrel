"""Finds the base's place by matching depth images to the house map."""

from typing import NamedTuple

import mujoco
import numpy as np

from control import kinematics

# Geom groups a ray can hit: what a camera sees, and the same without doors and drawers.
VISIBLE = np.array([0, 1, 1, 0, 0, 0], np.uint8)
HOUSE = np.array([0, 0, 1, 0, 0, 0], np.uint8)
DOOR_GROUP = 1

PIXELS_PER_SHOT = 350
MAX_RANGE = 20.0  # m, of a ray
MISFIT_SCALES = (0.3, 0.15, 0.15, 0.08, 0.05, 0.03, 0.03)  # m, tightening with every pass
NUDGE = (0.004, 0.004, 0.002)  # m, m and rad, for numeric derivatives

# The wheels may have slipped further than one fit can pull back, so it also starts from beside the guess.
START_SHIFTS = ((0, 0, 0), (0, 0.15, 0), (0, -0.15, 0), (0.15, 0, 0), (-0.15, 0, 0))
GOOD_MISFIT = 0.03  # m
ACCEPTED_FIT = 0.7
CERTAIN_FIT = 0.98  # wrong places have scored up to .978, right ones .984 and more


class DepthShot(NamedTuple):
    """A depth image, and where the camera was, seen from the base."""

    depth: np.ndarray  # m, 0 where there is no reading
    position: np.ndarray
    rotation: np.ndarray


def base_frame(pose):
    """World origin and rotation of a base at a floor pose (x, y, heading)."""
    return np.array([*pose[:2], 0]), kinematics.rot("z", pose[2])


class MapMatcher:
    """Compares a random sample of depth pixels with rays cast into the mapped house.

    `sim` must already hold the robot where it believes it is, with nothing loose around it.
    """

    def __init__(self, model, sim, is_robot, cables, shots, pixel_rays, rng):
        self.model, self.sim = model, sim
        self.cables = cables
        self.is_robot = is_robot
        self.head_camera_body = model.camera("head").bodyid[0]
        # One extra False at the end, so that index -1, a ray that hit nothing, is no door.
        self.is_door = np.r_[model.geom_group == DOOR_GROUP, False]

        shot_of_pixel, directions, measured = [], [], []
        for number, shot in enumerate(shots):
            rows, columns = np.nonzero(shot.depth)
            sample = rng.choice(len(rows), min(PIXELS_PER_SHOT, len(rows)), False)
            rows, columns = rows[sample], columns[sample]
            shot_of_pixel.append(np.full(len(sample), number))
            directions.append(pixel_rays(rows, columns) @ shot.rotation.T)
            measured.append(shot.depth[rows, columns])
        self.camera_positions = np.stack([shot.position for shot in shots])
        self.shot_of_pixel = np.concatenate(shot_of_pixel)
        self.directions = np.concatenate(directions)  # seen from the base
        self.measured = np.concatenate(measured)

    def match(self, start):
        """The base pose near `start` from which the depth images fit the house map best, or None."""
        self._drop_own_arms(start)
        # Where the images leave a direction open, keep to what the wheels say.
        trust = len(self.measured) * np.diag((0.0002, 0.0002, 0.0004))
        best_fit, best_pose = 0, None
        for shift in START_SHIFTS:
            pose = self._refine(start + shift, trust)
            fit = self._fit(pose)
            move = pose - start
            if fit > best_fit and np.hypot(*move[:2]) < 0.3 and abs(move[2]) < 0.2:
                best_fit, best_pose = fit, pose
            if best_fit > CERTAIN_FIT:
                break
        return best_pose if best_fit >= ACCEPTED_FIT else None

    def _drop_own_arms(self, pose):
        """Drop the pixels that show the robot itself, then leave only the house to hit."""
        _, geoms, _ = self._misfits(pose)
        shows_robot = (geoms >= 0) & self.is_robot[self.model.geom_bodyid[geoms]]
        self.shot_of_pixel = self.shot_of_pixel[~shows_robot]
        self.directions = self.directions[~shows_robot]
        self.measured = self.measured[~shows_robot]
        self.sim.qpos[2] = -50
        mujoco.mj_kinematics(self.model, self.sim)
        self.cables.place(self.sim)

    def _cast(self, pose, pixels, groups):
        """Measured minus mapped distance along the rays of some pixels, and the geoms they hit (-1 for none)."""
        origin, rotation = base_frame(pose)
        distances = np.empty(len(pixels))
        geoms = np.empty(len(pixels), np.int32)
        directions = self.directions[pixels] @ rotation.T
        for number, camera in enumerate(self.camera_positions @ rotation.T + origin):
            from_here = np.flatnonzero(self.shot_of_pixel[pixels] == number)
            count = len(from_here)
            hit_distances, hit_geoms = np.empty(count), np.empty(count, np.int32)
            mujoco.mj_multiRay(
                self.model,
                self.sim,
                camera,
                directions[from_here].ravel(),
                groups,
                1,  # static geoms count too
                self.head_camera_body,
                hit_geoms,
                hit_distances,
                None,
                count,
                MAX_RANGE,
            )
            distances[from_here], geoms[from_here] = hit_distances, hit_geoms
        return self.measured[pixels] - distances, geoms

    def _misfits(self, pose):
        """Misfit and geom of every pixel, and whether it looks at a door. A door may be shut or open: take whichever fits."""
        misfits, geoms = self._cast(pose, np.arange(len(self.measured)), VISIBLE)
        at_door = self.is_door[geoms]
        pixels = np.flatnonzero(at_door)
        if len(pixels):
            behind_misfits, behind_geoms = self._cast(pose, pixels, HOUSE)
            better = np.abs(behind_misfits) < np.abs(misfits[pixels])
            misfits[pixels[better]] = behind_misfits[better]
            geoms[pixels[better]] = behind_geoms[better]
        return misfits, geoms, at_door

    def _refine(self, guess, trust):
        """Least squares from a guess at the base's pose. It tightens as it goes: loose objects are not on the map and drop out as misfits."""
        pose = guess
        for scale in MISFIT_SCALES:
            misfits, geoms, at_door = self._misfits(pose)
            usable = geoms >= 0
            jacobian = np.empty((len(misfits), 3))
            for axis, nudge in enumerate(NUDGE):
                nudged = pose.copy()
                nudged[axis] += nudge
                nudged_misfits, nudged_geoms, _ = self._misfits(nudged)
                jacobian[:, axis] = (nudged_misfits - misfits) / nudge
                usable &= nudged_geoms >= 0

            usable &= (np.abs(misfits) < scale) & (np.abs(jacobian).max(1) < 20)
            if (usable & ~at_door).sum() > 200:  # enough without the doors
                usable &= ~at_door
            if usable.sum() < 60:
                break

            weights = (1 - (misfits[usable] / scale) ** 2) / self.measured[usable]
            weighted_jacobian = jacobian[usable] * weights[:, None]
            pose = pose - np.linalg.solve(
                weighted_jacobian.T @ weighted_jacobian + trust,
                weighted_jacobian.T @ (misfits[usable] * weights) + trust @ (pose - guess),
            )
        return pose

    def _fit(self, pose):
        """Share of the pixels that agree with the map. A door that does not fit is not held against it."""
        misfits, geoms, at_door = self._misfits(pose)
        good = (geoms >= 0) & (np.abs(misfits) < GOOD_MISFIT)
        counted = (good | ~at_door).sum()
        return good.sum() / max(counted, 0.3 * len(self.measured))
