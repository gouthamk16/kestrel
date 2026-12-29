"""Kestrel's real-time controller: turns joint, hand, base or torque commands into motor torques inside the design limits."""

import json
import math
import os
import sys

import mujoco
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "source"))
import kinematics
import mobile_base
import performance
import robot
from cables import Cables
from guard import Guard

SIDES = ("left", "right")
WHEELS = range(4)

# Joints under position control, in the order used by every 18-long array below. SI units.
ARM_JOINTS = [f"{side}_j{i}" for side in SIDES for i in range(1, 8)]
BODY_JOINTS = ARM_JOINTS + ["lift", "waist", "head_pan", "head_tilt"]
LIFT = BODY_JOINTS.index("lift")
ARM_SLICE = {"left": slice(0, 7), "right": slice(7, 14)}

# Motors, in the order used by every 28-long array below.
MOTORS = (
    ARM_JOINTS
    + ["left_jaw", "right_jaw", "lift", "waist", "head_pan", "head_tilt"]
    + [f"drive_{i}" for i in WHEELS]
    + [f"steer_{i}" for i in WHEELS]
)

READY = np.radians([*robot.READY_POSE] * 2 + [0, 0, 0, 25])
READY[LIFT] = 0.26

# Motor type and transmission ratio of every motor that is not in an arm.
OTHER_MOTORS = (
    [("RS05", 100)] * 2  # jaws
    + [
        ("RS06", 1 / 0.0191),
        ("RS04", 1),
        ("RS05", 1),
        ("RS05", 1),
    ]  # lift, waist, head pan and tilt
    + [("RS06", 1)] * 4  # drive
    + [("RS02", 1)] * 4  # steer
)
PEAK_TORQUE = np.r_[
    performance.PEAK_TORQUE,
    performance.PEAK_TORQUE,
    [performance.MOTORS[name].peak * ratio for name, ratio in OTHER_MOTORS],
]
NO_LOAD_SPEED = np.r_[
    performance.NO_LOAD_SPEED,
    performance.NO_LOAD_SPEED,
    [
        performance.MOTORS[name].no_load_rpm * performance.RPM / ratio
        for name, ratio in OTHER_MOTORS
    ],
]
BODY_MOTORS = [MOTORS.index(name) for name in BODY_JOINTS]
# Belts stay inside their working tension, and motors at 80 % of peak.
TORQUE_LIMIT = np.r_[
    performance.torque_limit("work"),
    performance.torque_limit("work"),
    140,
    140,
    420,
    0.8 * PEAK_TORQUE[17:],
]


def _load_modes():
    """{mode: (hand, base, lift speed limit in m/s)} from the published control settings."""
    path = os.path.join(ROOT, "control", "kestrel_control.json")
    with open(path, encoding="utf-8") as file:
        modes = json.load(file)["modes"]
    return {
        name: (mode["tcp_mps"], mode["base_mps"], mode["lift_mps"])
        for name, mode in modes.items()
        if name in ("teach", "shared", "work", "fast")
    }


MODES = _load_modes()

# Reference rate limits at 1 m/s hand speed; the mode scales them.
JOINT_SPEED = np.array([3, 3, 4, 4, 6, 6, 6] * 2 + [0.6, 1.5, 4, 4.0])
# Tracking stiffness, as a natural frequency in rad/s.
STIFFNESS = np.array([22, 22, 26, 26, 34, 34, 34] * 2 + [14, 14, 24, 24.0])

WHEEL_TRAIL = mobile_base.TRAIL / 1e3  # m
WHEEL_RADIUS = mobile_base.WHEEL_R / 1e3  # m
MIRROR = performance.build.MIRROR
MAX_OPENING = 0.09  # widest jaw opening, m
MAX_GRIP = 140  # N
MAX_TURN_RATE = 2.5  # of the base, rad/s
# 240 rpm, inside the 250 to 300 rpm the casters' slip rings are rated for.
MAX_STEER_RATE = 25.0  # rad/s
CABLE_UPDATE_STEPS = 15  # about 30 times a second: this only moves pictures
LIMIT_MARGIN = 0.05  # arm targets stay this far inside the joint limits, rad
GUARD_STEPS = 5  # time steps between looks at what the robot is about to hit itself with
ACCELERATION = 8  # of the joints' reference, in top speeds per second
SURE_BRAKING = 0.7  # share of a joint's acceleration that it counts on to stop at its goal
STOPPING_POSES = 4  # that the guard checks between now and standstill
PACE_LOSS, PACE_GAIN = 20, 2  # per second, while a motor is at its limit and after
SLOWEST_PACE = 0.2
TORQUE_SHARE = 0.5  # of the spare motor torque that a joint's own motion may use; the other joints' motion takes some

# After a stop button the computer brakes, and a relay takes the power off once this has passed. It has to outlast
# braking from 3 m/s with the lift up.
POWER_OFF_DELAY = 2.0  # s
LIFT_BRAKE_FORCE = 8.0 / 0.0191  # N: the 8 N m brake on the lift's belt pulley

ELBOW_SWIVELS = np.linspace(-np.pi, np.pi, 73)


class Kestrel:
    """The robot in a MuJoCo model: takes commands, reads its sensors and sets the motor torques."""

    def __init__(self, model, data):
        self.model, self.data = model, data
        self._find_joints()
        self.actuators = np.array([model.actuator(name).id for name in MOTORS])
        self.base = model.body("base").id
        self.carriage = model.body("carriage").id
        self.fingertips = {side: model.site(f"tcp_{side[0].upper()}").id for side in SIDES}
        self.elbows = {side: model.body(f"arm4_{side[0].upper()}").id for side in SIDES}
        self.wheel_positions = model.body_pos[[model.body(f"steer{i}").id for i in WHEELS], :2]
        self.mass_matrix = np.eye(model.nv)
        self.lift_spring_force = model.actuator("lift_spring").biasprm[0]
        self.cables = Cables(model)
        self.guard = Guard(BODY_JOINTS)
        self.step_count = 0
        self.set_mode("shared")
        self.reset()

    def _find_joints(self):
        """Look up where each joint lives in MuJoCo's position (qpos) and velocity (dof) arrays."""
        model = self.model
        body = [model.joint(name).id for name in BODY_JOINTS]
        self.body_qpos = model.jnt_qposadr[body]
        self.body_dof = model.jnt_dofadr[body]
        self.lower, self.upper = model.jnt_range[body].T

        jaws = [model.joint(f"{side}_jaw_{finger}").id for side in SIDES for finger in "ab"]
        self.jaw_qpos = model.jnt_qposadr[jaws].reshape(2, 2)
        self.jaw_dof = model.jnt_dofadr[jaws].reshape(2, 2)

        steer = [model.joint(f"steer_{i}").id for i in WHEELS]
        drive = [model.joint(f"drive_{i}").id for i in WHEELS]
        self.steer_qpos = model.jnt_qposadr[steer]
        self.steer_dof = model.jnt_dofadr[steer]
        self.drive_dof = model.jnt_dofadr[drive]

        self.yaw_rate_dof = model.jnt_dofadr[model.joint("root").id] + 5

    def set_mode(self, mode):
        """Choose the speed limits: one of MODES."""
        self.mode = mode
        self.max_hand_speed, self.max_base_speed, self.max_lift_speed = MODES[mode]
        self.max_joint_speed = JOINT_SPEED * np.clip(self.max_hand_speed, 0.25, 4)
        self.max_joint_speed[LIFT] = self.max_lift_speed

    def reset(self, joint_positions=READY):
        """Put the joints at these positions with the hands open, and forget every command."""
        self.data.qpos[self.body_qpos] = joint_positions
        self.data.qpos[self.jaw_qpos] = MAX_OPENING / 2

        # Joints: where they should end up, and the smooth reference that leads there.
        self.goal = np.array(joint_positions, float)
        self.reference = self.goal.copy()
        self.reference_speed = np.zeros(18)
        self.max_acceleration = np.zeros(18)  # of the reference; worked out at the first look ahead
        self.pace = 1.0  # share of the top speeds that the motors can keep up with
        self.integral = np.zeros(18)
        self.arm_stiffness = np.ones(2)

        # Hands.
        self.jaw_opening = np.full(2, MAX_OPENING)
        self.grip_force = np.full(2, 40.0)

        # Base: forward, left and turning speed, as asked for and as ramped so far.
        self.base_command = np.zeros(3)
        self.base_speed = np.zeros(3)
        self.parked_at = None
        self.reckoned_pose = None

        self.torque_overrides = {}

        # What the guard found: joints that may not go on, and why, in words.
        self.held_joints = np.zeros(18, bool)
        self.held_back = ""
        self.stopped_for = None  # s since a stop button was pressed

    # ---- commands ----
    def set_joints(self, targets):
        """Set joint targets from {joint name: rad or m}."""
        self.goal = self.with_targets(targets)

    def with_targets(self, targets):
        """The present joint targets with some changed, kept inside the joint limits."""
        goal = self.goal.copy()
        for name, value in targets.items():
            i = BODY_JOINTS.index(name)
            margin = LIMIT_MARGIN if name in ARM_JOINTS else 0
            goal[i] = np.clip(value, self.lower[i] + margin, self.upper[i] - margin)
        return goal

    def solve_arm(self, side, position, rotation, near=None):
        """Arm joints for a hand pose in the carriage frame, or None if it is out of reach. Picks the solution closest to `near`."""
        if near is None:
            near = self.goal[ARM_SLICE[side]]
        if side == "right":  # the solver knows the left arm; the right one is its mirror image
            position = MIRROR @ position
            rotation = MIRROR @ rotation @ MIRROR
        solutions, valid = kinematics.ik(
            np.asarray(position, float),
            np.asarray(rotation, float),
            kinematics.SHOULDER_ROTATION,
            ELBOW_SWIVELS,
        )
        if len(solutions):
            above = solutions > kinematics.LIMITS[:, 0] + LIMIT_MARGIN
            below = solutions < kinematics.LIMITS[:, 1] - LIMIT_MARGIN
            valid &= np.all(above & below, 1)
        if not valid.any():
            return None
        solutions = solutions[valid]
        return solutions[np.abs(solutions - near).max(1).argmin()]

    def set_hand(self, side, position, rotation):
        """Set a hand pose target in the carriage frame. Returns False, and holds, when it is out of reach."""
        arm = self.solve_arm(side, position, rotation)
        if arm is None:
            return False
        self.goal[ARM_SLICE[side]] = arm
        return True

    def set_gripper(self, side, opening, force=40.0):
        """Set how wide a hand should open (m) and how hard it may squeeze (N)."""
        hand = SIDES.index(side)
        self.jaw_opening[hand] = np.clip(opening, 0, MAX_OPENING)
        self.grip_force[hand] = np.clip(force, 5, MAX_GRIP)

    def drive(self, twist):
        """Roll the base at a forward, left (m/s) and turning (rad/s) speed."""
        limit = [self.max_base_speed] * 2 + [MAX_TURN_RATE]
        self.base_command = np.clip(np.asarray(twist, float), np.negative(limit), limit)
        self.parked_at = None

    def set_torques(self, torques):
        """Drive motors directly from {motor name: N m or N}. They ignore position targets until release()."""
        for name, torque in torques.items():
            self.torque_overrides[MOTORS.index(name)] = float(torque)

    def release(self):
        """Return to position control, holding the joints where they are now."""
        self.torque_overrides = {}
        self.goal = self.data.qpos[self.body_qpos].copy()
        self.reference = self.goal.copy()
        self.reference_speed[:] = 0

    def emergency_stop(self):
        """What pressing a stop button does: brake the base, hold the joints, then lose power. Only reset() undoes it."""
        if self.stopped_for is None:
            self.stopped_for = 0.0
            self.torque_overrides = {}

    @property
    def has_power(self):
        return self.stopped_for is None or self.stopped_for < POWER_OFF_DELAY

    # ---- state ----
    def motor_speeds(self):
        """Speed at the output of every motor, in the order of MOTORS."""
        qvel = self.data.qvel
        return np.concatenate(
            [
                qvel[self.body_dof[:14]],
                qvel[self.jaw_dof].mean(1),
                qvel[self.body_dof[14:]],
                qvel[self.drive_dof],
                qvel[self.steer_dof],
            ]
        )

    def opening(self, side):
        """Gap between the finger pads, m."""
        return self.data.qpos[self.jaw_qpos[SIDES.index(side)]].sum()

    def body_pose(self, body):
        """World position and rotation of a robot body, going by where the base believes it is."""
        position = self.data.xpos[body].copy()
        rotation = self.data.xmat[body].reshape(3, 3).copy()
        if self.reckoned_pose is None:
            return position, rotation
        base_position = self.data.xpos[self.base]
        base_rotation = self.data.xmat[self.base].reshape(3, 3)
        believed = kinematics.rot("z", self.reckoned_pose[2])
        return (
            believed @ base_rotation.T @ (position - base_position) + (*self.reckoned_pose[:2], 0),
            believed @ base_rotation.T @ rotation,
        )

    def hand_pose(self, side, frame="world"):
        """Position and rotation of the point between the fingertips, in the "world" or "carriage" frame."""
        fingertips = self.data.site(f"tcp_{side[0].upper()}")
        carriage = self.data.xmat[self.carriage].reshape(3, 3)
        position = carriage.T @ (fingertips.xpos - self.data.xpos[self.carriage])
        rotation = carriage.T @ fingertips.xmat.reshape(3, 3)
        if frame == "carriage":
            return position, rotation
        origin, axes = self.body_pose(self.carriage)
        return origin + axes @ position, axes @ rotation

    def start_dead_reckoning(self, start, rng):
        """From now on know the base's place only from wheel and gyro readings, with the errors real ones have. The cameras correct the drift."""
        self.reckoned_pose = np.array(start, float)
        self.parked_at = None
        # ASSUMED sensor errors: wheel size 1 %, gyro scale 0.3 % and gyro bias 0.03 deg/s.
        self.wheel_scale = 1 + rng.normal(0, 0.01)
        self.gyro_scale = 1 + rng.normal(0, 0.003)
        self.gyro_bias = rng.normal(0, 5e-4)

    def _dead_reckon(self, dt):
        """Add one time step of wheel and gyro readings to the believed base pose."""
        rolling = self.data.qvel[self.drive_dof] * WHEEL_RADIUS
        steering = self.data.qvel[self.steer_dof]
        if max(np.abs(rolling).max(), np.abs(steering).max() * WHEEL_TRAIL) < 0.002:
            return  # standing still: do not integrate the gyro's bias

        yaw_rate = self.data.qvel[self.yaw_rate_dof] * self.gyro_scale + self.gyro_bias
        angle = self.data.qpos[self.steer_qpos]
        cos, sin = np.cos(angle), np.sin(angle)
        sideways = WHEEL_TRAIL * (steering + yaw_rate)
        forward_speed = self.wheel_scale * np.mean(rolling * cos - sideways * sin)
        left_speed = self.wheel_scale * np.mean(rolling * sin + sideways * cos)

        heading = self.reckoned_pose[2] + yaw_rate * dt / 2
        self.reckoned_pose += dt * np.array(
            [
                forward_speed * np.cos(heading) - left_speed * np.sin(heading),
                forward_speed * np.sin(heading) + left_speed * np.cos(heading),
                yaw_rate,
            ]
        )

    def base_pose(self):
        """Base x, y and heading: dead reckoning if that was switched on, else the simulator's own."""
        if self.reckoned_pose is not None:
            return self.reckoned_pose.copy()
        rotation = self.data.xmat[self.base].reshape(3, 3)
        heading = np.arctan2(rotation[1, 0], rotation[0, 0])
        return np.array([*self.data.xpos[self.base][:2], heading])

    def seen_from_base(self, floor_pose):
        """A floor pose (x, y, heading) as seen from the base."""
        base = self.base_pose()
        offset = np.asarray(floor_pose, float) - base
        cos, sin = np.cos(base[2]), np.sin(base[2])
        offset[:2] = cos * offset[0] + sin * offset[1], cos * offset[1] - sin * offset[0]
        offset[2] = math.remainder(offset[2], 2 * np.pi)
        return offset

    def gravity_torque(self):
        """Torque that holds the body joints against gravity and motion, less what the lift springs carry."""
        torque = self.data.qfrc_bias[self.body_dof] - self.data.qfrc_gravcomp[self.body_dof]
        torque[LIFT] -= self.lift_spring_force
        return torque

    def hand_load(self, side):
        """Force on a hand in world axes, N, felt as motor torque beyond what gravity and the arm's own motion explain."""
        arm = ARM_SLICE[side]
        jacobian = np.zeros((6, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacobian[:3], jacobian[3:], self.fingertips[side])
        own_motion = self.gravity_torque() + self.mass_matrix[self.body_dof] @ self.data.qacc
        unexplained = own_motion[arm] - self.motor_torque[arm]
        wrench = np.linalg.lstsq(jacobian[:, self.body_dof[arm]].T, unexplained, rcond=None)[0]
        return wrench[:3]

    # ---- 500 Hz loop ----
    def _body_torques(self, dt):
        """Torques that move the body joints smoothly towards their goal."""
        if self.step_count % GUARD_STEPS == 0:
            self.max_acceleration = np.minimum(
                self.max_joint_speed * ACCELERATION, self._spare_acceleration()
            )
        max_speed = self.max_joint_speed * self.pace
        distance = self.goal - self.reference
        can_still_stop = np.sqrt(2 * SURE_BRAKING * self.max_acceleration * np.abs(distance))
        max_speed = np.minimum(max_speed, can_still_stop)
        wanted_speed = self._within_hand_speed(np.clip(10 * distance, -max_speed, max_speed))
        if self.stopped_for is not None:
            wanted_speed = np.zeros(18)
        if self.step_count % GUARD_STEPS == 0:
            self._look_ahead(wanted_speed, GUARD_STEPS * dt)
        wanted_speed = np.where(self.held_joints, 0, wanted_speed)
        change = self._reachable_change(wanted_speed, dt)
        self.reference_speed += change
        self.reference += self.reference_speed * dt

        stiffness = STIFFNESS * np.concatenate(
            [np.repeat(0.4 + 0.6 * self.arm_stiffness, 7), np.ones(4)]
        )
        error = self.reference - self.data.qpos[self.body_qpos]
        speed_error = self.reference_speed - self.data.qvel[self.body_dof]

        # The integral term makes up for friction and payload, but only near rest.
        near_rest = np.abs(self.reference_speed) < 0.2 * self.max_joint_speed
        self.integral = (
            np.clip(
                self.integral + 0.2 * stiffness**3 * error * dt,
                -0.03 * stiffness**2,
                0.03 * stiffness**2,
            )
            * near_rest
        )

        acceleration = change / dt + stiffness**2 * error + self.integral
        acceleration += 2 * stiffness * speed_error
        mujoco.mj_fullM(self.model, self.data, self.mass_matrix)
        body_mass = self.mass_matrix[np.ix_(self.body_dof, self.body_dof)]
        torque = body_mass @ acceleration + self.gravity_torque()
        self._set_pace(torque, dt)
        return torque

    def _set_pace(self, torque, dt):
        """Slow every joint down while a motor is at its limit: fast arms throw each other off their path."""
        is_at_limit = (np.abs(torque) > TORQUE_LIMIT[BODY_MOTORS]).any()
        change = -PACE_LOSS if is_at_limit else PACE_GAIN
        self.pace = np.clip(self.pace + change * dt, SLOWEST_PACE, 1)

    def _within_hand_speed(self, joint_speed):
        """Slow an arm down where its hand or elbow would go faster than the mode allows."""
        slowed = joint_speed.copy()
        hand, elbow = np.zeros((2, 3, self.model.nv))
        for side, arm in ARM_SLICE.items():
            mujoco.mj_jacSite(self.model, self.data, hand, None, self.fingertips[side])
            mujoco.mj_jacBody(self.model, self.data, elbow, None, self.elbows[side])
            dofs = self.body_dof[arm]
            fastest = max(
                np.linalg.norm(jacobian[:, dofs] @ joint_speed[arm]) for jacobian in (hand, elbow)
            )
            if fastest > self.max_hand_speed:
                slowed[arm] *= self.max_hand_speed / fastest
        return slowed

    def _look_ahead(self, wanted_speed, interval):
        """Hold the joints that would bring two parts of the robot together before they could stop."""
        self.guard.set_fingers(self.data.qpos[self.jaw_qpos].ravel())
        self.held_joints[:] = False
        self.held_back = ""
        change = self._reachable_change(wanted_speed, interval)
        # An arm can be a little off its reference, so both have to stay clear.
        position, speed = self._joints_now()
        looks = [(self.reference, self.reference_speed, change), (position, speed, 0)]
        for start, start_speed, speed_change in looks:

            def stopping_path(held):
                next_speed = np.where(held, start_speed, start_speed + speed_change)
                delay = np.where(held, 0, interval)
                return self._stopping_path(start, next_speed, delay)

            held, why = self.guard.held_joints(start, stopping_path)
            self.held_joints |= held
            self.held_back = self.held_back or why

    def _joints_now(self):
        """Measured positions and speeds of the body joints."""
        return self.data.qpos[self.body_qpos].copy(), self.data.qvel[self.body_dof].copy()

    def _reachable_change(self, wanted_speed, interval):
        """How much of the way to the wanted speeds the reference gets within an interval."""
        most = self.max_acceleration * interval
        return np.clip(wanted_speed - self.reference_speed, -most, most)

    def _stopping_path(self, position, speed, delay):
        """Poses on the way to rest when each joint goes on for its delay and then brakes. The last one is at rest."""
        braking_time = np.abs(speed) / self.max_acceleration
        moments = np.linspace(0, (delay + braking_time).max(), STOPPING_POSES + 1)[1:]
        poses = []
        for moment in moments:
            coasting = np.minimum(moment, delay)
            braking = np.clip(moment - delay, 0, braking_time)
            travel = coasting + braking - braking * braking / (2 * np.maximum(braking_time, 1e-9))
            poses.append(position + speed * travel)
        return poses

    def _spare_acceleration(self):
        """How hard each joint can surely speed up and brake with the torque that gravity leaves over, rad/s2 or m/s2."""
        inertia = self.mass_matrix[self.body_dof, self.body_dof]
        limit = TORQUE_LIMIT[BODY_MOTORS]
        spare = np.maximum(limit - np.abs(self.gravity_torque()), 0.2 * limit)
        return TORQUE_SHARE * spare / inertia

    def _jaw_forces(self):
        """Forces that bring the fingers to their opening without squeezing harder than asked."""
        position = self.data.qpos[self.jaw_qpos].mean(1)
        speed = self.data.qvel[self.jaw_dof].mean(1)
        error = self.jaw_opening / 2 - position
        # Closing reaches full force from 1 mm away, or thin things are barely held.
        gain = np.where(error < 0, self.grip_force / 0.001, 5000)
        return np.clip(gain * error, -self.grip_force, self.grip_force) - 220 * speed

    def _wheel_torques(self, dt):
        """Powered casters: rolling moves the steer axis along the wheel, steering moves it sideways by the trail."""
        self._ramp_base_speed(dt)
        forward, left, turn = self.base_speed
        angle = self.data.qpos[self.steer_qpos]
        cos, sin = np.cos(angle), np.sin(angle)
        velocity = np.stack(
            [
                forward - turn * self.wheel_positions[:, 1],
                left + turn * self.wheel_positions[:, 0],
            ]
        )
        rolling = (velocity[0] * cos + velocity[1] * sin) / WHEEL_RADIUS
        steering = (velocity[1] * cos - velocity[0] * sin) / WHEEL_TRAIL - turn
        steering = np.clip(steering, -MAX_STEER_RATE, MAX_STEER_RATE)
        return np.concatenate(
            [
                4.0 * (rolling - self.data.qvel[self.drive_dof]),
                1.2 * (steering - self.data.qvel[self.steer_dof]),
            ]
        )

    def _ramp_base_speed(self, dt):
        """Bring the base speed towards the command, no faster than the lift height allows without tipping."""
        lift_height = self.data.qpos[self.body_qpos[LIFT]]
        max_step = np.interp(lift_height, [0, 0.26, 0.52], [2.2, 1.8, 1.6]) * dt

        wanted = self.base_command if self.stopped_for is None else np.zeros(3)
        standing = not np.any(wanted) and np.abs(self.base_speed).max() < 1e-3
        if self.parked_at is None and standing:
            self.parked_at = self.base_pose()
        if self.parked_at is not None:  # hold the spot against the arms' reactions
            wanted = np.clip(4 * self.seen_from_base(self.parked_at), -0.25, 0.25)

        step = wanted - self.base_speed
        step[:2] *= min(1, max_step / max(np.hypot(*step[:2]), 1e-9))
        step[2] = np.clip(step[2], -6 * dt, 6 * dt)
        self.base_speed = self.base_speed + step

    def update(self):
        """Set the motor torques for the next physics step."""
        dt = self.model.opt.timestep
        if self.step_count % CABLE_UPDATE_STEPS == 0:
            self.cables.update(self.data)
        self.step_count += 1
        if self.reckoned_pose is not None:
            self._dead_reckon(dt)

        body = self._body_torques(dt)
        torque = np.concatenate([body[:14], self._jaw_forces(), body[14:], self._wheel_torques(dt)])
        for motor, override in self.torque_overrides.items():
            torque[motor] = override

        # Motors lose drive torque with speed, not braking torque.
        speed = self.motor_speeds()
        available = 1.5 * PEAK_TORQUE * np.clip(1 - np.abs(speed) / NO_LOAD_SPEED, 0, None)
        driving = torque * speed > 0
        limit = np.where(driving, np.minimum(TORQUE_LIMIT, available), TORQUE_LIMIT)
        self.motor_torque = np.clip(torque, -limit, limit)
        if self.stopped_for is not None:
            self.stopped_for += dt
        if not self.has_power:
            self._cut_power()
        self.data.ctrl[self.actuators] = self.motor_torque

    def _cut_power(self):
        """Every motor goes limp. The brake holds the lift where it is."""
        self.motor_torque[:] = 0
        lift = self.body_dof[LIFT]
        slip = -1e5 * (self.data.qpos[self.body_qpos[LIFT]] - self.reference[LIFT])
        slip -= 1e3 * self.data.qvel[lift]
        lift_motor = MOTORS.index("lift")
        self.motor_torque[lift_motor] = np.clip(slip, -LIFT_BRAKE_FORCE, LIFT_BRAKE_FORCE)
