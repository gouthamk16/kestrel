"""Performance calculations from the modelled geometry. Everything here is COMPUTED, nothing is measured.

Run: python performance.py JOB, with a job from JOBS at the end of this file. Each writes ../analysis/perf_JOB.json.
"""

import json
import re
import sys
from typing import NamedTuple

import numpy as np

import build
import kinematics
import mobile_base
import robot

GRAVITY = 9.81
RPM = np.pi / 30  # rad/s


BATTERY_ENERGY = 1386  # Wh, both packs together (13S 5P twice, 5.92 Ah at 3.6 V per cell)


# ---- motors ----
class Motor(NamedTuple):
    rated: float  # N m
    peak: float  # N m
    no_load_rpm: float


class Drive(NamedTuple):
    motor: str
    ratio: float  # motor turns per joint turn
    efficiency: float


MOTORS = {
    "RS04": Motor(35, 120, 200),
    "RS03": Motor(21, 60, 195),
    "RS06": Motor(11, 36, 480),
    "RS02": Motor(7, 17, 410),
    "RS05": Motor(1.8, 5.5, 480),
}
# ASSUMED reflected inertia at the output, kg m2
ROTOR_INERTIA = {"RS04": 0.040, "RS03": 0.020, "RS06": 0.012, "RS02": 0.0042, "RS05": 0.0010}

ARM_DRIVES = {
    "j1": Drive("RS04", 1, 1),
    "j2": Drive("RS04", 1, 1),
    "j3": Drive("RS03", 1, 1),
    "j4": Drive("RS06", 2, 0.97),
    "j5": Drive("RS02", 1, 1),
    "j6": Drive("RS02", 1, 0.97),
    "j7": Drive("RS02", 1, 1),
}
ARM_JOINTS = list(ARM_DRIVES)

# What each arm joint can do at its output, J1 to J7.
RATED_TORQUE = np.array(
    [MOTORS[d.motor].rated * d.ratio * d.efficiency for d in ARM_DRIVES.values()]
)
PEAK_TORQUE = np.array([MOTORS[d.motor].peak * d.ratio * d.efficiency for d in ARM_DRIVES.values()])
NO_LOAD_SPEED = np.array([MOTORS[d.motor].no_load_rpm * RPM / d.ratio for d in ARM_DRIVES.values()])
JOINT_ROTOR_INERTIA = np.array(
    [ROTOR_INERTIA[d.motor] * d.ratio * d.ratio for d in ARM_DRIVES.values()]
)

# Joint torque caps set by the belts. "work" = recommended working tension, 712 N per 25.4 mm for
# 5M GT2/GT3 (SDP belt data 17611-T); "burst" = 1.5 x that at the elbow, about 1/9 of belt ultimate
# strength, for short swings only and to be proven on a rig.
WORKING_TENSION = 712 / 25.4  # N per mm of belt width
BELT_TORQUE = {  # belt width x tension x pulley pitch diameter
    "work": {"j4": 25 * WORKING_TENSION * 0.0382, "j6": 15 * WORKING_TENSION * 0.02546},
    "burst": {"j4": 40.0},
}
NO_BELT = 1e9


def torque_limit(mode):
    """The most each arm joint may use: 80 % of motor peak or the belt cap. mode: "work" or "burst"."""
    return np.array(
        [
            min(0.8 * peak, BELT_TORQUE[mode].get(joint, NO_BELT))
            for joint, peak in zip(ARM_JOINTS, PEAK_TORQUE)
        ]
    )


# The jobs about everyday moves keep to the belts' working tension.
_JOB = "".join(sys.argv[1:2])
TORQUE_LIMIT = torque_limit("work" if re.search("work|moves", _JOB) else "burst")


def available_torque(speed):
    """Driving torque available at a joint speed: the torque limit, falling to zero at no-load speed."""
    fading = 1.5 * PEAK_TORQUE * (1 - np.abs(speed) / NO_LOAD_SPEED)
    return np.clip(np.minimum(TORQUE_LIMIT, fading), 0, None)


# ---- masses ----
class Link(NamedTuple):
    """What moves with one frame, in frame axes."""

    mass: float  # kg
    centre: np.ndarray  # m
    inertia: np.ndarray  # kg m2, about the centre


def _combine(bodies):
    """Several bodies as one."""
    mass = sum(body.mass for body in bodies)
    centre = sum(body.mass * body.centre for body in bodies) / mass
    inertia = 0
    for body in bodies:
        arm = body.centre - centre
        shift = body.mass * (arm @ arm * np.eye(3) - np.outer(arm, arm))
        inertia = inertia + (body.inertia + shift)
    return Link(mass, centre, inertia)


def links(solids):
    """The Link of every moving frame."""
    bodies = {}
    for part, frame, rotation, offset, mirrored in build.instances():
        solid = solids[part.id]
        centre = rotation @ solid.centre + offset
        inertia = rotation @ solid.inertia @ rotation.T
        if mirrored:
            centre = build.MIRROR @ centre
            inertia = build.MIRROR @ inertia @ build.MIRROR
        bodies.setdefault(frame, []).append(Link(solid.mass, centre / 1e3, inertia / 1e6))
    return {frame: _combine(items) for frame, items in bodies.items()}


LEFT_ARM = [f"arm{i}_L" for i in range(1, 8)]
LEFT_JAWS = ["jawL_L", "jawR_L"]
LEFT_SHOULDER = np.array([robot.SHOULDER[0], robot.SHOULDER[1], robot.LIFT_LOWEST]) / 1e3


def still_body(robot_links):
    """Mass and ground-frame centre of everything except the left arm, lift down, right arm in the ready pose."""
    world = build.pose({f"right_{j}": np.radians(v) for j, v in zip(ARM_JOINTS, robot.READY_POSE)})
    masses = []
    for frame, link in robot_links.items():
        if frame in LEFT_ARM or frame in LEFT_JAWS:
            continue
        rotation, position = world[frame]
        masses.append((link.mass, rotation @ link.centre + position / 1e3))
    total = sum(mass for mass, _ in masses)
    return total, sum(mass * centre for mass, centre in masses) / total


def whole_robot(robot_links, world):
    """Mass (kg) and centre (mm) of the whole robot."""
    total = sum(link.mass for link in robot_links.values())
    moment = 0
    for frame, link in robot_links.items():
        rotation, position = world[frame]
        moment = moment + link.mass * (rotation @ link.centre * 1e3 + position)
    return total, moment / total


# ---- arm dynamics ----
class ArmLoads(NamedTuple):
    torque: np.ndarray  # of each joint
    force: np.ndarray  # on the shoulder
    moment: np.ndarray  # about the shoulder


def inverse_dynamics(robot_links, q, qd, qdd, payload=0.0, gravity=GRAVITY):
    """What it takes to move the left arm like this with the carriage still, by recursive Newton-Euler. payload: kg in the hand."""
    rotation = build.euler(build.FRAMES["shoulder_L"].euler)
    origin = np.zeros(3)
    omega, alpha = np.zeros(3), np.zeros(3)
    # Accelerating the shoulder upwards stands in for gravity.
    acceleration = np.array([0, 0, gravity])

    # Outward: the motion of each link, and the force and moment about its joint that this takes.
    joints = []
    for i, name in enumerate(LEFT_ARM):
        frame = build.FRAMES[name]
        axis = np.array(frame.axis, float)
        step = rotation @ (np.array(frame.origin) / 1e3)
        acceleration = acceleration + np.cross(alpha, step) + np.cross(omega, np.cross(omega, step))
        origin = origin + step
        world_axis = rotation @ axis
        rotation = rotation @ build.axis_rotation(axis, q[i])
        alpha = alpha + world_axis * qdd[i] + np.cross(omega, world_axis * qd[i])
        omega = omega + world_axis * qd[i]

        bodies = [robot_links[name]]
        if name == LEFT_ARM[-1]:
            fingertips = np.array([0, 0, -kinematics.HAND])
            bodies += [robot_links[jaw] for jaw in LEFT_JAWS]
            bodies.append(Link(payload, fingertips, np.zeros((3, 3))))
        force, moment = np.zeros(3), np.zeros(3)
        for body in bodies:
            centre = rotation @ body.centre
            inertia = rotation @ body.inertia @ rotation.T
            body_force = body.mass * (
                acceleration + np.cross(alpha, centre) + np.cross(omega, np.cross(omega, centre))
            )
            force += body_force
            moment += (
                np.cross(centre, body_force) + inertia @ alpha + np.cross(omega, inertia @ omega)
            )
        joints.append((world_axis, origin.copy(), force, moment))

    # Inward: every joint carries all the links beyond it.
    torque = np.zeros(7)
    for i, (axis, here, _, _) in enumerate(joints):
        carried = sum(
            moment + np.cross(there - here, force) for _, there, force, moment in joints[i:]
        )
        torque[i] = axis @ carried + JOINT_ROTOR_INERTIA[i] * qdd[i]
    return ArmLoads(torque, sum(j[2] for j in joints), sum(j[3] for j in joints))


def joint_torques(robot_links, q, qd, qdd, payload=0.0, gravity=GRAVITY):
    return inverse_dynamics(robot_links, q, qd, qdd, payload, gravity).torque


def gravity_torques(robot_links, poses):
    """Joint torques that hold each pose with an empty hand, and what every kg in the hand adds: gravity torque is linear in payload."""
    still = np.zeros(7)
    empty = np.array([joint_torques(robot_links, q, still, still) for q in poses])
    with_one_kg = np.array([joint_torques(robot_links, q, still, still, 1.0) for q in poses])
    return empty, with_one_kg - empty


def worst_gravity_torque(robot_links, rng, samples=2000):
    """Worst gravity torque of each joint over random poses and some known hard ones, per payload."""
    lower, upper = kinematics.LIMITS.T
    poses = rng.uniform(lower, upper, (samples, 7))
    for a in (90, 45):  # arm forward, sideways
        hard_poses = [
            [a, 0, 0, 0, 0, 0, 0],
            [0, a, 0, 0, 0, 0, 0],
            [a, 0, 0, 90, 0, 0, 0],
            [0, 0, 0, 90, 0, 0, 0],
            [90, 0, 90, 90, 0, 0, 0],
            [0, 0, 0, 90, 90, 80, 0],
            [0, 0, 0, 90, 90, 0, 35],
        ]
        poses = np.vstack([poses, np.radians(hard_poses)])
    empty, per_kg = gravity_torques(robot_links, poses)
    return {
        str(payload): np.abs(empty + payload * per_kg).max(0).tolist()
        for payload in (0.0, 3.0, 5.0)
    }


# ---- tipping ----
SUPPORT = 0.165  # m, half-side of the worst-case wheel contact square, less 10 mm


def pressure_point(body, loads):
    """Ground pressure point (x, y) from the still body and what the arm asks of its shoulder."""
    mass, centre = body
    moment = (
        mass * np.cross(centre, [0, 0, GRAVITY])
        + loads.moment
        + np.cross(LEFT_SHOULDER, loads.force)
    )
    upward = mass * GRAVITY + loads.force[2]
    return np.array([-moment[1], moment[0]]) / upward


# ---- fastest swing ----
SWING_JOINTS = [0, 3, 5]  # J1, J4 and J6 all turn in the sagittal plane
# absolute link angles = ABSOLUTE @ joint angles
ABSOLUTE = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1.0]])


def planar_arm(robot_links):
    """Three-link sagittal model (J1, J4, J6) reduced from the link data. Inertias are about the y axis."""

    def merge(names):
        parts = [robot_links[name] for name in names]
        mass = sum(part.mass for part in parts)
        centre = sum(part.mass * part.centre for part in parts) / mass
        inertia = sum(
            part.inertia[1, 1]
            + part.mass * ((part.centre - centre)[0] ** 2 + (part.centre - centre)[2] ** 2)
            for part in parts
        )
        return Link(mass, centre, inertia)

    return (
        merge(["arm1_L", "arm2_L", "arm3_L"]),
        merge(["arm4_L", "arm5_L"]),
        merge(["arm6_L", "arm7_L", *LEFT_JAWS]),
    )


# In the plane, points are (x forward, z up) and a positive angle swings a hanging link forward.
def _hanging(angle, length):
    """The far end of a link that hangs straight down at angle 0."""
    return np.stack([length * np.sin(angle), -length * np.cos(angle)], -1)


def _swung(angle, point):
    """A point (x, _, z) fixed to a link at this angle."""
    x, _, z = point
    return np.stack(
        [x * np.cos(angle) - z * np.sin(angle), x * np.sin(angle) + z * np.cos(angle)], -1
    )


def _quarter_turn(r):
    """How a point at r moves per radian of turn."""
    return np.stack([-r[:, 1], r[:, 0]], -1)


class SwingResult(NamedTuple):
    """One value for each simulated swing."""

    peak_speed: np.ndarray  # of the TCP, m/s
    peak_acceleration: np.ndarray
    violation: np.ndarray  # how far and long joint limits or the support were left
    end_speed: np.ndarray  # rad/s, all joints together
    history: list  # of the first swing: t, angles, speeds, torques, TCP speed


class SwingSimulator:
    """Many swings of the planar arm at once: each joint drives as hard as it can, then brakes.

    A swing is described by 9 genes: 3 start angles, then per joint a start time and a switch-to-brake time.
    """

    def __init__(self, arm, strength=1.0, rotor=1.0, body=None, duration=0.55, dt=1e-3):
        """strength, rotor: factors on motor torque and rotor inertia. body: still_body(), to check for tipping."""
        self.arm = arm
        self.body = body
        self.steps, self.dt = int(duration / dt), dt
        self.no_load_speed = NO_LOAD_SPEED[SWING_JOINTS]
        self.rotor_inertia = JOINT_ROTOR_INERTIA[SWING_JOINTS] * rotor
        self.torque_limit = TORQUE_LIMIT[SWING_JOINTS] * strength
        self.peak_torque = PEAK_TORQUE[SWING_JOINTS] * strength
        self.lower, self.upper = kinematics.LIMITS[SWING_JOINTS].T

    def run(self, genes, record=False):
        count, dt = len(genes), self.dt
        start_times, brake_times = genes[:, 3:6], genes[:, 6:9]
        q, w = genes[:, :3].copy(), np.zeros((count, 3))
        braking = np.zeros((count, 3), bool)
        peak_speed, peak_acceleration = np.zeros(count), np.zeros(count)
        out_of_range, tipping = np.zeros(count), np.zeros(count)
        last_velocity = np.zeros((count, 2))
        history = []

        for step in range(self.steps):
            t = step * dt
            upper_arm, forearm = q[:, 0], q[:, 0] + q[:, 1]
            turn_rates = w[:, 0], w[:, 0] + w[:, 1], w.sum(1)
            elbow = _hanging(upper_arm, kinematics.UPPER_ARM)
            wrist = _hanging(forearm, kinematics.FOREARM)  # from the elbow

            bodies = self._moving_bodies(q, elbow, wrist, turn_rates)
            mass_matrix, bias = self._dynamics(bodies, count)
            braking |= t > brake_times
            torque = self._motor_torque(w, bias, driving=t > start_times, braking=braking)
            acceleration = np.linalg.solve(mass_matrix, (torque - bias)[..., None])[..., 0]
            if self.body:
                tipping += self._tipping(bodies, acceleration) * dt * 100

            w = w + dt * acceleration
            q = q + dt * w
            hand = _hanging(q.sum(1), kinematics.HAND)  # from the wrist
            velocity = sum(
                _quarter_turn(bone) * rate[:, None]
                for bone, rate in zip((elbow, wrist, hand), turn_rates)
            )
            speed = np.hypot(*velocity.T)
            peak_speed = np.maximum(peak_speed, speed)
            if step:
                change = (velocity - last_velocity) / dt
                peak_acceleration = np.maximum(peak_acceleration, np.hypot(*change.T))
            last_velocity = velocity
            beyond = np.clip(self.lower - q, 0, None) + np.clip(q - self.upper, 0, None)
            out_of_range += beyond.sum(1) * dt * 100
            if record:
                history.append((t, *q[0], *w[0], *torque[0], speed[0]))

        end_speed = np.abs(w).sum(1)
        return SwingResult(
            peak_speed, peak_acceleration, out_of_range + tipping, end_speed, history
        )

    def _moving_bodies(self, q, elbow, wrist, turn_rates):
        """For each link: (link, its centre's motion per radian of each absolute angle, the centre, its centripetal acceleration)."""
        first, second, third = self.arm
        a1, a2, a3 = q[:, 0], q[:, 0] + q[:, 1], q[:, 0] + q[:, 1] + q[:, 2]
        r1, r2, r3 = _swung(a1, first.centre), _swung(a2, second.centre), _swung(a3, third.centre)
        s1, s2, s3 = (rate[:, None] ** 2 for rate in turn_rates)
        none = np.zeros((len(q), 2))
        by_elbow, by_wrist = _quarter_turn(elbow), _quarter_turn(wrist)
        return (
            (first, [_quarter_turn(r1), none, none], r1, -r1 * s1),
            (second, [by_elbow, _quarter_turn(r2), none], elbow + r2, -elbow * s1 - r2 * s2),
            (
                third,
                [by_elbow, by_wrist, _quarter_turn(r3)],
                elbow + wrist + r3,
                -elbow * s1 - wrist * s2 - r3 * s3,
            ),
        )

    def _dynamics(self, bodies, count):
        """Mass matrix, and the torque that gravity and the present motion ask for, in joint angles."""
        mass_matrix = np.zeros((count, 3, 3))
        motion, gravity = np.zeros((count, 3)), np.zeros((count, 3))
        for link, moves, _, centripetal in bodies:
            for i in range(3):
                motion[:, i] += link.mass * (moves[i] * centripetal).sum(1)
                gravity[:, i] += link.mass * GRAVITY * moves[i][:, 1]
                for j in range(3):
                    mass_matrix[:, i, j] += link.mass * (moves[i] * moves[j]).sum(1)
        for i, link in enumerate(self.arm):
            mass_matrix[:, i, i] += link.inertia
        return (
            ABSOLUTE.T @ mass_matrix @ ABSOLUTE + np.diag(self.rotor_inertia),
            (motion + gravity) @ ABSOLUTE,
        )

    def _motor_torque(self, w, bias, driving, braking):
        """Hold still, then drive at full torque, then brake."""
        limit = self.torque_limit
        fading = 1.5 * self.peak_torque * (1 - np.abs(w) / self.no_load_speed)
        drive = np.clip(np.minimum(limit, fading), 0, None)
        # Full braking above 0.8 rad/s, tapering to a hold.
        brake = -np.sign(w) * limit * np.minimum(1, np.abs(w) / 0.8)
        hold = np.clip(bias, -limit, limit)
        return np.where(
            braking, np.clip(brake + bias, -limit, limit), np.where(driving, drive, hold)
        )

    def _tipping(self, bodies, joint_acceleration):
        """How far outside the support the zero-moment point of the whole robot is, m."""
        mass, centre = self.body
        angular = joint_acceleration @ ABSOLUTE.T
        force, moment = mass * GRAVITY, mass * GRAVITY * centre[0]
        for i, (link, moves, position, centripetal) in enumerate(bodies):
            acceleration = centripetal + sum(moves[j] * angular[:, j : j + 1] for j in range(3))
            upward = link.mass * (acceleration[:, 1] + GRAVITY)
            force = force + upward
            moment = (
                moment
                + (position[:, 0] + LEFT_SHOULDER[0]) * upward
                - (position[:, 1] + LEFT_SHOULDER[2]) * link.mass * acceleration[:, 0]
                + link.inertia * angular[:, i]
            )
        return np.clip(np.abs(moment / np.maximum(force, 50)) - SUPPORT, 0, None)


def fastest_swing(simulator, record=False, seed=0, population=360, generations=26):
    """Cross-entropy search for the fastest swing that also brakes to rest inside the joint limits."""
    rng = np.random.default_rng(seed)
    mean = np.array([-0.6, 1.7, -1.0, 0, 0.06, 0.12, 0.22, 0.24, 0.26])
    spread = np.array([0.5, 0.4, 0.4, 0.05, 0.06, 0.06, 0.08, 0.08, 0.08])
    lowest = np.r_[simulator.lower + 0.05, np.zeros(6)]
    highest = np.r_[simulator.upper - 0.05, np.full(6, 0.45)]

    best_score, best = -1, None
    for _ in range(generations):
        genes = np.clip(rng.normal(mean, spread, (population, 9)), lowest, highest)
        swings = simulator.run(genes)
        too_fast_at_the_end = np.clip(swings.end_speed - 0.4, 0, None)
        score = swings.peak_speed - 30 * swings.violation - 1.5 * too_fast_at_the_end
        elite = np.argsort(-score)[: population // 10]
        top = elite[0]
        if score[top] > best_score:
            best_score = score[top]
            best = dict(
                v_peak=float(swings.peak_speed[top]),
                a_peak=float(swings.peak_acceleration[top]),
                limit_violation=float(swings.violation[top]),
                residual_speed=float(swings.end_speed[top]),
                genes=genes[top].tolist(),
            )
        mean = 0.3 * mean + 0.7 * genes[elite].mean(0)
        spread = 0.3 * spread + 0.7 * genes[elite].std(0) + 1e-3
    if record:
        best["history"] = simulator.run(np.array([best["genes"]]), True).history
    return best


# ---- everyday moves ----
def quickest_move(robot_links, start, end, payload, body=None):
    """Shortest quintic joint move that respects speed and torque limits at every sample. body: still_body(), to check for tipping."""
    s = np.linspace(0, 1, 41)
    share = 10 * s**3 - 15 * s**4 + 6 * s**5
    share_speed = 30 * s**2 - 60 * s**3 + 30 * s**4
    share_acceleration = 60 * s - 180 * s**2 + 120 * s**3

    def loads(i, duration):
        q = start + (end - start) * share[i]
        qd = (end - start) * share_speed[i] / duration
        qdd = (end - start) * share_acceleration[i] / duration**2
        return inverse_dynamics(robot_links, q, qd, qdd, payload), qd

    def is_possible(duration):
        for i in range(len(s)):
            needed, qd = loads(i, duration)
            if np.any(np.abs(needed.torque) > available_torque(qd)):
                return False
            if body and np.abs(pressure_point(body, needed)).max() > SUPPORT:
                return False
        return True

    too_short, duration = 0.03, 2.0
    for _ in range(18):
        middle = (too_short + duration) / 2
        if is_possible(middle):
            duration = middle
        else:
            too_short = middle

    hand = np.array(
        [kinematics.fk(start + (end - start) * x, kinematics.SHOULDER_ROTATION)[0] for x in share]
    )
    path = np.linalg.norm(np.diff(hand, axis=0), axis=1)
    speed = path / (duration / 40)
    torques = [loads(i, duration)[0].torque ** 2 for i in range(len(s))]
    rms_torque = np.sqrt(np.mean(torques, 0))
    return dict(
        duty=round(float(min(1, ((RATED_TORQUE / rms_torque) ** 2).min())), 2),
        time_s=round(duration, 3),
        path_m=round(float(path.sum()), 3),
        peak_mps=round(float(speed.max()), 2),
    )


# ---- jobs ----
def static(robot_links, job):
    """Link masses, motor limits and the worst gravity torques."""
    result = dict(
        links={
            frame: [link.mass, link.centre.tolist(), link.inertia.tolist()]
            for frame, link in robot_links.items()
        },
        rated=RATED_TORQUE.tolist(),
        peak=PEAK_TORQUE.tolist(),
        limit=TORQUE_LIMIT.tolist(),
        noload=NO_LOAD_SPEED.tolist(),
        statics=worst_gravity_torque(robot_links, np.random.default_rng(1)),
    )
    still, first_joint = np.zeros(7), np.eye(7)[0]
    torque = joint_torques(robot_links, still, still, first_joint, gravity=0)
    result["inertia_j1_extended"] = float(torque[0] - JOINT_ROTOR_INERTIA[0])
    result["moving_mass_after_shoulder"] = float(
        sum(robot_links[frame].mass for frame in LEFT_ARM[2:] + LEFT_JAWS)
    )

    print("static torque 0/3/5 kg")
    for payload, torque in result["statics"].items():
        print(payload, np.round(torque, 1))
    print("rated", RATED_TORQUE, "peak", PEAK_TORQUE, "noload rad/s", np.round(NO_LOAD_SPEED, 1))
    print("Ij1", result["inertia_j1_extended"], "moving", result["moving_mass_after_shoulder"])
    bent = np.array([0.3, 0, 0, 0.8, 0, 0.4, 0])
    print("gravity check", np.round(joint_torques(robot_links, bent, still, still), 3))
    return result


# case: factors on motor torque and rotor inertia
SWING_CASES = {
    "nominal": (1, 1),
    "torque_-20%": (0.8, 1),
    "torque_-40%": (0.6, 1),
    "rotor_x1.5": (1, 1.5),
    "work": (1, 1),
    "work_-20%": (0.8, 1),
    "both_bad": (0.8, 1.5),
}


def swing(robot_links, job):
    """The fastest swing, in the case that the job names. "ground" in the name: without tipping the robot."""
    case = job.replace("ground_", "").removeprefix("swing_")
    body = still_body(robot_links) if "ground" in job else None
    simulator = SwingSimulator(planar_arm(robot_links), *SWING_CASES[case], body=body)
    result = fastest_swing(simulator, record=case == "nominal")
    print(case, {name: np.round(v, 3) for name, v in result.items() if name != "history"})
    return {case: result}


def moves(robot_links, job):
    """How quickly everyday moves can be made. "ground" in the name: without tipping the robot."""
    named_moves = {  # J1 to J7 at the start and at the end, deg
        "reach forward": (robot.READY_POSE, (62, 10, 0, 40, 0, -12, 0)),
        "table to shelf": ((5, 10, 0, 90, 0, 0, 0), (95, 10, 0, 70, 0, -40, 0)),
        "side to side": ((35, 0, -35, 90, 0, -25, 0), (35, 15, 45, 90, 0, -25, 0)),
    }
    body = still_body(robot_links) if "ground" in job else None
    result = {}
    for name, (start, end) in named_moves.items():
        start, end = np.radians(np.array(start, float)), np.radians(np.array(end, float))
        for payload in (0, 1, 3):
            result[f"{name} | {payload} kg"] = quickest_move(robot_links, start, end, payload, body)
    for name, move in result.items():
        print(name, move)
    return result


def load(robot_links, job):
    """Largest horizontal reach at which each payload can be held with every joint inside its continuous rating."""
    poses = [
        [shoulder, 5, 0, elbow, 0, wrist, 0]
        for shoulder in range(-40, 125, 5)
        for elbow in range(0, 121, 5)
        for wrist in (-60, -30, 0, 30, 60)
    ]
    poses = np.array(poses) * np.pi / 180
    hand = kinematics.fk(poses, kinematics.SHOULDER_ROTATION)[0] - kinematics.SHOULDER
    reach = np.hypot(hand[:, 0], hand[:, 1])
    empty, per_kg = gravity_torques(robot_links, poses)

    result = {}
    distances = np.arange(0.2, 0.761, 0.02)
    for payload in (0, 0.5, 1, 1.5, 2, 3, 4, 5):
        use = (np.abs(empty + payload * per_kg) / RATED_TORQUE).max(1)
        best_use = [
            min([u for u, r in zip(use, reach) if abs(r - distance) < 0.012], default=9)
            for distance in distances
        ]
        possible = [distance for distance, u in zip(distances, best_use) if u <= 1]
        result[payload] = dict(
            reach=float(max(possible, default=0)),
            use=list(zip(distances.tolist(), map(float, best_use))),
        )
        print(payload, "kg to", round(result[payload]["reach"], 2), "m")
    return result


def _load_swing(name):
    with open(f"../analysis/perf_swing_{name}.json") as file:
        return np.array(json.load(file)["nominal"]["history"])


def check(robot_links, job):
    """Independent check: feed the fastest swing back through the full 3-D dynamics and compare torques."""
    history = _load_swing("nominal")
    angles, speeds, torques = history[:, 1:4], history[:, 4:7], history[:, 7:10]
    to_arm = np.eye(7)[SWING_JOINTS]
    errors = []
    for i in range(2, len(history) - 2, 6):
        acceleration = (speeds[i] - speeds[i - 1]) / 1e-3
        torque = joint_torques(
            robot_links, angles[i - 1] @ to_arm, speeds[i - 1] @ to_arm, acceleration @ to_arm
        )
        errors.append(np.abs(torque[SWING_JOINTS] - torques[i]).max())
    result = dict(max_torque_error=float(max(errors)), median=float(np.median(errors)))
    print(result)
    return result


def base(robot_links, job):
    """Mass, centre and tipping limit at three lift heights, arms in the ready pose."""
    ready = {
        f"{side}_{joint}": np.radians(angle)
        for side in ("left", "right")
        for joint, angle in zip(ARM_JOINTS, robot.READY_POSE)
    }
    result = {}
    for height in (0, 260, 520):
        mass, centre = whole_robot(robot_links, build.pose({**ready, "lift": height}))
        margin = mobile_base.CASTER - mobile_base.TRAIL - np.abs(centre[:2]).max()
        tip_acceleration = float(GRAVITY * margin / centre[2])
        result[height] = dict(mass=mass, com=centre.tolist(), tip_accel=tip_acceleration)
        print(
            height,
            round(mass, 2),
            np.round(centre, 1),
            "tip limit m/s2",
            round(tip_acceleration, 2),
        )
    return result


def _lift_figures(robot_links):
    """The belt lift: a 24-tooth pulley, helped by 200 N of springs."""
    carried = sum(
        link.mass
        for frame, link in robot_links.items()
        if frame in ("carriage", "pan", "tilt")
        or frame[:-2] in ("shoulder", "jawL", "jawR")
        or frame.startswith("arm")
    )
    pulley_radius = 24 * 0.005 / (2 * np.pi)
    springs, belt_limit = 200, 420  # N
    no_load_speed = MOTORS["RS06"].no_load_rpm * RPM

    def belt_force(payload):
        return (carried + payload) * GRAVITY - springs

    return dict(
        carried_kg=carried,
        hold_Nm=belt_force(0) * pulley_radius,
        hold_6kg_Nm=belt_force(6) * pulley_radius,
        noload_mps=no_load_speed * pulley_radius,
        accel_at_belt_420N_6kg=(belt_limit + springs) / (carried + 6) - GRAVITY,
    )


def _jaw_figures(robot_links):
    """The gripper: a pinion of 10 mm radius drives both racks. It closes 45 mm bang-bang under a 2.8 N m cap and a 0.4 m/s ceiling."""
    motor = MOTORS["RS05"]
    pinion_radius, travel, force_cap, speed_cap = 0.01, 0.045, 140, 0.4
    jaw_mass = robot_links["jawL_L"].mass
    moving_mass = jaw_mass + ROTOR_INERTIA["RS05"] / pinion_radius**2 / 2
    acceleration = force_cap / moving_mass
    speed = min(speed_cap, np.sqrt(acceleration * travel))
    return dict(
        cont_N=motor.rated / 0.02,
        peak_N=motor.peak / 0.02,
        cap_N=force_cap,
        cap_Nm=2.8,
        noload_mps=motor.no_load_rpm * RPM * pinion_radius,
        jaw_kg=jaw_mass,
        close_s=travel / speed + speed / acceleration,
    )


def _peak_caster_rate(acceleration, angle, speed):
    """Fastest a free caster turns, from this angle to the velocity, while the base reverses or turns."""
    trail, peak, dt = 0.030, 0, 1e-4
    for _ in range(int(3 / dt)):
        speed += acceleration * dt
        rate = -speed * np.sin(angle) / trail
        angle += rate * dt
        peak = max(peak, abs(rate))
    return peak


def _base_figures(total_mass):
    """The four powered casters, driving at 3 m/s and steering."""
    drive, steer = MOTORS["RS06"], MOTORS["RS02"]
    wheel_radius, trail, speed = 0.075, 0.030, 3.0
    no_load_speed = drive.no_load_rpm * RPM
    wheel_speed = speed / wheel_radius
    torque = min(0.8 * drive.peak, 1.5 * drive.peak * (1 - wheel_speed / no_load_speed))
    return dict(
        noload_mps=no_load_speed * wheel_radius,
        force_N_at_3mps=4 * torque / wheel_radius,
        accel_at_3mps=4 * torque / wheel_radius / total_mass,
        steer_noload=steer.no_load_rpm * RPM,
        steer_peak_start_sideways=_peak_caster_rate(2.1, np.pi / 2, 0),
        steer_peak_reverse=_peak_caster_rate(2.1, np.pi - 0.02, 0),
        perp_step_mps=0.8 * steer.no_load_rpm * RPM * trail,
    )


def system(robot_links, job):
    """Lift, gripper, base, CAN bus and battery."""
    total_mass = sum(link.mass for link in robot_links.values())
    history = _load_swing("ground_nominal")
    swing_power = (history[:, 4:7] * history[:, 7:10]).sum(1)
    usable_energy = BATTERY_ENERGY * 0.85  # Wh
    # The fullest bus: four arm motors at 500 Hz and the two of the head at 100 Hz, or five motors at 500 Hz. Each
    # motor takes one frame out and one back.
    frames_per_second = max(2 * (4 * 500 + 2 * 100), 2 * 5 * 500)
    result = dict(
        mass=total_mass,
        lift=_lift_figures(robot_links),
        jaw=_jaw_figures(robot_links),
        base=_base_figures(total_mass),
        swing_peak_mech_W=float(swing_power.max()),
        can_load=frames_per_second * 150e-6,  # x seconds per frame
        usable_Wh=usable_energy,
        runtime_h={f"{power} W": round(usable_energy / power, 1) for power in (200, 350, 600)},
    )
    print(json.dumps(result, indent=0, default=float))
    return result


# Jobs go by the start of their name: swing_nominal, moves_ground and so on.
JOBS = {
    "static": static,
    "swing": swing,
    "moves": moves,
    "load": load,
    "check": check,
    "base": base,
    "system": system,
}


def main():
    job = sys.argv[1]
    robot_links = links(build.build())
    run_job = next(function for name, function in JOBS.items() if job.startswith(name))
    result = run_job(robot_links, job)
    with open(f"../analysis/perf_{job.replace('%', '')}.json", "w") as file:
        json.dump(result, file, indent=1, default=float)


if __name__ == "__main__":
    main()
