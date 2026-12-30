"""Physics checks of the bare robot on a flat floor."""

from typing import NamedTuple

import mujoco
import numpy as np

from control import BODY_JOINTS, MIRROR, MOTORS, READY, SIDES, Kestrel, kinematics, performance
from control import robot as design

build = performance.build
LIFT_MOTOR = MOTORS.index("lift")


def make_world():
    """A robot in its ready pose on an empty floor."""
    spec = mujoco.MjSpec.from_file("assets/kestrel.xml")
    plane = mujoco.mjtGeom.mjGEOM_PLANE
    spec.worldbody.add_geom(type=plane, size=[10, 10, 0.1], friction=[0.8, 0.005, 0.0001])
    model = spec.compile()
    return Kestrel(model, mujoco.MjData(model))


class Moment(NamedTuple):
    """What run() notes at every time step."""

    joints: np.ndarray
    base: np.ndarray  # x, y, heading
    upright: float  # 1 when the base is level
    torque: np.ndarray


def run(robot, seconds):
    """Let the controller and the physics run. Returns a Moment for every time step."""
    model, data = robot.model, robot.data
    log = []
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step1(model, data)
        robot.update()
        mujoco.mj_step2(model, data)
        log.append(
            Moment(
                data.qpos[robot.body_qpos].copy(),
                robot.base_pose(),
                data.xmat[robot.base][8],
                robot.motor_torque.copy(),
            )
        )
    return log


def check_hand_positions(rng):
    """The simulated hands must be where the design says, in random poses."""
    robot = make_world()
    worst = 0
    for _ in range(50):
        joints = rng.uniform(robot.lower, robot.upper)
        robot.data.qpos[robot.body_qpos] = joints
        mujoco.mj_kinematics(robot.model, robot.data)
        in_design_units = dict(zip(BODY_JOINTS, joints))
        in_design_units["lift"] = in_design_units["lift"] * 1000  # mm
        frames = build.pose(in_design_units)
        for side in "LR":
            rotation, position = frames[f"arm7_{side}"]
            designed = (rotation @ (0, 0, -design.HAND) + position) / 1000
            simulated = robot.data.site(f"tcp_{side}").xpos
            worst = max(worst, np.abs(designed - simulated).max())
    print("hand position vs design, worst of 100: %.2e m" % worst)


def check_standing():
    log = run(make_world(), 3)
    last = log[-1]
    joint_error = np.abs(last.joints - READY).max()
    drift = np.hypot(*(last.base - log[0].base)[:2])
    upright = min(moment.upright for moment in log)
    print(
        "stand 3 s: joint error max %.4f rad, base drift %.4f m, upright %.6f"
        % (joint_error, drift, upright)
    )
    print(
        "  hold torques L arm", last.torque[:7].round(1), "lift", last.torque[LIFT_MOTOR].round(0)
    )


def check_driving():
    twists = {
        "forward": (1, 0, 0),
        "sideways": (0, 1, 0),
        "diagonal_turn": (0.5, 0.5, 1),
        "fast": (3, 0, 0),
    }
    for name, twist in twists.items():
        robot = make_world()
        robot.set_mode("fast")
        run(robot, 0.5)
        robot.drive(twist)
        log = run(robot, 3)
        reached = base_twist(robot)
        robot.drive((0, 0, 0))
        log += run(robot, 3)
        upright = min(moment.upright for moment in log)
        print(
            f"drive {name}: reached",
            reached.round(3),
            "min upright %.5f" % upright,
            "stopped at",
            robot.data.qvel[:2].round(4),
        )


def base_twist(robot):
    """Forward, left and turning speed of the base, in its own axes."""
    velocity = np.zeros(6)  # turning, then moving
    body = mujoco.mjtObj.mjOBJ_XBODY
    mujoco.mj_objectVelocity(robot.model, robot.data, body, robot.base, velocity, 1)
    return velocity[[3, 4, 2]]


def check_hand_targets(rng):
    """Send each hand to random poses in front of the robot."""
    robot = make_world()
    run(robot, 0.5)
    worst, reached = 0, 0
    lower, upper = kinematics.LIMITS.T
    for i in range(24):
        joints = rng.uniform(lower + 0.1, upper - 0.1)
        position, rotation, *_ = kinematics.fk(joints, kinematics.SHOULDER_ROTATION)
        if position[0] < 0.25 or position[1] < 0.1 or position[2] < -0.3:
            continue
        side = SIDES[i % 2]
        if side == "right":
            position, rotation = MIRROR @ position, MIRROR @ rotation @ MIRROR
        if robot.set_hand(side, position, rotation):
            run(robot, 2.5)
            actual, _ = robot.hand_pose(side, "carriage")
            worst = max(worst, np.linalg.norm(actual - position))
            reached += 1
            robot.goal[:] = READY
            run(robot, 2)
    print(f"hand targets: {reached} reached, worst error {worst * 1000:.2f} mm")


def check_fast_swing():
    robot = make_world()
    run(robot, 0.5)
    robot.set_mode("fast")
    fastest = 0
    for goal in ([1.8, 0.2, 0, 0.3, 0, 0, 0], list(READY[:7])):
        robot.goal[:7] = goal
        last = robot.hand_pose("left")[0]
        for _ in range(60):
            run(robot, 0.02)
            now = robot.hand_pose("left")[0]
            fastest = max(fastest, np.linalg.norm(now - last) / 0.02)
            last = now
    upright = robot.data.xmat[robot.base][8]
    print("swing in fast mode: peak hand speed %.2f m/s, base upright %.4f" % (fastest, upright))


def main():
    rng = np.random.default_rng(0)
    check_hand_positions(rng)
    check_standing()
    check_driving()
    check_hand_targets(rng)
    check_fast_swing()


if __name__ == "__main__":
    main()
