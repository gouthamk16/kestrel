"""Checks that the controller keeps the robot off itself, and that a stop button brings it to rest before the power goes.

python check_guard.py            every check
python check_guard.py flail      only this one: flail, hang, clap, stop
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

import control
from check_robot import base_twist, make_world, run
from control import ARM_SLICE, LIFT, MODES, MOTORS, POWER_OFF_DELAY

FLAIL_RUNS = 8  # with different random commands, half of them in each mode
FLAIL_SECONDS = 20
NEW_TARGETS_EVERY = 0.8  # s
WORKERS = 4


def deepest_touch(robot):
    """How far two parts of the robot are inside each other in the simulated world, m, and which. (0, "") for none."""
    contact = robot.data.contact
    bodies = robot.model.geom_bodyid[contact.geom]
    # The world is only a floor here. A hand's own fingers may meet.
    names = [[robot.model.body(body).name for body in pair] for pair in bodies]
    worst, which = 0.0, ""
    for pair, distance in zip(names, contact.dist):
        if "world" in pair or all(name.startswith("jaw") for name in pair):
            continue
        if distance < worst:
            worst, which = float(distance), " and ".join(pair)
    return worst, which


def run_and_watch(robot, seconds):
    """Let the robot run. Returns the deepest touch between two of its own parts."""
    model, data = robot.model, robot.data
    worst = 0.0, ""
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step1(model, data)
        worst = min(worst, deepest_touch(robot)) if data.ncon else worst
        robot.update()
        mujoco.mj_step2(model, data)
    return worst


def flail(seed):
    """Send both arms, the lift, the waist and the head anywhere in their range, over and over."""
    rng = np.random.default_rng(seed)
    robot = make_world()
    mode = ("shared", "fast")[seed % 2]
    robot.set_mode(mode)
    worst, held = (0.0, ""), 0
    rounds = round(FLAIL_SECONDS / NEW_TARGETS_EVERY)
    for _ in range(rounds):
        robot.goal[:] = rng.uniform(robot.lower, robot.upper)
        worst = min(worst, run_and_watch(robot, NEW_TARGETS_EVERY))
        held += bool(robot.held_back)
    return mode, worst, held, rounds


def check_flail():
    with ProcessPoolExecutor(WORKERS) as pool:
        results = list(pool.map(flail, range(FLAIL_RUNS)))
    for mode, (depth, which), held, rounds in results:
        print(
            f"random targets, {mode}: held back in {held} of {rounds} rounds, "
            f"deepest touch {-1000 * depth:.1f} mm {which}"
        )
    return all(depth == 0 for _, (depth, _), _, _ in results)


def check_hang():
    """Straight arms cannot hang with the lift down: they are longer than the shoulder is high."""
    robot = make_world()
    robot.goal[:14] = 0
    robot.goal[LIFT] = robot.upper[LIFT]
    worst = run_and_watch(robot, 4)
    robot.goal[LIFT] = 0
    worst = min(worst, run_and_watch(robot, 5))
    height, why = robot.data.qpos[robot.body_qpos[LIFT]], robot.held_back
    print(
        f"straight arms, lift sent down: stopped at {height:.3f} m ({why}), "
        f"deepest touch {-1000 * worst[0]:.1f} mm"
    )
    robot.goal[:14] = control.READY[:14]
    worst = min(worst, run_and_watch(robot, 4))
    height = robot.data.qpos[robot.body_qpos[LIFT]]
    print(f"  arms then bent: lift went on to {height:.3f} m")
    return worst[0] == 0 and height < 0.01


def check_clap():
    """Send both hands to the point halfway between them."""
    robot = make_world()
    robot.set_mode("fast")
    run(robot, 0.1)
    poses = [robot.hand_pose(side, "carriage") for side in control.SIDES]
    halfway = (poses[0][0] + poses[1][0]) / 2
    can_reach = [
        robot.set_hand(side, halfway, rotation) for side, (_, rotation) in zip(control.SIDES, poses)
    ]
    worst = run_and_watch(robot, 3)
    left, _ = robot.hand_pose("left", "carriage")
    right, _ = robot.hand_pose("right", "carriage")
    print(
        f"both hands to one point: {1000 * np.linalg.norm(left - right):.0f} mm apart "
        f"({robot.held_back}), deepest touch {-1000 * worst[0]:.1f} mm"
    )
    return worst[0] == 0 and all(can_reach) and robot.held_back != ""


def check_stop():
    """Press the stop button at full speed with the lift up and an arm swinging."""
    robot = make_world()
    robot.set_mode("fast")
    robot.goal[LIFT] = robot.upper[LIFT]
    run(robot, 2)
    robot.drive((3, 0, 0))
    run(robot, 3)
    robot.goal[ARM_SLICE["left"]] = [1.2, 0.2, 0, 0.3, 0, 0, 0]
    run(robot, 0.2)
    start_speed, start = np.hypot(*base_twist(robot)[:2]), robot.base_pose()

    robot.emergency_stop()
    robot.drive((3, 0, 0))  # must be ignored
    log = run(robot, POWER_OFF_DELAY - 0.02)
    speed = np.hypot(*base_twist(robot)[:2])
    distance = np.hypot(*(robot.base_pose() - start)[:2])
    lift_before = robot.data.qpos[robot.body_qpos[LIFT]]
    log += run(robot, 2)
    motors = np.delete(robot.motor_torque, MOTORS.index("lift"))
    drop = lift_before - robot.data.qpos[robot.body_qpos[LIFT]]
    upright = min(moment.upright for moment in log)
    print(
        f"stop button at {start_speed:.2f} m/s: {speed:.3f} m/s when the power goes after "
        f"{POWER_OFF_DELAY:g} s, {distance:.2f} m further on, upright {upright:.4f}; "
        f"then the lift drops {1000 * drop:.1f} mm on its brake"
    )
    is_limp = not motors.any()
    return speed < 0.05 and abs(drop) < 0.005 and upright > 0.99 and is_limp


CHECKS = {"flail": check_flail, "hang": check_hang, "clap": check_clap, "stop": check_stop}


def main():
    assert set(MODES) >= {"shared", "fast"}
    names = sys.argv[1:] or list(CHECKS)
    failed = [name for name in names if not CHECKS[name]()]
    print("FAILED: " + ", ".join(failed) if failed else "all passed")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
