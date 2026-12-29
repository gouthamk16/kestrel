"""Gymnasium API, the three action types, the kitchen's goals, and finding the robot's place with a door open.
Run: python check_env.py api | modes | kitchen | place"""

import sys

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium.utils.env_checker import check_env

import env
import scene
from body import Body
from control import BODY_JOINTS, MOTORS, TORQUE_LIMIT


def check_api():
    for control in ("joint", "hand", "torque"):
        world = gym.make("Kestrel/Tabletop-v0", control=control, looks=False)
        check_env(world.unwrapped, skip_render_check=True)
        print("gymnasium checker passed:", control)


# ---- action types ----
def check_modes():
    check_hand_actions()
    check_torque_actions()


def check_hand_actions():
    """Lift the left hand and hold the right one."""
    world = env.Tabletop(control="hand", looks=False)
    world.reset(seed=0)
    robot = world.robot
    left, right = world.observe()["hand_pose"].astype(float).reshape(2, 9)
    left[2] += 0.08
    left[0] += 0.05
    opening, stiffness, base = [0.09], [1, 1], [0, 0, 0]
    lift_waist_head = robot.goal[14:]
    for _ in range(50):
        action = np.concatenate([left, opening, right, opening, stiffness, base, lift_waist_head])
        *_, info = world.step(action)
    error = 1000 * np.linalg.norm(robot.hand_pose("left", "carriage")[0] - left[:3])
    print("hand actions: error %.2f mm, in reach %s" % (error, info["in_reach"]))


def check_torque_actions():
    world = env.Tabletop(control="torque", looks=False)
    world.reset(seed=0)
    robot = world.robot
    start = world.data.qpos[robot.body_qpos].copy()
    body_motors = [MOTORS.index(name) for name in BODY_JOINTS]

    def furthest_arm_joint():
        """How far any arm joint is from where it began, rad."""
        return np.abs(world.data.qpos[robot.body_qpos] - start)[:14].max()

    for _ in range(25):
        world.step(np.zeros(len(MOTORS)))
    print("zero torque for 1 s: arms sag %.2f rad (they should)" % furthest_arm_joint())

    world.reset(seed=0)
    for _ in range(25):
        torque = np.zeros(len(MOTORS))
        torque[body_motors] = robot.gravity_torque()
        world.step(torque / TORQUE_LIMIT)
    print(
        "gravity-only torque for 1 s: arms move %.3f rad (they should barely move)"
        % furthest_arm_joint()
    )


# ---- kitchen ----
def check_kitchen():
    """Put everything in its place by hand and see that the goals notice."""
    world = env.make("clean_up", looks=False)
    world.reset(seed=0)
    data = world.data
    assert not any(world.info()["done"].values()), "something was done before anyone moved"

    flat = (1, 0, 0, 0)
    on_edge = scene.quat(np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float))
    tidy_poses = {
        "mug": (-4.7, -1.86, 0.73, *flat),
        "tin_can": (-2.4, -1.05, 0.02, *flat),
        "paper": (-2.46, -1.05, 0.03, *flat),
        "milk_can": (-4.26, 1.95, 0.86, *flat),
        "salt_box": (-4.1, 1.95, 0.89, *flat),
        "fork": (-5.55, -1.8, 0.72, *flat),
        "spoon": (-5.3, -1.8, 0.72, *flat),
        "plate_1": (-3.725, -1.86, 1.02, *on_edge),
        "plate_2": (-3.875, -1.86, 1.02, *on_edge),
    }
    for name, pose in tidy_poses.items():
        data.joint(name).qpos = pose
    mujoco.mj_forward(world.model, data)
    done = world.info()["done"]
    plates_done = [done.pop("plate_1"), done.pop("plate_2")]
    only_plates_left = not any(plates_done) and all(done.values())
    assert only_plates_left, f"only the dirty plates should be left: {done}"

    for plate in world.plates:
        world.rubbed[plate][:] = 1
    assert world.info()["success"]
    data.joint("cupboard_left").qpos = 1
    assert not world.info()["done"]["milk_can"], "the cupboard is open"
    print("kitchen goals passed")


# ---- finding the robot's place ----
def check_place():
    """Give the robot a wrong idea of where it is, and see that looking around corrects it."""
    world = env.make("clean_up")
    world.reset(seed=0)
    body, robot, data = Body(world), world.robot, world.data
    slips = ((0.02, -0.02, 0.01), (0.03, 0.17, -0.01), (-0.15, -0.08, 0.03))
    for door, x, y, heading in ((0, -4.2, 1.05, 90), (1.6, -4.2, 1.05, 90), (1.6, -0.1, 0.27, 0)):
        for slip in slips:
            data.joint("cupboard_left").qpos = door
            data.qpos[:7] = x, y, 0, *scene.yaw(heading)
            data.qvel[:] = 0
            mujoco.mj_forward(world.model, data)
            robot.parked_at = None
            robot.reckoned_pose[:] = np.array([x, y, np.radians(heading)]) + slip

            body.start("locate", ("head",), body.locate())
            body.finish()
            slipped = 1000 * np.hypot(*slip[:2])
            error = 1000 * np.hypot(*(robot.reckoned_pose[:2] - data.xpos[robot.base][:2]))
            print(f"door {door}, slipped {slipped:.0f} mm: found to {error:.0f} mm")
            assert error < 25


CHECKS = {
    "api": check_api,
    "modes": check_modes,
    "kitchen": check_kitchen,
    "place": check_place,
}

if __name__ == "__main__":
    CHECKS[sys.argv[1]]()
