"""Gymnasium API, the three action types, the kitchen's goals, and finding the robot's place with a door open."""
import sys
import gymnasium as gym, numpy as np
from gymnasium.utils.env_checker import check_env
import mujoco, env, scene
from body import Body
from control import *
def api():
    for c in ("joint", "hand", "torque"): check_env(gym.make("Kestrel/Tabletop-v0", control=c, looks=False).unwrapped, skip_render_check=True); print("gymnasium checker passed:", c)
def modes():
    e = env.Tabletop(control="hand", looks=False); e.reset(seed=0); k = e.robot; L, R = e.observe()["hand_pose"].astype(float).reshape(2, 9); L[2] += .08; L[0] += .05
    for _ in range(50): *_, i = e.step(np.concatenate([L, [.09], R, [.09], [1, 1], [0, 0, 0], k.goal[14:]]))
    print("hand actions: error %.2f mm, in reach %s" % (1000*np.linalg.norm(k.tcp("left", "carriage")[0] - L[:3]), i["in_reach"]))
    e = env.Tabletop(control="torque", looks=False); e.reset(seed=0); k = e.robot; q0 = e.d.qpos[k.q].copy(); idx = [MOTORS.index(n) for n in BODY]
    def gravity(): tau = np.zeros(28); tau[idx] = k.gravity(); return tau
    for _ in range(25): e.step(np.zeros(28))
    print("zero torque for 1 s: arms sag %.2f rad (they should)" % np.abs(e.d.qpos[k.q] - q0)[:14].max()); e.reset(seed=0)
    for _ in range(25): e.step(gravity()/CAP)
    print("gravity-only torque for 1 s: arms move %.3f rad (they should barely move)" % np.abs(e.d.qpos[k.q] - q0)[:14].max())
def kitchen():
    e = env.make("clean_up", looks=False); e.reset(seed=0); d = e.d; assert not any(e.info()["done"].values()), "something was done before anyone moved"
    upright = scene.quat(np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float))
    for n, p, q in (("mug", (-4.7, -1.86, .73), (1, 0, 0, 0)), ("tin_can", (-2.4, -1.05, .02), (1, 0, 0, 0)), ("paper", (-2.46, -1.05, .03), (1, 0, 0, 0)), ("milk_can", (-4.26, 1.95, .86), (1, 0, 0, 0)), ("salt_box", (-4.1, 1.95, .89), (1, 0, 0, 0)), ("fork", (-5.55, -1.8, .72), (1, 0, 0, 0)), ("spoon", (-5.3, -1.8, .72), (1, 0, 0, 0)), ("plate_1", (-3.725, -1.86, 1.02), upright), ("plate_2", (-3.875, -1.86, 1.02), upright)): d.joint(n).qpos = [*p, *q]
    mujoco.mj_forward(e.m, d); done = e.info()["done"]; assert not done.pop("plate_1") and not done.pop("plate_2") and all(done.values()), f"only the dirty plates should be left: {done}"
    for p in e.plates: e.rub[p][:] = 1
    assert e.info()["success"]; d.joint("cupboard_left").qpos = 1; assert not e.info()["done"]["milk_can"], "the cupboard is open"; print("kitchen goals passed")
def place():
    e = env.make("clean_up"); e.reset(seed=0); b, k, d = Body(e), e.robot, e.d
    for door, x, y, h in ((0, -4.2, 1.05, 90), (1.6, -4.2, 1.05, 90), (1.6, -.1, .27, 0)):
        for slip in ((.02, -.02, .01), (.03, .17, -.01), (-.15, -.08, .03)):
            d.joint("cupboard_left").qpos = door; d.qpos[:7] = x, y, 0, *scene.yaw(h); d.qvel[:] = 0; mujoco.mj_forward(e.m, d); k.hold = None; k.track[:] = np.array([x, y, np.radians(h)]) + slip
            b.start("locate", ("head",), b.locate()); b.finish(); off = 1000*np.hypot(*(k.track[:2] - d.xpos[k.base][:2])); print(f"door {door}, slipped {1000*np.hypot(*slip[:2]):.0f} mm: found to {off:.0f} mm"); assert off < 25
{"api": api, "modes": modes, "kitchen": kitchen, "place": place}[sys.argv[1]]()
