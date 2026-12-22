"""Gymnasium API and the three action types."""
import sys
import gymnasium as gym, numpy as np
from gymnasium.utils.env_checker import check_env
import env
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
{"api": api, "modes": modes}[sys.argv[1]]()
