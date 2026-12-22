"""Physics checks of the bare robot on a flat floor."""
import mujoco, numpy as np
from control import *
def world():
    s = mujoco.MjSpec.from_file("assets/kestrel.xml")
    s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, .1], friction=[.8, .005, .0001]); m = s.compile(); d = mujoco.MjData(m); return m, d, Kestrel(m, d)
def run(k, t, log=None):
    for _ in range(int(t/k.m.opt.timestep)): mujoco.mj_step1(k.m, k.d); k.update(); mujoco.mj_step2(k.m, k.d); log is not None and log.append((k.d.qpos[k.q].copy(), k.pose(), k.d.xmat[k.base][8], k.tau.copy()))
if __name__ == "__main__":
    import build as b
    m, d, k = world(); rng = np.random.default_rng(0); err = 0
    for _ in range(50):
        q = rng.uniform(k.lo, k.hi); d.qpos[k.q] = q; mujoco.mj_kinematics(m, d); W = b.pose({n: (v*1000 if n == "lift" else v) for n, v in zip(BODY, q)})
        for s in "LR": R, t = W[f"arm7_{s}"]; err = max(err, np.abs((R @ (0, 0, -rb.LT) + t)/1000 - d.site(f"tcp_{s}").xpos).max())
    print("hand position vs design, worst of 100: %.2e m" % err)
    m, d, k = world(); L = []; run(k, 3, L); q, p, up, tau = map(np.array, zip(*L)); print("stand 3 s: joint error max %.4f rad, base drift %.4f m, upright %.6f" % (np.abs(q[-1]-READY).max(), np.hypot(*(p[-1]-p[0])[:2]), up.min())); print("  hold torques L arm", tau[-1][:7].round(1), "lift", tau[-1][16].round(0))
    for name, tw in dict(forward=(1, 0, 0), sideways=(0, 1, 0), diagonal_turn=(.5, .5, 1), fast=(3, 0, 0)).items():
        m, d, k = world(); k.set_mode("fast"); run(k, .5); k.drive(tw); L = []; run(k, 3, L); r = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, k.base, r, 1); vb = r[[3, 4, 2]]
        k.drive((0, 0, 0)); run(k, 3, L); print(f"drive {name}: reached", vb.round(3), "min upright %.5f" % min(x[2] for x in L), "stopped at", d.qvel[:2].round(4))
    m, d, k = world(); run(k, .5); worst = 0; ok = 0
    for i in range(24):
        q = rng.uniform(kin.LIMITS[:, 0] + .1, kin.LIMITS[:, 1] - .1); p, R, *_ = kin.fk(q, kin.RS); side = SIDES[i % 2]
        if p[0] < .25 or p[1] < .1 or p[2] < -.3: continue
        if i % 2: p, R = MIRROR @ p, MIRROR @ R @ MIRROR
        if k.hand(side, p, R): run(k, 2.5); a, Ra = k.tcp(side, "carriage"); worst = max(worst, np.linalg.norm(a - p)); ok += 1; k.goal[:] = READY; run(k, 2)
    print(f"hand targets: {ok} reached, worst error {worst*1000:.2f} mm")
    m, d, k = world(); run(k, .5); k.set_mode("fast"); top = 0
    for g in ([1.8, .2, 0, .3, 0, 0, 0], list(READY[:7])):
        k.goal[:7] = g; p = k.tcp("left")[0]
        for _ in range(60): run(k, .02); n = k.tcp("left")[0]; top = max(top, np.linalg.norm(n - p)/.02); p = n
    print("swing in fast mode: peak hand speed %.2f m/s, base upright %.4f" % (top, d.xmat[k.base][8]))
