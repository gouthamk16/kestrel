"""Writes assets/kestrel.xml (MuJoCo) and its meshes from the design source. Run with the main Python, from sim/."""
import os, sys
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source"))
import build as b, robot as rb, performance as pf
from draw import COL
from export import limits, shaded, quat
from cables import capsules

OUT = "assets"
s = lambda v: " ".join(f"{x:.6g}" for x in np.ravel(v))
wxyz = lambda R: s(np.roll(quat(R), 1))
FINISH = dict(alu=(.95, .38), dark=(.75, .45), steel=(1, .28), shell=(0, .42), rubber=(0, .85), motor=(.6, .42), accent=(0, .5), red=(0, .35), clear=(0, .1), cable=(0, .6), loop=(0, .6), chain=(0, .7))   # metallic, roughness
NO_HULL = ("W-", "CH-", "TS-15", "BL-", "BR-", "EL-", "RL-", "SP-", "BS-", "CM-", "GR-06", "GR-07", "TS-01", "TS-02", "TS-13", "TS-14", "SN-MID360")   # flexible, enclosed or given as exact boxes
AXES = {"steer": "RS02", "drive": "RS06", "waist": "RS04", "head": "RS05"}
FRICTION = .01      # ASSUMED Coulomb loss, share of motor peak torque


def visuals(mesh):
    """One OBJ per link and colour, in metres and in the link frame."""
    acc = {}
    for p, f, R, t, mir in b.instances():
        if p.id.startswith(("W-LOOP", "CH-")): continue          # drawn as moving capsules, see cables.py
        P, N, I = shaded(mesh[p.id]["V"], mesh[p.id]["T"]); P, N = P @ R.T + t, N @ R.T; I = I.reshape(-1, 3)
        if mir: P, N, I = P @ b.M, N @ b.M, I[:, ::-1]
        acc.setdefault((f, p.color), []).append((P/1000, N, I))
    for (f, c), items in acc.items():
        n = np.cumsum([1] + [len(P) for P, _, _ in items])
        with open(f"{OUT}/robot/{f}_{c}.obj", "w") as o:
            for P, N, _ in items:
                o.writelines("v %.6f %.6f %.6f\n" % tuple(v) for v in P); o.writelines("vn %.4f %.4f %.4f\n" % tuple(v) for v in N)
            for (_, _, I), k in zip(items, n): o.writelines("f %d//%d %d//%d %d//%d\n" % tuple(np.repeat(i, 2)) for i in I + k)
    return list(acc)


def hulls(mesh):
    """Convex hull vertices of every part that can touch something, per link."""
    out = {}
    for p, f, R, t, mir in b.instances():
        if p.id.startswith(NO_HULL) or mesh[p.id]["mass"] < .02: continue
        V = mesh[p.id]["V"] @ R.T + t
        if mir: V = V @ b.M
        out.setdefault(f, []).append((p.id, V[ConvexHull(V).vertices]/1000))
    return out


def geom(body, **k): return ET.SubElement(body, "geom", {a.rstrip("_"): v if isinstance(v, str) else s(v) for a, v in k.items()})


def fixed_shapes(f, body):
    if f == "base": geom(body, class_="collision", type="box", size=(.325, .325, .126), pos=(0, 0, .168))
    if f.startswith("wheel"): geom(body, class_="wheel", type="ellipsoid", size=(.075, .025, .075))      # rounded contact, so a steering wheel can pivot
    if f.startswith("jaw"):
        y = (1 if f[3] == "L" else -1)*(1 if f[-1] == "L" else -1)
        geom(body, class_="pad", type="box", size=(.012, .003, .020), pos=(0, y*.003, -.158))
        geom(body, class_="collision", type="box", size=(.012, .004, .0215), pos=(0, y*.010, -.1565)); geom(body, class_="collision", type="box", size=(.014, .0135, .003), pos=(0, y*.0175, -.132))


def eyes(f, body):
    """RealSense cameras, with the fields of view the maker lists: D455 colour 90 x 65, D405 87 x 58 deg."""
    if f == "tilt": ET.SubElement(body, "camera", name="head", pos="0.061 0 0", xyaxes="0 -1 0 0 0 1", fovy="65")
    if f[:4] == "arm7":
        R = b.axis_rot((0, 1, 0), np.radians(rb.CAM[1])); pivot = np.array(rb.CAM[2], float)
        ET.SubElement(body, "camera", name=f"wrist_{f[-1]}", pos=s((pivot + R @ (0, 0, -14))/1000), xyaxes=s([*(0, -1, 0), *(R @ (1, 0, 0))]), fovy="58")
        ET.SubElement(body, "site", name=f"tcp_{f[-1]}", pos=s((0, 0, -rb.LT/1000)), size=".004", group="4")


def joint(body, jn, typ, ax):
    lo, hi, effort, _ = limits(jn); k = dict(name=jn, axis=s(ax))
    if typ == "prismatic": k["type"] = "slide"
    if lo is not None: k["range"] = s((lo, hi))
    if jn[-3:-1] == "_j": arm = pf.ARM[int(jn[-1]) - 1]
    elif jn == "lift": arm = pf.ROTOR["RS06"]/.0191**2
    elif "jaw" in jn: arm = pf.ROTOR["RS05"]/.010**2/2                 # one pinion drives two racks
    else: arm = pf.ROTOR[AXES[jn.split("_")[0]]]
    ET.SubElement(body, "joint", k, armature=s(arm), frictionloss=s(FRICTION*effort))


def near(a, c):
    """Joints between two links; links this close cannot be hit within the joint limits, which the design sweeps already checked."""
    def up(f):
        path, d = {f: 0}, 0
        while b.FR[f][0]: d += b.FR[f][5] is not None; f = b.FR[f][0]; path[f] = d
        return path
    A, C = up(a), up(c); return min(A[f] + C[f] for f in A if f in C)


def main():
    os.makedirs(f"{OUT}/robot", exist_ok=True); mesh = b.build(); vis = visuals(mesh); hull = hulls(mesh); props = pf.links(mesh)
    root = ET.Element("mujoco", model="kestrel"); ET.SubElement(root, "compiler", angle="radian", meshdir="robot", autolimits="true"); ET.SubElement(root, "option", timestep=".002", impratio="10", noslip_iterations="5", integrator="implicitfast", cone="elliptic")
    D = ET.SubElement(root, "default")
    for name, k in dict(visual=dict(contype="0", conaffinity="0", group="2", mass="0"), collision=dict(group="3", mass="0", friction=".5 .005 .0001"),
                        pad=dict(group="3", mass="0", friction="1 .01 .0002", condim="4", priority="1", solref=".006 1"), wheel=dict(group="3", mass="0", friction=".8 .004 .0002", condim="4", priority="1")).items():
        ET.SubElement(ET.SubElement(D, "default", {"class": name}), "geom", k)
    A = ET.SubElement(root, "asset")
    for c, v in COL.items(): m, r = FINISH[c]; ET.SubElement(A, "material", name=f"robot_{c}", rgba=s((*v, .35 if c == "clear" else 1)), metallic=s(m), roughness=s(r))
    for f, c in vis: ET.SubElement(A, "mesh", name=f"{f}_{c}", file=f"{f}_{c}.obj", inertia="shell")
    body = {None: ET.SubElement(root, "worldbody")}
    for f, (par, org, e, typ, ax, jn) in b.FR.items():
        B = body[f] = ET.SubElement(body[par], "body", name=f, pos=s(np.array(org)/1000), quat=wxyz(b.euler(e)))
        if par is None: ET.SubElement(B, "freejoint", name="root"); ET.SubElement(B, "site", name="imu", pos="0 0 .25", group="4")
        if jn: joint(B, jn, typ, ax)
        if f in props: M, c, I = props[f]; ET.SubElement(B, "inertial", mass=s(M), pos=s(c), fullinertia=s((I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2])))
        for g, c in vis:
            if g == f: geom(B, class_="visual", type="mesh", mesh=f"{f}_{c}", material=f"robot_{c}")
        for n, (pid, V) in enumerate(hull.get(f, [])):
            ET.SubElement(A, "mesh", name=f"hull_{f}_{pid}_{n}", vertex=s(V), maxhullvert="32"); geom(B, class_="collision", type="mesh", mesh=f"hull_{f}_{pid}_{n}")
        fixed_shapes(f, B); eyes(f, B)
    for name, r, half, colour in capsules():
        B = ET.SubElement(body[None], "body", name=name, mocap="true", pos="0 0 -1"); geom(B, class_="visual", type="capsule", size=(r, half), material=f"robot_{colour}")
    C = ET.SubElement(root, "contact"); F = list(b.FR)
    for i, a in enumerate(F):
        for c in F[i+1:]:
            if near(a, c) <= 2 or {a[:5], c[:5]} & {"wheel", "steer", "mount"}: ET.SubElement(C, "exclude", body1=a, body2=c)
    T, E, U = ET.SubElement(root, "tendon"), ET.SubElement(root, "equality"), ET.SubElement(root, "actuator")
    act = lambda name, cap, **k: ET.SubElement(U, "motor", name=name, ctrlrange=s((-cap, cap)), **k)
    for q in ("left", "right"):
        for i in range(7): act(f"{q}_j{i+1}", pf.limit("burst")[i], joint=f"{q}_j{i+1}")
    for q in ("left", "right"):
        t = ET.SubElement(T, "fixed", name=f"{q}_jaws"); [ET.SubElement(t, "joint", joint=f"{q}_jaw_{x}", coef="1") for x in "ab"]
        ET.SubElement(E, "joint", joint1=f"{q}_jaw_a", joint2=f"{q}_jaw_b", solref=".004 1"); act(f"{q}_jaw", 140, tendon=f"{q}_jaws")
    act("lift", 420, joint="lift"); [act(n, .8*pf.MOTOR[AXES[n.split("_")[0]]][1], joint=n) for n in ("waist", "head_pan", "head_tilt", *(f"{a}_{i}" for a in ("drive", "steer") for i in range(4)))]
    ET.SubElement(U, "general", name="lift_spring", joint="lift", gainprm="0", biastype="affine", biasprm="200 0 0")                     # two 50 N strips a side, constant force
    ET.indent(root); ET.ElementTree(root).write(f"{OUT}/kestrel.xml"); print(len(vis), "visual meshes,", sum(map(len, hull.values())), "hulls, mass", round(sum(v[0] for v in props.values()), 2))


if __name__ == "__main__": main()
