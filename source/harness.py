"""The wiring: every cable route, joint loop, clamp point and connector, in the frame of the link that carries it.

All five motor types are solid through the middle, so no cable can pass along a joint axis. Each bundle therefore wraps
around the outside of the joint like the spring of a tape measure: clamped on both links, with enough length for the
whole joint range. LOOPS holds those wraps, RUNS the lengths clipped to a link, and CIRCUITS says what is in them.
"""
import math
import numpy as np
from dsl import cyl, plate, box, cut, tube, curve

TRUNK, UPPER, FORE, HAND, HEAD = 8.0, 5.5, 5.0, 4.0, 2.6                  # bundle radii, mm: waist and lift, upper arm, forearm, hand, head
SPARE = 1.10                                                              # loop length over the shortest that reaches

# joint: (link that carries the drawn loop, centre, axis, direction of 0 deg, plane along the axis, radius, clamp on the parent deg,
#         clamp on the child at joint zero deg, bundle radius). Angles are right-handed about the axis.
LOOPS = {
    "waist":     ("base",     (0, 0, 0),    (0, 0, 1),  (1, 0, 0),  284,  106, -90, -180, TRUNK),
    "j1":        ("shoulder", (0, 0, 0),    (0, -1, 0), (0, 0, 1),  101,  71,  0,   90,   UPPER),
    "j2":        ("arm1",     (0, 0, 0),    (1, 0, 0),  (0, 0, 1),  -17,  59,  0,   -125, UPPER),
    "j3":        ("arm2",     (0, 0, 0),    (0, 0, 1),  (0, 1, 0),  -119, 62,  0,   180,  UPPER),
    "j4":        ("arm3",     (0, 0, -310), (0, -1, 0), (0, 0, 1),  48,   54,  0,   -180, FORE),
    "j5":        ("arm4",     (0, 0, 0),    (0, 0, 1),  (0, 1, 0),  -101, 49,  0,   180,  FORE),
    "j6":        ("arm5",     (0, 0, -280), (0, -1, 0), (0, 0, 1),  65,   36,  0,   180,  FORE),
    "j7":        ("arm6",     (0, 0, 0),    (1, 0, 0),  (0, -1, 0), -39,  50,  15,  90,   HAND),
    "head_pan":  ("carriage", (66, 0, 0),   (0, 0, 1),  (-1, 0, 0), 257,  33,  0,   180,  HEAD),
    "head_tilt": ("pan",      (48, 0, 297), (0, 1, 0),  (0, 0, -1), 38,   26,  0,   -90,  HEAD)}

CHAIN = dict(x=-126, y=38, fixed=985, bend=38, spare=70)                  # cable chain on the back of the column: runs at y = +-38


def ring(loop, deg):
    """Point on a loop's circle, in the frame of the link that carries it."""
    _, o, ax, zero, s, r, *_ = loop; o, ax, u = (np.array(v, float) for v in (o, ax, zero)); v = np.cross(ax, u); a = math.radians(deg)
    return tuple(np.round(o + ax*s + r*(math.cos(a)*u + math.sin(a)*v), 3))


def wrap(joint):
    """The loop as drawn at joint zero."""
    l = LOOPS[joint]; a, b = l[6], l[7]; n = max(3, int(abs(b - a)/15) + 1)
    return [ring(l, t) for t in np.linspace(a, b, n)]


def loop_length(joint, lo, hi):
    """(length to cut, widest wrap in deg) for joint limits in degrees."""
    l = LOOPS[joint]; w = max(abs(l[7] + q - l[6]) for q in (lo, hi)); return SPARE*l[5]*math.radians(w), w


def corner(a, p, z):
    """Point in a wheel corner: a mm from the steer axis along the diagonal, away from the waist, and p mm to its left."""
    c = math.sqrt(.5); return (round(c*(a - p), 2), round(c*(a + p), 2), z)


def around(r, z, lo, hi, step=20):
    n = max(2, int(abs(hi - lo)/step) + 1); return [(r*math.cos(math.radians(t)), r*math.sin(math.radians(t)), z) for t in np.linspace(lo, hi, n)]


# name: (link, radius, points, what it is)
RUNS = {
    # ── base ──
    "BAT": ("base", 4.0, [(-245, -40, 165), (-262, -43, 172), (-256, -46, 188), (-226, -48, 200), (-225, -48, 216), (-226, -52, 232), (-222, -62, 240)], "battery to main switch, 8 AWG pair"),
    "MAIN": ("base", 4.0, [(-196, -61, 250), (-190, -46, 268), (-196, -20, 291), (-205, 0, 286)], "main switch to contactor, 8 AWG"),
    "BUS": ("base", 4.0, [(-262, 4, 281), (-264, 20, 279), (-266, 36, 278), (-258, 54, 270), (-246, 68, 258), (-240, 78, 250)], "contactor to fuse block, 8 AWG"),
    "RING_L": ("base", 6.0, [(-186, 72, 224), (-165, 66, 220), *around(119, 219, 146, 25), (138, 40, 219), (180, 52, 219), (196, 66, 222)], "left ring: wheel corners, brake chopper"),
    "RING_R": ("base", 6.0, [(-186, 66, 230), (-170, 40, 222), (-150, 0, 221), (-140, -40, 220), *around(119, 219, 214, 335), (140, -40, 219), (185, -62, 219), (214, -84, 219)], "right ring: wheel corners, DC-DC, CAN, IMU"),
    "WAIST_MOTOR": ("base", 3.0, [(-44, 0, 213), (-47, 3, 202), (-54, 8, 193), (-80, 20, 191), (-115, 34, 191), (-137, 42, 200), (-142, 46, 212), (-150, 52, 219)], "waist motor"),
    "RT_CAN": ("base", 5.0, [(70, -182, 230), (66, -168, 226), (52, -140, 220), (30, -119, 219)], "seven CAN pairs from the controller"),
    "DCDC": ("base", 3.0, [(-60, -179, 236), (-60, -168, 230), (-62, -140, 220), (-60, -112, 219)], "DC-DC in and out"),
    "THOR": ("base", 4.0, [(-60, 180, 236), (-60, 168, 230), (-62, 140, 222), (-60, 112, 220)], "24 V, Ethernet and USB to the computer"),
    "TO_WAIST": ("base", TRUNK, [(40, -128, 222), (24, -124, 230), (6, -114, 250), (0, -107, 268), (-4, -106, 280), (-14, -105, 284)], "trunk up into the waist tray"),
    "LIDAR": ("base", 2.6, [(185, -46, 220), (205, -44, 226), (232, -28, 250), (252, -12, 276), (266, 0, 296)], "lidar: 24 V and Ethernet"),
    "RESISTOR": ("base", 2.2, [(230, 60, 240), (228, 48, 236), (226, 30, 230), (226, 24, 226)], "brake resistor"),
    "ESTOP": ("base", 2.2, [(-268, 0, 296), (-264, -16, 282), (-262, -36, 275), (-256, -52, 270), (-246, -66, 263)], "emergency stop loop: two contacts"),
    # ── wheel corners: once per corner ──
    "STEER_MOTOR": ("mount", 3.0, [corner(-172, 0, 219), corner(-150, 0, 219), corner(-134, 0, 216)], "steer motor"),
    "TO_SLIP": ("mount", 3.0, [corner(-171, 8, 219), corner(-160, 34, 224), corner(-146, 48, 238), corner(-126, 50, 268), corner(-100, 44, 288), corner(-50, 18, 291), corner(-14, 3, 292), corner(0, 0, 285)], "drive motor feed to the slip ring"),
    "DRIVE_MOTOR": ("steer", 3.0, [(0, 0, 236), (0, 0, 206), (0, -5, 193), (0, -13, 190), (0, -25, 189), (-10, -37, 184), (-26, -39, 176), (-30, -39, 162), (-30, -40, 135), (-30, -40, 110)], "slip ring to the drive motor"),
    # ── column ──
    "COLUMN": ("torso", TRUNK, [ring(LOOPS["waist"], 180), (-100, 1, 297), (-97, 2, 309), (-92, 4, 335), (-85, 8, 400), (-80, 12, 560), (-76, 24, 800), (-78, 32, 930), (-88, 37, 970), (-106, 38, 985), (-126, 38, 985)], "trunk inside the column"),
    "LIFT_MOTOR": ("torso", 3.0, [(-78, 12, 520), (-60, 4, 540), (-34, 0, 546), (-10, 0, 543), (20, 0, 536), (34, 0, 530), (38, 0, 512)], "lift motor"),
    # ── carriage ──
    "OVER_CARRIAGE": ("carriage", TRUNK, [(-126, -38, 0), (-126, -56, 19), (-122, -76, 26), (-106, -96, 34), (-60, -100, 50), (-25, -98, 78), (-20, -92, 106), (-14, -80, 125), (-2, -64, 128), (14, -50, 108), (23, -41, 80), (25, -37, 50), (30, -20, 20)], "trunk over the carriage into the shoulder beam"),
    "HEAD": ("carriage", HEAD, [(40, -10, 20), (58, -2, 45), (66, 0, 70), (62, 0, 130), (52, 0, 175), (40, 0, 190), (30, 0, 204), (30, 0, 235), ring(LOOPS["head_pan"], 0)], "head motors and head camera"),
    "CROSS": ("carriage", UPPER, [(40, -52, 10), (34, -25, 4), (32, 0, 2), (34, 25, 4), (40, 52, 10)], "split to both arms, inside the beam"),
    # ── arms: modelled once, mirrored to the right ──
    "SHOULDER": ("shoulder", UPPER, [(-12, -182, 15), (-4, -174, 40), (0, -170, 62), (0, -158, 78), (0, -130, 79), (0, -110, 75), ring(LOOPS["j1"], 0)], "beam to J1"),
    "YOKE": ("arm1", UPPER, [ring(LOOPS["j1"], 90), (-84, -100, 14), (-98, -90, 34), (-98, -70, 56), (-88, -40, 74), (-62, -8, 81), (-42, 5, 78), (-28, 5, 69), ring(LOOPS["j2"], 0)], "J1 to J2"),
    "ROOT": ("arm2", UPPER, [ring(LOOPS["j2"], -125), (-14, 56, -46), (-6, 66, -60), (0, 66, -80), (0, 64, -104), ring(LOOPS["j3"], 0)], "J2 to J3"),
    "UPPER_ARM": ("arm3", FORE, [ring(LOOPS["j3"], 180), (4, -60, -134), (12, -50, -160), (14, -46, -190), (8, -46, -230), (2, -47, -250), ring(LOOPS["j4"], 0)], "J3 to J4, on the motor plate"),
    "ELBOW": ("arm4", FORE, [ring(LOOPS["j4"], -180)[:2] + (-54,), (0, -49, -68), *[(49*math.sin(t), -49*math.cos(t), -76 - 14*t/math.pi) for t in np.linspace(0, math.pi, 9)][1:], ring(LOOPS["j5"], 0)], "J4 to J5, half a turn round the J5 motor"),
    "FOREARM": ("arm5", FORE, [ring(LOOPS["j5"], 180), (0, -56, -101), (0, -62.5, -110), (0, -62, -180), (0, -63, -225), ring(LOOPS["j6"], 0)], "J5 to J6, on the motor plate"),
    "WRIST": ("arm6", HAND, [(0, -65, -36), (-10, -62, -46), (-26, -57, -34), (-36, -52, -22), ring(LOOPS["j7"], 15)], "J6 to J7"),
    "GRIP": ("arm7", HAND, [ring(LOOPS["j7"], 90), (-39, 12, -58), (-39, 30, -65), (-29, 37, -67), (-16, 34, -67), (-15, 21, -67)], "gripper motor"),
    "HAND_CAMERA": ("arm7", 2.3, [(-39, -2, -60), (-38, -26, -68), (-14, -36, -72), (18, -35, -70), (38, -28, -65), (48, -24, -66)], "wrist camera, USB 3"),
    # ── head ──
    "PAN": ("pan", HEAD, [(33, 0, 257), (42, 6, 259), (50, 24, 264), ring(LOOPS["head_tilt"], 0)], "pan to tilt"),
    "HEAD_CAMERA": ("tilt", HEAD, [(26, 38, 0), (16, 47, 0), (17, 64, 0), (32, 73, 0), (45, 72, 0), (47, 60, 0)], "head camera, USB 3")}

# circuit: (from, to, conductors, fuse, connector at the far end, runs and loops it passes through)
ARM = ["OVER_CARRIAGE", "CROSS", "SHOULDER", "j1", "YOKE", "j2", "ROOT", "j3", "UPPER_ARM", "j4", "ELBOW", "j5", "FOREARM", "j6", "WRIST", "j7"]
UP = ["RING_R", "TO_WAIST", "waist", "COLUMN", "lift"]
CIRCUITS = {
    "P1 battery": ("battery", "main switch", "2 x 8 AWG silicone", "100 A at the battery", "XT90", ["BAT"]),
    "P2 bus": ("main switch", "contactor, fuse block", "2 x 8 AWG silicone", "-", "M8 ring lugs", ["MAIN", "BUS"]),
    "P3 left arm": ("fuse block", "left J1 to J4 motors", "2 x 14 AWG silicone", "25 A", "XT30PB, one T-splice per motor", UP + ARM[:9]),
    "P4 right arm": ("fuse block", "right J1 to J4 motors", "2 x 14 AWG silicone", "25 A", "XT30PB, one T-splice per motor", UP + ARM[:9]),
    "P5 left hand": ("left J4 splice", "left J5 to J7 motors, gripper", "2 x 18 AWG silicone", "10 A inline at the splice", "XT30PB", ARM[9:] + ["GRIP"]),
    "P6 right hand": ("right J4 splice", "right J5 to J7 motors, gripper", "2 x 18 AWG silicone", "10 A inline at the splice", "XT30PB", ARM[9:] + ["GRIP"]),
    "P7 lift": ("fuse block", "lift motor", "2 x 14 AWG silicone", "25 A", "XT30PB", UP[:4] + ["LIFT_MOTOR"]),
    "P8 waist": ("fuse block", "waist motor", "2 x 14 AWG silicone", "25 A", "XT30PB", ["WAIST_MOTOR"]),
    "P9 head": ("P3 at the beam", "pan and tilt motors", "2 x 20 AWG silicone", "5 A inline", "XT30PB", ["HEAD", "head_pan", "PAN"]),
    "P10-13 wheel corners": ("fuse block", "steer and drive motor, each corner", "2 x 16 AWG silicone", "10 A each, the slip ring's limit", "XT30PB", ["RING_L", "TO_SLIP", "DRIVE_MOTOR"]),
    "P14 24 V": ("DC-DC", "computer, lidar, contactor coil", "2 x 16 AWG", "10 A", "computer: its own Microfit plug", ["DCDC", "RING_R", "THOR"]),
    "CAN 0, 1 left arm": ("controller", "J1 to J4; J5 to J7 and gripper", "2 twisted pairs 24 AWG", "-", "GH1.25 2-pin; 120 ohm at both ends", ["RT_CAN", *UP[1:], *ARM, "GRIP"]),
    "CAN 2, 3 right arm": ("controller", "J1 to J4; J5 to J7 and gripper", "2 twisted pairs 24 AWG", "-", "GH1.25 2-pin; 120 ohm at both ends", ["RT_CAN", *UP[1:], *ARM, "GRIP"]),
    "CAN 4 body": ("controller", "waist, lift, pan, tilt", "1 twisted pair 24 AWG", "-", "GH1.25 2-pin; 120 ohm at both ends", ["RT_CAN", *UP[1:], "OVER_CARRIAGE", "HEAD", "head_pan", "PAN"]),
    "CAN 5, 6 wheels": ("controller", "front corners; rear corners", "2 twisted pairs 24 AWG", "-", "through each slip ring", ["RT_CAN", "RING_R", "TO_SLIP", "DRIVE_MOTOR"]),
    "USB cameras": ("computer", "powered USB 3 hub in the shoulder beam", "1 active USB 3 cable", "-", "USB-C", ["THOR", *UP, "OVER_CARRIAGE"]),
    "USB head": ("hub", "head camera D455", "USB 3 passive", "-", "USB-C, screw lock", ["HEAD", "head_pan", "PAN", "head_tilt", "HEAD_CAMERA"]),
    "USB hands": ("hub", "wrist camera D405, each arm", "USB 3 passive, high-flex", "-", "USB-C, screw lock", ARM[1:] + ["HAND_CAMERA"]),
    "ETH lidar": ("computer", "lidar", "Cat 5e, 4 cores, and 24 V", "2 A", "M12", ["THOR", "RING_L", "LIDAR"]),
    "S1 emergency stop": ("DC-DC", "stop button, contactor coil", "2 x 22 AWG", "2 A", "screw terminals, two contacts in series", ["ESTOP"])}


def chain_path(lift=0):
    """Centre line of the cable chain, in the torso frame, for a carriage height."""
    c = CHAIN; reach = 520/2 + math.pi*c["bend"] + c["spare"]; end = 720 + lift; low = (c["fixed"] + end - (reach - math.pi*c["bend"]))/2
    U = [(c["x"], c["bend"]*math.cos(t), low - c["bend"]*math.sin(t)) for t in np.linspace(0, math.pi, 13)]
    return [(c["x"], c["y"], c["fixed"]), (c["x"], c["y"], (c["fixed"] + low)/2), *U, (c["x"], -c["y"], (end + low)/2), (c["x"], -c["y"], end)], reach


def add(rb):
    part, buy = rb.part, rb.buy
    # ───────────── parts that guide cables ─────────────
    part("BS-08", "Waist cable tray", "PA12-CF", "base", [
        cyl("z", 0, 0, 122, 272, 275, "floor"), cyl("z", 0, 0, 122, 272, 291, "outer wall"), cut(cyl("z", 0, 0, 119, 275, 300, "channel")),
        cyl("z", 0, 0, 90, 252, 275, "collar"), cut(cyl("z", 0, 0, 84.2, 250, 300, "waist housing D168")),
        cut(plate("z", [(-3, -106, 11), (14, -106, 11)], 260, 280, "trunk entry")),
        *[cut(cyl(a, 0, 258, 2.25, *sorted((s*80, s*95)), "waist housing, M4 clear")) for a in "xy" for s in (1, -1)],
        *[cut(cyl("z", 0, 0, 5, 268, 280, "drain and tie holes", n=8, bc=106, a0=10))],
    ], color="shell", make="MJF print", sec="y", note="The trunk lies in here as one loose turn and winds up or out as the waist turns 170 deg each way.")
    part("TS-15", "Cable chain arm", "AL6061", "carriage", [
        box((-145, -15), (-83, -79), (-14, 14), "arm"), box((-145, -141), (-83, -24), (-14, 14), "chain plate"),
        *[cut(cyl("y", -50, 0, 2.75, -90, -70, "spring clamp bolt, M5 clear"))], *[cut(cyl("y", x, 0, 9, -90, -70, "lightening hole")) for x in (-120, -88)],
        *[cut(cyl("x", y, 0, 1.65, -150, -130, "chain end, M4 tapped")) for y in (-46, -30)],
    ], color="dark", make="bent sheet", sec="z", note="Shares the right-hand spring clamp's M5 screw: fit one 5 mm longer.")
    path, reach = chain_path()
    chain = [tube(path, 12.5, "chain, 25 wide")]
    part("CH-LIFT", "Cable chain, 25 x 20 inside, R38", "BUY", "torso", chain, mass=.35, color="chain", make="buy",
         note=f"{reach:.0f} mm between its ends. Drawn as a round tube at the lowest carriage height; the simulator moves it with the lift.")
    # ───────────── cables ─────────────
    links = dict(mount=[f"mount{i}" for i in range(4)], steer=[f"steer{i}" for i in range(4)])
    from mobile_base import TURNS
    for name, (link, r, pts, what) in RUNS.items():
        on = links.get(link, [link]); turn = TURNS if link == "mount" else (0,)*4
        part(f"W-{name}", f"Cable: {what}", "CABLE", on[0], [tube(pts, r, what)], more=[(l, (0, 0, 0), (0, 0, t)) for l, t in zip(on[1:], turn[1:])], color="cable", make="harness")
    for j, l in LOOPS.items():
        part(f"W-LOOP-{j}", f"Cable: loop round {j}", "CABLE", l[0], [tube(wrap(j), l[8], f"loop round {j}")], color="loop", make="harness")
    for link in dict.fromkeys(l[0] for l in LOOPS.values()):              # a clamp where each loop meets its parent link
        ends = [(wrap(j)[:2], l[8]) for j, l in LOOPS.items() if l[0] == link]
        ops = []
        for (p, q), r in ends: p, q = np.array(p), np.array(q); d = (q - p)/np.linalg.norm(q - p); ops.append(tube([p - 1*d, p + 4*d, p + 9*d], r + 2, "P-clip"))
        part(f"W-CLAMP-{link}", f"Cable clamp, {link}", "PA12-CF", link, ops, color="accent", make="P-clip")
