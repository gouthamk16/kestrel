"""The base: an open frame on four powered casters. Base frame origin is on the floor under the waist; x is forward.

Every motor, connector and fastener can be reached without taking a cover off. Each wheel module is one corner:

    steer motor (RS02) stands on the deck, output up, beside the steer axis
      -> 40T:40T belt -> hollow stem, which leaves the steer axis free for a stock 22 mm slip ring
      -> bolted fork -> drive motor (RS06) inside the wheel, with a second bearing outboard of the tyre
"""
import math
from dsl import plate, cyl, box, cut

DECK = 208                        # top of the chassis plate
UNDER = DECK - 12                 # its underside; 12 mm keeps rocking stiff, see plate_check.py
SHELF = DECK + 4                  # top of the electronics shelves
CENTRES = 100                     # steer motor to steer axis: 5MGT-400 belt on two 40T pulleys
STEER_OUT = 254                   # output face of the steer motor
BUMPER = 330                      # half the footprint
D = CENTRES/math.sqrt(2)
TURNS = (0, -90, 90, 180)         # each corner is the (+x, +y) corner turned about z

STEEP = "M5 clear, countersunk"


def spin(x, y, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return round(c*x - s*y, 3), round(s*x + c*y, 3)


def add(rb):
    part, buy, holes, ACT = rb.part, rb.buy, rb.holes, rb.ACT
    TRAIL, WHEEL_R, C = rb.TRAIL, rb.WHEEL_R, rb.CASTER
    four = [(sx, sy) for sx in (1, -1) for sy in (1, -1)]
    CM = [f"steer{i}" for i in range(4)]; FM = [f"mount{i}" for i in range(4)]; WL = [f"wheel{i}" for i in range(4)]

    def spread(links, loc=(0, 0, 0), rot=(0, 0, 0), turned=False):
        """Keyword arguments that place a part at all four corners."""
        at = [(l, loc, (0, 0, t) if turned else rot) for l, t in zip(links, TURNS)]
        return dict(loc=at[0][1], rot=at[0][2], more=at[1:])

    def fixed(id, name, mat, ops, **k): part(id, name, mat, FM[0], ops, **spread(FM, turned=True), **k)
    def steers(id, name, mat, ops, **k): part(id, name, mat, CM[0], ops, **spread(CM), **k)
    def rolls(id, name, mat, ops, **k): part(id, name, mat, WL[0], ops, **spread(WL), **k)

    # ───────────── frame ─────────────
    side_screws = [(sx*x, sy*y) for x, y in ((120, 188), (22, 152)) for sx, sy in four]
    end_screws = [(sx*x, sy*y) for x, y in ((194, 108), (196, 25)) for sx, sy in four]
    straps = [(x + dx, sy*101) for x in (-170, 10) for dx in (-12, 12) for sy in (1, -1)]
    motor_slots = []
    for i, (qx, qy) in enumerate(rb.Q):
        mx, my = spin(-D, -D, TURNS[i]); ux, uy = spin(math.sqrt(.5), math.sqrt(.5), TURNS[i])
        base = holes("RS02", "steer", "rear", 0, 0, 1, 0, 1, "")
        for a in base.at:
            hx, hy = spin(36.5*math.cos(math.radians(a)), 36.5*math.sin(math.radians(a)), TURNS[i])
            motor_slots.append(cut(plate("z", [(qx + mx + hx + s*1.5*ux, qy + my + hy + s*1.5*uy, 1.75) for s in (-1, 1)], 180, 220, "steer motor slot for an M3 screw, 3 mm of belt tension travel")))
    part("BS-01", "Chassis plate", "AL6061", "base", [
        plate("z", [(x, y, 12) for x in (-205, 60) for y in (100, -100)], UNDER, DECK, "spine over the battery"),
        plate("z", [(x, y, 12) for x in (40, 200) for y in (40, -40)], UNDER, DECK, "front tongue"),
        *[plate("z", [(sx*50, sy*50, 50), (sx*C, sy*C, 66)], UNDER, DECK, "corner arm") for sx, sy in four],
        *[plate("z", [(sx*134, sy*134, 50), (sx*194, sy*108, 14)], UNDER, DECK, "end shelf pad") for sx, sy in four],
        *[plate("z", [(sx*134, sy*134, 50), (sx*120, sy*188, 14)], UNDER, DECK, "side shelf pad") for sx, sy in four],
        *[plate("z", [(-22, sy*152, 14), (22, sy*152, 14), (0, 0, 60)], UNDER, DECK, "side tab") for sy in (1, -1)],
        *[cut(cyl("z", x, y, 29, 180, 220, "steer stem clearance")) for x, y in rb.Q],
        *[cut(cyl("z", x, y, 2.1, 180, 220, "steer housing, M5 tapped", n=9, bc=57, a0=5 + t)) for (x, y), t in zip(rb.Q, TURNS)],
        *motor_slots,
        *[cut(cyl("z", x + spin(-D, -D, t)[0], y + spin(-D, -D, t)[1], 24, 180, 220, "steer motor cooling")) for (x, y), t in zip(rb.Q, TURNS)],
        cut(cyl("z", 0, 0, 59, 180, 220, "waist motor access and wiring port")),
        cut(cyl("z", 0, 0, 2.55, 180, 220, "waist housing, M6 tapped", n=8, bc=90)),
        *[cut(cyl("z", x, y, 2.1, 180, 220, "shelf, M5 tapped")) for x, y in side_screws + end_screws],
        *[cut(cyl("z", x, y, 2.1, 180, 220, "battery cradle, M5 tapped")) for x, y in straps],
        *[cut(plate("z", [(-150, sy*20, 8), (-150, sy*70, 8), (-125, sy*20, 8), (-125, sy*60, 8)], 180, 220, "cable window over the battery")) for sy in (1, -1)],
        cut(plate("z", [(130, 0, 15), (165, 0, 15)], 180, 220, "front cable window")),
    ], color="alu", make="waterjet + drill", sec="y", note="One flat plate. The corner arms carry the wheels; everything else hangs from or stands on it.")

    part("BS-02", "Battery cradle", "AL6061", "base", [
        box((-248, 88), (-86, 86), (62, 65), "floor"),
        *[cut(box((x, x + 75), sorted((sy*12, sy*68)), (60, 70), "window")) for x in (-135, -50) for sy in (1, -1)],
        box((-248, -245), (-86, 86), (62, 100), "rear lip"), box((85, 88), (-86, 86), (62, 100), "front lip"),
        *[box((x - 20, x + 20), sorted((sy*83, sy*86)), (62, UNDER), "side strap") for x in (-170, 10) for sy in (1, -1)],
        *[box((x - 20, x + 20), sorted((sy*83, sy*112)), (UNDER - 3, UNDER), "strap foot") for x in (-170, 10) for sy in (1, -1)],
        *[cut(cyl("z", x, y, 2.75, 188, 200, "chassis bolt, M5 clear")) for x, y in straps],
    ], color="dark", make="sheet, bent + welded", sec="y", note="Open on all sides, so the pack, its labels and its leads stay in view. Undo eight bolts and the pack drops out.")

    grid = lambda xs, ys: [cut(cyl("z", x, y, 1.65, 200, 220, "device grid, M4 tapped, 28 pitch")) for x in xs for y in ys]
    part("BS-03", "Side shelf", "AL6061", "base", [
        plate("z", [(x, y, 12) for x in (127, -127) for y in (190, 288)], 208, 212, "shelf"),
        plate("z", [(24, 150, 12), (-24, 150, 12), (70, 190, 12), (-70, 190, 12)], 208, 212, "inner tab"),
        *[cut(cyl("z", x, y, 2.75, 200, 220, STEEP)) for x, y in side_screws if y > 0],
        *[cut(cyl("z", x, y, 5, 209.4, 220, "M5 countersink D10")) for x, y in side_screws if y > 0],
        *grid(range(-112, 113, 28), (200, 228, 256, 284)),
        *[cut(cyl("z", x, 291, 2.1, 200, 220, "bumper bracket, M5 tapped")) for x in (52, 68, -52, -68)],
    ], rot=(0, 0, 0), more=[("base", (0, 0, 0), (0, 0, 180))], color="dark", make="laser cut", sec="x", note="Left: computer. Right: DC-DC converter and motor controller. Same part both sides.")
    part("BS-04", "End shelf", "AL6061", "base", [
        plate("z", [(x, y, 12) for x in (192, 288) for y in (118, -118)], 208, 212, "shelf"),
        *[cut(cyl("z", x, y, 2.75, 200, 220, STEEP)) for x, y in end_screws if x > 0],
        *[cut(cyl("z", x, y, 5, 209.4, 220, "M5 countersink D10")) for x, y in end_screws if x > 0],
        *grid((206, 234, 262), (70, 98, -70, -98)),
        *[cut(plate("z", [(224, sy*42, 7), (224, sy*54, 7)], 200, 220, "cable window")) for sy in (1, -1)],
        *[cut(cyl("z", x, sy*46, 2.1, 200, 220, "stand, M5 tapped")) for x in (250, 288) for sy in (1, -1)],
        *[cut(cyl("z", 291, y, 2.1, 200, 220, "bumper bracket, M5 tapped")) for y in (72, 88, -72, -88)],
    ], more=[("base", (0, 0, 0), (0, 0, 180))], color="dark", make="laser cut", sec="y", note="Front: lidar and brake resistor. Rear: contactor, fuses and emergency stop. Same part both ends.")
    part("BS-05", "Sensor stand", "AL6061", "base", [
        box((236, 304), (-38, 38), (292, 296), "top"), *[box((240, 298), sorted((sy*34, sy*38)), (212, 296), "leg") for sy in (1, -1)],
        *[box((240, 298), sorted((sy*34, sy*54)), (212, 216), "foot") for sy in (1, -1)],
        *[cut(cyl("z", x, sy*46, 2.75, 205, 220, "shelf bolt, M5 clear")) for x in (250, 288) for sy in (1, -1)],
        *[cut(box((254, 284), sorted((sy*30, sy*42)), (228, 286), "cable window")) for sy in (1, -1)],
        cut(cyl("z", 270, 0, 12, 285, 300, "cable hole")),
    ], more=[("base", (0, 0, 0), (0, 0, 180))], color="alu", make="bent sheet", sec="y", note="Front one carries the lidar, rear one the emergency stop. Drill the top to the device's own hole pattern.")
    ring = lambda r: [(sx*270, sy*270, r) for sx, sy in four]
    clip = [((0, s*80, 0), (0, 0, t)) for t in (0, 180) for s in (1, -1)] + [((s*60, 0, 0), (0, 0, t)) for t in (90, 270) for s in (1, -1)]
    part("BS-06", "Bumper rail", "AL6061", "base", [
        plate("z", ring(60), 40, 60, "outer line, 660 square, R60"), cut(plate("z", ring(50), 30, 70, "inner line, 10 wall")),
        *[cut(cyl(a, s*w, 50, 2.75, lo, hi, "bracket bolt, M5 clear")) for a, w in (("x", 80), ("y", 60)) for s in (1, -1) for lo, hi in ((315, 335), (-335, -315))],
    ], color="accent", make="20 x 10 flat bar, two halves, joined behind the brackets", sec="y", note="40 mm above the floor, so a shoe meets the rail before it can reach a wheel.")
    part("BS-07", "Bumper bracket", "AL6061", "base", [
        box((312, 320), (-15, 15), (40, 208), "drop leg"), box((276, 320), (-15, 15), (200, 208), "top flange"),
        *[cut(cyl("z", 291, y, 2.75, 195, 212, "shelf bolt from below, M5 clear")) for y in (8, -8)],
        cut(cyl("x", 0, 50, 2.1, 305, 325, "bumper rail, M5 tapped")),
    ], loc=clip[0][0], rot=clip[0][1], more=[("base", *c) for c in clip[1:]], color="dark", make="bent sheet", sec="y")

    # ───────────── wheel modules: turning parts ─────────────
    top = [(-8, 8), (-52, 8)]                                     # upper corners of both cheeks: x, radius
    fork_x = (-10, -30, -50)
    steers("CM-01", "Fork crown", "AL7075", [
        plate("z", [(0, 0, 30), *[(x, y, 10) for x in (-8, -52) for y in (-47, 23)]], 158, 168, "crown"),
        *[cut(cyl("z", x, y, 2.75, 150, 175, "cheek bolt, M5 clear")) for x in fork_x for y in (-52, 28)],
        cut(cyl("z", 0, 0, 2.75, 150, 170, "stem bolt from below, M5 clear, low head", n=6, bc=16, a0=30)),
        cut(cyl("z", 0, 0, 4.7, 150, 162, "M5 low-head counterbore, 4 deep", n=6, bc=16, a0=30)),
        cut(plate("z", [(-22, -39, 4), (-38, -39, 4)], 150, 175, "motor lead slot")),
    ], color="dark", sec="x", note="The crown and two cheeks are flat plates bolted together, in place of one deep-milled fork.")
    steers("CM-10", "Fork cheek, motor side", "AL7075", [
        plate("y", [(-TRAIL, WHEEL_R, 46), *[(x, 150, r) for x, r in top]], -57, -47, "cheek"),
        *rb.mount("RS06", "drive", -TRAIL, WHEEL_R, 2, 10), cut(cyl("y", -TRAIL, WHEEL_R, 28, -60, -45, "cooling bore")),
        *[cut(cyl("z", x, -52, 2.1, 143, 160, "crown bolt, M5 tapped 15 deep")) for x in fork_x],
    ], color="dark", sec="x", sec_at=-TRAIL, note="30 mm trail makes the base truly holonomic.")
    steers("CM-11", "Fork cheek, outer", "AL7075", [
        plate("y", [(-TRAIL, WHEEL_R, 22), *[(x, 150, r) for x, r in top]], 23, 33, "cheek"),
        cut(cyl("y", -TRAIL, WHEEL_R, 14, 24.5, 40, "6902 bearing bore, D28 H7")), cut(cyl("y", -TRAIL, WHEEL_R, 12, 20, 40, "lip bore, 1.5 mm lip")),
        *[cut(cyl("z", x, 28, 2.1, 143, 160, "crown bolt, M5 tapped 15 deep")) for x in fork_x],
    ], color="dark", sec="x", sec_at=-TRAIL, note="The wheel now runs between two bearings. Before, the motor's own output bearing carried the wheel alone.")
    steers("CM-02", "Steer stem", "STEEL", [
        cyl("z", 0, 0, 20, 168, 250, "tube D40"), cyl("z", 0, 0, 25, 202, 224, "bearing journal D50 h6"),
        cyl("z", 0, 0, 27.5, 204, 211, "thrust shoulder, carries the wheel load"),
        cut(cyl("z", 0, 0, 12, 214, 255, "slip ring bore D24")), cut(cyl("z", 0, 0, 6.5, 172, 220, "lead bore")),
        cut(cyl("z", 0, 0, 2.1, 160, 182, "fork bolt, M5 tapped", n=6, bc=16, a0=30)),
        cut(cyl("z", 0, 0, 1.65, 238, 255, "pulley bolt, M4 tapped 12 deep", n=6, bc=16)),
        cut(cyl("y", 0, 190, 6, -30, 0, "lead exit")),
    ], color="steel", make="turned", sec="y", note="Goes in from below. The pulley hub clamps the bearing's inner ring against the shoulder.")
    steers("CM-08", "Stem pulley 40T", "AL7075", [
        cyl("z", 0, 0, 27.5, 224, 256, "hub, clamps the bearing"), rb.pulley("z", 0, 0, 40, 256, 272, "40T 5MGT teeth, PD 63.66"),
        cut(cyl("z", 0, 0, 20, 220, 250, "stem bore D40 H7")), cut(cyl("z", 0, 0, 12, 245, 275, "slip ring bore")),
        cut(cyl("z", 0, 0, 2.25, 245, 275, "stem bolt, M4 clear", n=6, bc=16)), cut(cyl("z", 0, 0, 3.7, 256, 275, "bolt-head counterbore", n=6, bc=16)),
    ], color="steel", make="turned + hobbed", sec="y")
    rolls("CM-05", "Wheel rim", "AL6061", [
        cyl("y", 0, 0, 61, -20, 20, "rim"), cut(cyl("y", 0, 0, 55, -25, 2, "motor side bore")), cut(cyl("y", 0, 0, 55, 10, 25, "outer bore")),
        *rb.output("RS06", "drive", 0, 0, 2, 8, relief=50), cut(cyl("y", 0, 0, 10, 0, 12, "lightening holes", n=6, bc=36)),
    ], color="alu", make="turned", sec="x")
    rolls("CM-12", "Stub axle", "STEEL", [
        cyl("y", 0, 0, 18, 10, 14, "flange, bolted through the rim"), cyl("y", 0, 0, 10, 14, 24.5, "bearing shoulder"), cyl("y", 0, 0, 7.5, 14, 33, "journal D15 h6"),
        cut(holes("RS06", "drive", "out", 0, 0, 2.25, 5, 15, "rim and motor bolt, M4 clear")),
        cut(holes("RS06", "drive", "out", 0, 0, 3.7, 14, 26, "driver clearance")),
    ], color="steel", make="turned", sec="x", note="Six M4 x 16 screws go through this flange and the rim into the drive motor.")
    rolls("CM-06", "Tyre", "PU", [
        cyl("y", 0, 0, 75, -20, 20, "tread D150"), cut(cyl("y", 0, 0, 61, -25, 25, "rim bore")),
    ], color="rubber", make="cast PU 90A", sec="x")

    # ───────────── wheel modules: parts fixed to the deck ─────────────
    fixed("CM-03", "Steer housing", "AL6061", [
        cyl("z", 0, 0, 62, 208, 214, "deck flange"), cyl("z", 0, 0, 48, 208, 230, "barrel"),
        cut(cyl("z", 0, 0, 40, 200, 224, "RB5013 seat D80 H7, open below")), cut(cyl("z", 0, 0, 35, 222, 232, "lip bore")),
        cut(cyl("z", 0, 0, 2.75, 200, 220, "deck bolt, M5 clear", n=9, bc=57, a0=5)),
        cut(cyl("z", -D, -D, 43, 200, 216, "room for the steer motor foot to slide")),
    ], color="dark", make="turned", sec="y", note="Bearing goes in from below, up to the 6 mm lip. The deck and CM-07 trap it.")
    fixed("CM-07", "Bearing spacer ring", "AL6061", [
        cyl("z", 0, 0, 39.9, 208, 211, "ring"), cut(cyl("z", 0, 0, 33, 200, 215, "bore D66"))], color="alu", make="turned", sec="y")
    fixed("CM-04", "Steer motor foot", "AL6061", [
        cyl("z", -D, -D, 41, 208, 222, "ring"), cut(cyl("z", -D, -D, 33, 200, 230, "end cover clearance")),
        cut(box((-D - 60, -D + 60), (-D - 9, -D + 9), (211.5, 230), "connector slot", turn=("z", 45, (-D, -D, 0)))),
        cut(holes("RS02", "steer", "rear", -D, -D, 1.75, 200, 230, "RS02 body mount, M3 clear")),
    ], color="alu", sec="x", sec_at=-D, note="Six M3 x 35 screws go up through the deck slots and this ring into the motor. Slide the motor to tension the belt, then tighten.")
    fixed("CM-13", "Belt guard", "PC", [
        plate("z", [(0, 0, 36), (-D, -D, 37)], 279, 283, "guard"),
        plate("z", [(57*math.cos(math.radians(a)), 57*math.sin(math.radians(a)), 8) for a in (45, 165, 285)], 279, 283, "post lugs"),
        cut(cyl("z", 0, 0, 11.3, 270, 290, "slip ring body")), cut(cyl("z", 0, 0, 1.25, 270, 290, "slip ring flange, M3 tapped", n=3, bc=17.7, a0=105)),
        *[cut(cyl("z", 57*math.cos(math.radians(a)), 57*math.sin(math.radians(a)), 2.75, 270, 290, "post bolt, M5 clear")) for a in (45, 165, 285)],
    ], color="clear", make="laser cut", sec="x", note="Clear polycarbonate: the belt and pulleys stay in view, fingers stay out. Also holds the slip ring's fixed half.")
    posts = [spin(57, 0, a) for a in (45, 165, 285)]
    at = [(f"mount{i}", (*spin(x, y, t), 0), (0, 0, 0)) for i, t in enumerate(TURNS) for x, y in posts]
    part("CM-14", "Guard post", "AL6061", "mount0", [
        cyl("z", 0, 0, 5, 214, 279, "post D10"), cyl("z", 0, 0, 2.05, 202, 214, "stud, M5 male thread, drawn at root size"), cut(cyl("z", 0, 0, 2.1, 266, 285, "M5 tapped"))],
        loc=at[0][1], more=at[1:], make="turned", sec="y", note="Screws in place of three of the nine housing bolts.")
    fixed("CM-09", "Steer motor pulley 40T", "AL7075", [
        cyl("z", -D, -D, 33.5, 254, 256, "belt flange"), rb.pulley("z", -D, -D, 40, 256, 272, "40T 5MGT teeth, PD 63.66"),
        *rb.output("RS02", "steer", -D, -D, STEER_OUT, 18, relief=False), cut(holes("RS02", "steer", "out", -D, -D, 3.7, 260, 275, "bolt-head counterbore")),
        cut(cyl("z", -D, -D, 6, 250, 275, "lightening bore")),
    ], color="steel", make="turned + hobbed", sec="x", sec_at=-D, note="Turns with the steer motor; drawn on the fixed module because it turns in place.")

    # ───────────── bought-in parts ─────────────
    for l in CM: rb.motor("RS06", l, (-TRAIL, 2, WHEEL_R), "drive")
    for l, t in zip(FM, TURNS): rb.motor("RS02", l, (*spin(-D, -D, t), STEER_OUT), "steer", t)
    at = [(l, (0, 0, 211), (0, 0, 0)) for l in FM]
    rb.bearing("BR-RB5013", "Crossed roller RB5013", 25, 40, 13, .27, *at[0], at[1:])
    at = [(l, (-TRAIL, 24.5, WHEEL_R), (-90, 0, 0)) for l in CM]
    rb.bearing("BR-6902", "Bearing 6902-2RS 15x28x7", 7.5, 14, 7, .016, *at[0], at[1:])
    far = lambda *a, **k: buy(*a, **{**spread(FM, turned=True), **k})
    far("BL-STEER", "Belt 5MGT-400-15, steer", FM[0], rb.belt("z", (0, 0, 40), (-D, -D, 40), 256.5, 271.5, "belt outside line"), .020, "rubber", sec="x")
    far("EL-SLIP", "Capsule slip ring D22", FM[0], [
        cyl("z", 0, 0, 11, 240, 283, "body D22"), cyl("z", 0, 0, 22, 283, 285.5, "flange D44"), cyl("z", 0, 0, 4, 236, 240, "lead gland"),
        cut(cyl("z", 0, 0, 1.75, 280, 290, "flange screw, M3 clear", n=3, bc=17.7, a0=105))], .06, "accent",
        note="Stock 22 mm capsule type: 2 x 10 A for the drive motor, 2 to 4 signal rings for CAN. Rated 250 to 300 rpm, so software caps steering at 25 rad/s.")

    y0 = SHELF + 5                                                # room under the computer for the clip screws
    buy("EL-BAT", "Battery 13S 48 V 30 Ah", "base", [box((-245, 85), (-80, 80), (66, 186), "pack 330 x 160 x 120")], 10.0, "accent", note="Slot for a pack up to 330 x 160 x 125. Measure yours before bending the cradle.")
    buy("EL-THOR", "Jetson AGX Thor dev kit", "base", [box((-121.6, 121.6), (180, 292.4), (y0, y0 + 56.9), "243.2 x 112.4 x 56.9"),
        *[cut(box((x, x + 3), (187, 285), (y0 + 50, y0 + 60), "fin gap")) for x in range(-110, 110, 10)]], 1.86, "motor", note="Runs from the 24 V rail (its input takes 9 to 28 V, 8 A at most).")
    part("EL-CLIP", "Computer corner clip", "AL6061", "base", [
        box((122, 125), (262, 292.4), (212, 236), "side wall"), box((95, 125), (292.7, 295.7), (212, 236), "end wall"), box((122, 125), (285, 295.7), (212, 236), "corner"), box((104, 125), (262, 295.7), (212, 214), "foot"),
        cut(cyl("z", 112, 284, 2.25, 205, 220, "shelf bolt, M4 clear, low head")),
        cut(box((118, 130), (266, 280), (222, 230), "strap slot")),
    ], more=[("base", (0, 0, 0), (0, 0, 180), "mirror")], color="dark", make="bent sheet", sec="x", note="Two outer clips and a strap hold the computer. The kit has no published mounting holes.")
    buy("EL-DIN", "DIN rail TS35 x 130", "base", [box((-128, 2), (-253, -218), (212, 219.5), "rail 35 x 7.5")], .04, "steel", sec="x")
    buy("EL-DCDC", "DC-DC 48 V to 24 V, 240 W (DDR-240C-24)", "base", [box((-125.2, 0), (-292.5, -179), (219.5, 259.5), "125.2 x 113.5 x 40"),
        *[cut(box((x, x + 4), (-285, -190), (256, 262), "vent")) for x in range(-115, -8, 12)]], .75, "accent", note="One 24 V rail feeds the computer and the lidar. 9 A below 43 V in, 10 A above.")
    buy("EL-RT", "Slot: motor controller, 7 CAN", "base", [box((4, 132), (-292, -182), (212, 262), "slot 128 x 110 x 50"),
        *[cut(box((14 + 17*i, 25 + 17*i), (-300, -288), (222, 234), "CAN connector")) for i in range(7)]], .6, "accent", note="Reserved space on the M4 grid. No product is chosen yet: it needs seven 1 Mbit/s CAN ports and a 500 Hz loop.")
    buy("EL-CONT", "Contactor GX14, 24 V coil", "base", [box((-291, -176), (-30, 30), (212, 270), "115 x 60 x 58"), *[cyl("z", x, 0, 5, 270, 284, "M8 terminal") for x in (-262, -205)]], .43, "motor", note="The emergency stop opens its coil and takes 48 V off every motor.")
    buy("EL-FUSE", "Slot: fuse block, 8 way", "base", [box((-290, -186), (60, 122), (212, 248), "slot 104 x 62 x 36"),
        *[cyl("z", -278 + 11.5*i, 91, 4, 248, 252, "fuse") for i in range(8)]], .30, "accent", note="One fuse for each arm, the lift, the waist and head, and each wheel corner.")
    buy("EL-CHOP", "Slot: precharge and brake chopper", "base", [box((196, 290), (60, 122), (212, 252), "slot 94 x 62 x 40")], .35, "accent", note="Limits inrush when the contactor closes, and clamps the bus at 56 V when the motors brake: they trip at 60 V.")
    buy("EL-RES", "Brake resistor 100 W", "base", [box((195, 290), (-24, 24), (212, 238), "95 x 48 x 26"), *[cut(box((x, x + 4), (-30, 30), (230, 240), "fin gap")) for x in range(200, 286, 10)]], .30, "alu")
    buy("EL-ISO", "Slot: main switch and charge socket", "base", [box((-290, -186), (-122, -60), (212, 262), "slot 104 x 62 x 50"), cyl("x", -91, 238, 14, -304, -290, "knob")], .30, "red")
    buy("EL-IMU", "Slot: IMU", "base", [box((215, 255), (-118, -78), (212, 226), "slot 40 x 40 x 14")], .05, "motor")
    buy("EL-ESTOP", "Emergency stop", "base", [box((-34, 34), (-34, 34), (296, 336), "box 68 x 68 x 40"), cyl("z", 0, 0, 12, 336, 348, "neck"),
        cyl("z", 0, 0, 20, 348, 358, "mushroom D40")], .2, "red", loc=(-270, 0, 0))
    buy("SN-MID360", "Lidar Livox Mid-360", "base", [box((-32.5, 32.5), (-32.5, 32.5), (296, 326), "body 65 x 65"),
        cyl("z", 0, 0, 27, 326, 348, "dome"), cyl("z", 0, 0, 19, 348, 356, "dome cap")], .265, "motor", loc=(270, 0, 0))
