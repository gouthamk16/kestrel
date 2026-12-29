"""Design dossier: prose plus tables generated from the same data as the model."""
import csv, html, json, os, re, subprocess
import numpy as np
from pypdf import PdfReader, PdfWriter
import build as b, robot as rb, fasteners, kinematics as k, performance as pf
from sheets_parts import MAT

A = lambda f: json.load(open(f"../analysis/{f}.json"))
E = html.escape


def table(head, rows, cls=""):
    td = lambda c: f"<td>{c}</td>"
    return f'<table class="{cls}"><thead><tr>{"".join(f"<th>{h}</th>" for h in head)}</tr></thead><tbody>' + "".join(f"<tr>{''.join(td(c) for c in r)}</tr>" for r in rows) + "</tbody></table>"


def ref(*n): return "<sup>" + ",".join(f'<a href="#r{i}">{i}</a>' for i in n) + "</sup>"


REFS = [("Astribot S1 technical report", "https://arxiv.org/html/2507.17141v1"), ("AthenaZero, RAI Institute", "https://arxiv.org/html/2609.19194v1"), ("ARMADA", "https://ar5iv.labs.arxiv.org/html/2502.16908"),
    ("Galaxea A1 hardware guide", "https://userguide-galaxea.github.io/Product_User_Guide/Guide/A1/Hardware_Guide"), ("Rainbow RB-Y1 documentation (read through search results only)", "https://rainbowrobotics.github.io/rby1-dev/docs/introduction"),
    ("Mobile ALOHA", "https://arxiv.org/html/2401.02117v1"), ("TidyBot++", "https://arxiv.org/html/2412.10447v1"), ("TIAGo Pro datasheet", "https://pal-robotics.com/datasheet/tiago-pro/"), ("Franka FR3 specifications", "https://frankarobotics.github.io/docs/robot_specifications.html"),
    ("ABB YuMi IRB 14000 datasheet", "https://library.e.abb.com/public/ac2e1166cbf04ed192493bad15b6bca3/IRB%2014000_YuMi_DualArm-datasheet_digital_20210331.pdf"), ("RobStride product information (ratings, envelopes, CAN protocol, STEP files)", "https://github.com/RobStride/Product_Information"),
    ("SDP/SI synchronous belt data 17611-T", "https://fab.cba.mit.edu/classes/865.21/topics/mechanical_design/reference/BeltTensileProperties.pdf"), ("Kim, LIMS low-inertia arm, IEEE T-RO 33(6):1358-1374, 2017", None), ("Blue: quasi-direct-drive arm", "https://arxiv.org/abs/1904.03815"),
    ("MIT Cheetah proprioceptive actuators, IEEE T-RO 33(3):509-522, 2017", "https://dspace.mit.edu/handle/1721.1/119863"), ("Holmberg and Khatib, powered casters, IJRR 19(11):1066-1074, 2000", "https://doi.org/10.1177/02783640022067977"), ("Shimizu et al., closed-form IK for 7-DoF arms, IEEE T-RO 24(5):1131-1142, 2008", None),
    ("ACT / ALOHA", "https://arxiv.org/abs/2304.13705"), ("Diffusion Policy", "https://arxiv.org/abs/2303.04137"), ("UMI", "https://arxiv.org/abs/2402.10329"), ("pi0", "https://arxiv.org/abs/2410.24164"), ("Variable impedance action space", "https://arxiv.org/abs/1906.08880"),
    ("Code as Policies", "https://arxiv.org/abs/2209.07753"), ("SayCan", "https://arxiv.org/abs/2204.01691"), ("Contact limits, ISO/TS 15066 and ISO 10218-2:2025", "https://arxiv.org/abs/2601.19462"), ("MGN15H load ratings (distributor listing)", "https://www.lily-bearing.com/products/mgn15h1r390z0c/"),
    ("RobStride STEP files for RS02, RS03, RS04, RS05 and RS06 (dated October and November 2026; copies in vendor/robstride)", "https://github.com/RobStride/Product_Information/tree/HEAD/Product%20Literature/CAN2.0"), ("Dual-arm design optimisation", "https://arxiv.org/abs/2507.21896")]


def numbers():
    sw = {n: A(f"perf_swing_ground_{f}")[k]["v_peak"] for n, f, k in (("burst", "nominal", "nominal"), ("t20", "torque_-20", "torque_-20%"), ("t40", "torque_-40", "torque_-40%"), ("rotor", "rotor_x1.5", "rotor_x1.5"), ("work", "work", "work"), ("work20", "work_-20", "work_-20%"), ("both", "both_bad", "both_bad"))}
    s, y, st = A("perf_static"), A("perf_system"), {(r["sweep"], r["droop"]): r["both"] for r in A("shoulder_study")}
    # torso stiffness: both arms straight out with 3 kg each, 120 x 80 x 4 tube bending about its weak axis
    arm = sum(l[0] for f, l in s["links"].items() if f.endswith("_L")); M = 2*(s["statics"]["3.0"][0] + (arm + 3)*9.81*(.11 + .07)); I = (120*80**3 - 112*72**3)/12; L = 850; slope = M*1e3*L/(69e3*I)
    return dict(sw=sw, s=s, y=y, st=st, M=M, arm=arm, bend=slope*L/2, sag=slope*940, stress=M*1e3*40/I, block=M/.14/2)


def bom():
    mesh = b.build(); n = {}; rows = []
    for i in b.instances(): n[i[0].id] = n.get(i[0].id, 0) + 1
    v = lambda t: ", ".join(f"{x:g}" for x in np.round(t, 3))
    for p in [p for p in rb.P if p.mat != "CABLE"]: rows.append([p.id, p.name, n[p.id], MAT[p.mat], p.make, f"{mesh[p.id]['mass']*1000:.0f}", " x ".join(f"{x:.1f}" for x in mesh[p.id]["meta"]["size"]), [(l[0], v(l[1]), v(l[2]), "mirror Y" if len(l) > 3 else "") for l in [(p.link, p.loc, p.rot), *p.more]]])
    os.makedirs("../reference", exist_ok=True)
    with open("../reference/parts.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f); w.writerow("part name qty_per_robot material process mass_g size_mm parent_frame location_mm rotation_xyz_deg flag".split())
        for r in rows: w.writerows([*r[:7], *pl] for pl in r[7])
    return rows


def content():
    N = numbers(); sw, s, y = N["sw"], N["s"], N["y"]; B = bom(); mv = A("perf_moves_ground"); ld = A("perf_load"); tip = [v["tip_accel"] for v in A("perf_base").values()]; H = []; add = H.append; S = s["statics"]; f1 = lambda x: f"{x:.1f}"
    mass = y["mass"]; reach = lambda kg: f"{ld[str(kg)]['reach']:.2f}"
    add(f'''<h1>KESTREL</h1><p class="lead">A fast two-arm robot on a holonomic wheeled base. Design dossier, drawings and reference model for building it in Blender, and later in metal.</p>
<img src="../reference/preview.png" style="width:62%;display:block;margin:auto">
<div class="note"><b>Status.</b> This is a design on paper. No part has been made or tested. Every KESTREL performance number here is calculated from the modelled geometry and the makers' published motor ratings. The words <i>goal</i>, <i>calculated</i>, <i>published</i> and <i>measured</i> are used strictly.</div>
<h2>1. The robot in one table</h2>''')
    add(table(["Item", "Value", "Basis"], [
        ["Degrees of freedom", "23: two 7-joint arms, two grippers, lift, waist, head pan and tilt, base x, y and yaw", "design"], ["Actuators", "28: 5 RS04, 2 RS03, 7 RS06, 10 RS02, 4 RS05, all RobStride, 48 V, CAN", "design"],
        ["Size", "660 x 660 mm base, 1418 mm to the column cap, camera up to 1537 mm", "design"], ["Mass", f"{mass:.1f} kg without screws and connectors. Allow about 90 kg", "calculated"],
        ["Arm reach, shoulder to tool centre", "760 mm (310 upper arm, 280 forearm, 170 hand)", "design"], ["Shoulder height", "720 to 1240 mm (520 mm lift)", "design"],
        ["Peak hand speed, empty", f"{sw['burst']:.1f} m/s in a short burst; {sw['work']:.1f} m/s inside the belt maker's working tension", "calculated"], ["Continuous payload per arm", f"1.5 kg at {reach(1.5)} m, 3 kg at {reach(3)} m, 5 kg at {reach(5)} m from the shoulder", "calculated"],
        ["Base speed", f"3.0 m/s ({y['base']['noload_mps']:.2f} m/s at motor no-load)", "goal"], ["Gripper", "0 to 90 mm, 90 N per jaw continuous, 140 N capped, closes in about 0.13 s", "calculated"],
        ["Battery", f"48 V 30 Ah; {y['runtime_h']['350 W']} h at an assumed 350 W average", "calculated"]]))
    add('''<h2>2. What is in the folder</h2><ul>
<li><code>drawings/KESTREL-assembly.pdf</code>: 17 A3 sheets. General arrangement from six sides, joint frames, exploded views, sections, joint limits, reach and wiring.</li>
<li><code>drawings/KESTREL-parts.pdf</code>: ''' + str(sum(p.ops[0].kind != "tube" for p in rb.P)) + ''' A3 sheets, one for every part. Six views, three isometrics, a section, coordinates and a numbered build table.</li>
<li><code>reference/KESTREL.glb</code>: jointed 3D reference for Blender. <code>reference/stl/</code> holds each part in millimetres, <code>reference/parts.csv</code> the parts and placements, and <code>reference/kestrel.urdf</code> a simulation model with masses, inertias and limits.</li>
<li><code>control/kestrel_control.json</code>: observation, action, limits, modes and language-model tools in machine-readable form.</li>
<li><code>analysis/</code> holds the raw results behind each number, <code>source/</code> the scripts that make all of it, and <code>vendor/robstride/</code> the maker's CAD files for the five motors.</li></ul>''')
    add('<h2>3. How it compares</h2>')
    add(table(["Robot", "Arms", "Hand speed", "Payload per arm", "Base speed", "Kind of number"], [
        ["<b>KESTREL</b>", "2 x 7", f"<b>{sw['burst']:.1f} m/s burst, {sw['work']:.1f} working</b>", f"1.5 kg full reach, 3 kg at {reach(3)} m", "3.0 m/s", "calculated; base is a goal"],
        ["Astribot S1" + ref(1), "2 x 7", "at least 10 m/s", "5 kg at horizontal reach", "2.0 m/s", "published"], ["AthenaZero" + ref(2), "2, fixed base", "threw a ball at 30.8 m/s", "weak at long holds", "none", "measured"],
        ["ARMADA" + ref(3), "2 x 6", "6.16 m/s", "2.5 kg", "none", "measured"], ["Galaxea A1" + ref(4), "1 x 6", "10 m/s", "2 kg rated, 5 kg max", "none", "published"], ["RB-Y1" + ref(5), "2 x 7", "not found", "3 kg", "1.5 m/s", "published"],
        ["TIAGo Pro" + ref(8), "2 x 7", "not found", "3 kg", "1.5 m/s", "published"], ["Mobile ALOHA" + ref(6), "2 x 6", "not found", "0.75 kg", "1.6 m/s", "published"], ["TidyBot++" + ref(7), "1", "not relevant", "", "1.0 m/s, holonomic", "published"],
        ["Franka FR3" + ref(9), "1 x 7", "2 m/s", "3 kg", "none", "published"], ["ABB YuMi" + ref(10), "2 x 7", "1.5 m/s", "0.5 kg", "none", "published"]]))
    add(f'''<p><b>Is it the fastest?</b> No. AthenaZero is far quicker, but it is bolted down and runs from an external supply. Against mobile two-arm robots, KESTREL's calculated hand speed is level with Astribot's published figure, and its base goal is 50% higher. Astribot carries more at full reach. With motor torque 20% below the data sheet, KESTREL's burst falls to {sw['t20']:.1f} m/s; with 40% less it falls to {sw['t40']:.1f} m/s. A claim of beating Astribot needs a test.</p>
<p><b>What is new here</b> is the combination: catalogue quasi-direct-drive motors with their mass pulled towards the shoulder, a spherical shoulder with a simple closed-form inverse solution, a truly holonomic 3 m/s base with a tipping limit in the controller, and one action format shared by learned policies and language-model tools.</p>''')
    add('<h2>4. Why it is built this way</h2>')
    add(table(["Choice", "Reason", "Cost"], [
        ["7 joints per arm, all shoulder axes through one point, J6 and J7 through another", "The elbow can move while the hand stays still, and the inverse solution is closed form" + ref(17) + ". The study script solved 300 of 300 random poses to 7e-13", "Two motors sit out at the shoulder"],
        ["Quasi-direct-drive motors, 9:1 or less inside the motor", "Low friction and reflected inertia, so motor current is a usable force signal and contact is gentle" + ref(14, 15), "Low holding torque: heavy loads far out are not continuous"],
        ["Elbow and wrist-pitch motors moved inboard, driven by belts", f"Mass far from the shoulder costs speed" + ref(2, 13) + f". Inertia about J1 with the arm straight is {s['inertia_j1_extended']:.2f} kg m<sup>2</sup>, and {s['moving_mass_after_shoulder']:.2f} kg moves beyond the shoulder", "Belt tension sets the elbow limit; two belts to tension"],
        ["Shoulders swept 20 deg forward", f"Raises the two-hand work score from {N['st'][0, 0]:.2f} to {N['st'][20, 0]:.2f}. The best case tried, 30 deg sweep and 30 deg droop, gave {N['st'][30, 30]:.2f} but needs a bulkier beam" + ref(28), "Less reach directly behind"],
        ["520 mm lift and a waist, no hip pitch", "Covers floor level to 2 m with two simple joints. Springs carry 200 N, so the lift motor works little", "No leaning forward over a table"],
        ["Four powered casters", "Instant sideways motion helps learned policies: TidyBot++ got 9 of 10 against 4 of 10 for differential drive on one task" + ref(7, 16), "Eight motors and four slip rings"],
        ["Rack-and-pinion parallel gripper", "One motor, wide stroke, fast, simple for policies to command", "No in-hand manipulation"],
        ["One motor maker, five sizes", "One protocol, one spare-parts set, one torque mode", "A single supplier to depend on"]]))
    add('<img src="../drawings/assembly/A03.png"><h2>5. Motors and torque, joint by joint</h2><p>Torque is at the joint, after belts. Ratings are the maker\'s' + ref(11) + '. "Hold" is the worst static case with the arm straight out.</p>')
    J = ["J1 shoulder pitch", "J2 shoulder roll", "J3 upper-arm yaw", "J4 elbow", "J5 forearm roll", "J6 wrist pitch", "J7 wrist yaw"]; lim = [f"{x:.0f} to {z:.0f}" for x, z in np.degrees(k.LIMITS)]; work = pf.limit("work"); rng = {j: f"{x} to {z}" for j, (x, z) in rb.RANGE.items()}; mot = lambda m: pf.MOTOR[m][:2]
    dr = ("RS04 direct", "RS04 direct", "RS03 direct", "RS06, belt 24T:48T", "RS02 direct", "RS02, belt 32T:32T", "RS02 direct")
    add(table(["Joint (each arm)", "Drive", "Rated Nm", "Motor peak Nm", "Working cap Nm", "Hold 0 kg", "Hold 3 kg", "Hold 5 kg", "No-load rad/s", "Range deg"], [[J[i], dr[i], f1(s["rated"][i]), f1(s["peak"][i]), f1(work[i]), f1(S["0.0"][i]), f1(S["3.0"][i]), f1(S["5.0"][i]), f1(s["noload"][i]), lim[i]] for i in range(7)]))
    add(table(["Other axis", "Drive", "Rated Nm", "Peak Nm", "At the output", "Range"], [
        ["Waist", "RS04 direct, RB12016 bearing", *mot("RS04"), "20.9 rad/s no-load; no gravity load", rng["waist"] + " deg"], ["Lift", "RS06, 24T 5 mm belt, 38.2 mm pitch dia.", *mot("RS06"), f"hold {y['lift']['hold_Nm']:.2f} Nm empty, {y['lift']['hold_6kg_Nm']:.2f} Nm with 6 kg; cap 8.0 Nm (420 N belt); {y['lift']['noload_mps']} m/s no-load", rng["lift"] + " mm"],
        ["Head pan, head tilt", "RS05 direct, one each", *mot("RS05"), "50 rad/s no-load", f"{rng['head_pan']}; {rng['head_tilt']} deg"], ["Gripper, each", "RS05, 20T module-1 pinion, two racks", *mot("RS05"), f"{y['jaw']['cont_N']:.0f} N per jaw continuous, {y['jaw']['cap_N']} N at the {y['jaw']['cap_Nm']} Nm cap", rng["jaw"] + " mm per jaw"],
        ["Wheel drive, 4", "RS06 direct, 150 mm wheel", *mot("RS06"), f"{y['base']['force_N_at_3mps']:.0f} N total at 3 m/s", "continuous"], ["Wheel steer, 4", "RS02 through a 1:1 belt, RB5013 bearing", *mot("RS02"), f"needs {y['base']['steer_peak_reverse']:.0f} rad/s on a full reversal, capped at 25 by the slip ring, has {y['base']['steer_noload']:.0f}", "continuous"]]))
    add(f'''<p><b>Read this before quoting a payload.</b> 3 kg at full reach needs {S["3.0"][0]:.0f} Nm at J1 against 35 Nm rated, so it is a short-term load only. Sheet A16 has the full curve. The RS04 rating itself needs a 345 mm aluminium heat sink; with a smaller one the maker gives 35 Nm, the figure used here.</p>
<p><b>Belts set the elbow and wrist.</b> The belt data gives 712 N of working tension per inch of 5 mm belt{ref(12)}. That is 26.8 Nm at J4 (25 mm belt) and 10.7 Nm at J6 (15 mm). The burst case uses 40 Nm at J4, 1.5 times the working tension and about one ninth of breaking. It is for a test rig until proven. The table is for GT2; GT3 of the same pitch is assumed to match.</p>''')
    add('<h2>6. Speed and motion results</h2><p>All calculated, empty hand unless noted. The arm starts and stops inside its joint limits, and the base must not tip.</p>')
    add(table(["Case", "Peak hand speed m/s"], [["Burst, data-sheet torque", f1(sw["burst"])], ["Burst, torque 20% low", f1(sw["t20"])], ["Burst, torque 40% low", f1(sw["t40"])], ["Burst, rotor inertia 1.5 times the assumed value", f1(sw["rotor"])], ["Burst, torque 20% low and rotor 1.5 times", f1(sw["both"])], ["Belts inside working tension", f1(sw["work"])], ["Belts inside working tension, torque 20% low", f1(sw["work20"])]]))
    add('<p>The search that finds each swing repeats to about 0.4 m/s, so small differences between rows mean nothing. That is why more rotor inertia can appear faster. The speed is reached for a few hundredths of a second, not held.</p>')
    names = ("reach forward", "table to shelf", "side to side"); add(table(["Repeated move, belts in working limits", "Path m", "0 kg", "1 kg", "3 kg"], [[n, mv[f"{n} | 0 kg"]["path_m"], *(f"{mv[f'{n} | {k} kg']['time_s']:.2f} s, {mv[f'{n} | {k} kg']['peak_mps']:.1f} m/s, duty {mv[f'{n} | {k} kg']['duty']:.0%}" for k in (0, 1, 3))] for n in names]))
    add(f'''<p>Duty is the share of time the move can repeat before a motor passes its rated torque.</p>
<p><b>Tipping.</b> The most the base may accelerate before a wheel lifts, in the ready pose, is {tip[0]:.1f}, {tip[1]:.1f} and {tip[2]:.1f} m/s<sup>2</sup> at lift 0, 260 and 520 mm. The controller limit is 65% of that. At 3 m/s and {.65*tip[0]:.1f} m/s<sup>2</sup> the base needs about {9/2/(.65*tip[0]):.0f} m to stop, so slow down before raising the lift or reaching out.</p>
<p><b>Column stiffness.</b> With both arms straight out and 3 kg in each hand the column carries {N["M"]:.0f} Nm. Simple beam bending gives {N["bend"]:.1f} mm at the shoulder and about {N["sag"]:.1f} mm of droop at the hands, at {N["stress"]:.0f} MPa. Each lift block then sees about {N["block"]:.0f} N, against a listed static rating of 9.11 kN{ref(26)}. Joints, bearings and belts will add more flex. No finite-element analysis has been done.</p>
<img src="../drawings/assembly/A16.png">''')
    add('''<h2>7. Building it in Blender</h2><ol>
<li>Set units to Metric, scale 0.001, length in millimetres. Then 1 Blender unit is 1 mm and every number on the sheets can be typed directly. X is forward, Y is the robot's left, Z is up.</li>
<li>Import <code>KESTREL.glb</code> into its own collection as a locked overlay. It is in metres, so scale its top object, <code>JOINT_base</code>, by 1000 in this scene.</li>
<li>Build each part around the world origin, in the order of its build table. ADD steps join, CUT steps are booleans. The red numbers on the views match the table rows. "Hull of circles" means: draw the circles, wrap one convex outline around them, extrude.</li>
<li>Leave the part's origin at (0, 0, 0). The placement lines on the sheet, and in <code>parts.csv</code>, then put it in its parent frame.</li>
<li>Make one empty per frame from sheet A03 and parent them as listed. Rotate or slide only the axis shown, and add Limit Rotation or Limit Location constraints with the ranges given.</li>
<li>Build the left arm only. For the right arm, mirror the finished meshes across Y, negate the Y of each frame origin and flip the rotation axes as sheet A03 describes.</li>
<li>Set the two jaws as one control: jaw B follows jaw A. For the belts, use a curve with a tooth on an array; the pitch lines are on the pulley sheets.</li>
<li>Add what the reference leaves out (section 12): screws from the schedule below, 0.3 mm edge breaks, 3 mm inside corners, cables, connectors and the brake.</li>
<li>Check with the ready pose: J1 20, J2 10, J4 95, J6 -25 deg, lift 260 mm. It must match sheet A01.</li></ol>
<p>Suggested order: base plate, one caster, copy to four, waist, column and lift, shoulder beam, left arm from shoulder to gripper, mirror, head, electronics, covers.</p><img src="../drawings/assembly/A01.png"><img src="../drawings/assembly/A05.png">''')
    add('''<h2>8. Assembly order for real hardware</h2><ol>
<li><b>Wheel modules, four times.</b> Bolt the four shelves to plate BS-01 first, because the belt guards sit over their corners. Press RB5013 onto stem CM-02 up to its shoulder, push both up into housing CM-03 until the bearing meets the lip, and add spacer CM-07. Fit pulley CM-08 on top: its hub clamps the bearing. Bolt the housing to the deck from above, with guard posts CM-14 in place of three of its nine bolts. Screw pulley CM-09 to the RS02, stand the motor in foot CM-04 and fix it from under the deck with six M3 x 35 screws in the slots. Put the belt on, slide the motor out to tension it, then tighten. Bolt crown CM-01 up into the stem before the wheel covers its screws. Bolt the RS06 to cheek CM-10, then rim, tyre and stub axle CM-12 to the RS06, and the cheek up into the crown. Close the fork with cheek CM-11 and its 6902 bearing. Feed the drive leads up the stem, fit the slip ring in guard CM-13, and close the guard.</li>
<li><b>Chassis.</b> Bolt the waist RS04 to the floor of housing TS-02 from below, with its cable stub in the slot, then bolt the housing to plate BS-01. Bolt the bumper under the shelves. Hang the battery in cradle BS-02 last, from below. Everything on the shelves stays in reach.</li>
<li><b>Waist.</b> Put ring TS-13 over the journal of TS-01, press on RB12016, and clamp it with ring TS-14 from below. Lower the turntable into TS-02 and bolt it to the RS04 through the centre recess. Tighten TS-13 through the single access hole, turning the waist 45 deg per screw.</li>
<li><b>Column.</b> Bolt foot TS-03 to the turntable, slide in TS-04 with four spacer tubes, and fit the cross bolts. Screw the drive pulley to the lift motor before the bracket goes on the column, because the column hides those screws. Then mount rails, motor, cap, idler and springs. <b>Pin the carriage before connecting the springs</b>: they pull up with 200 N.</li>
<li><b>Carriage.</b> Screw TS-05 to the four rail blocks first; the shoulder beam covers those screws. Then fit beam SH-01, belt clamp and neck.</li>
<li><b>Shoulders.</b> J1 motors go onto the beam from outside, with screws from inside through the windows. Then SH-02 and the J2 motor. Bolt the J3 motor to SH-03 on the bench, because the J2 motor hides those screws, and fit SH-03 last.</li>
<li><b>Upper arm.</b> Screw UA-01 to the J3 output before fitting the elbow motor, which hides the screws. Build the elbow hub with its bearings and pulley between UA-02 and UA-03, fit the belt, tension it, then the guard.</li>
<li><b>Forearm and wrist.</b> Same order: FA-02 to the J5 output, motor and pulley shaft, wrist cradle, belt plate, belt, guard.</li>
<li><b>Gripper.</b> Screw posts GR-02 into WR-02 by hand with thread lock. Fit the motor, then flange GR-09 with six M4 x 8 countersunk screws, then pinion GR-03 on its three dowels and three M3 screws, then the palm plate, then the rails, which hide the post screws. Fit racks to carriers before the fingers.</li>
<li><b>Electronics, head, covers.</b> Test every motor on the bench at low current before it goes in.</li></ol>''')
    add('<h3>Belt tension, fits and tolerances</h3>')
    add(table(["Feature", "Fit or tolerance"], [["Bearing outer seats (D24, D32, D37, D80, D150)", "H7 housing"], ["Bearing journals (D15, D20, D25, D50, D120)", "h6 shaft"], ["Pulley and trunnion bores (D20, D25)", "H7"], ["Idler shaft D8", "h6, press 4 mm into the column, H7 in the cap"], ["Elbow and wrist centre distance", "121.0 and 120.0 mm nominal. Slot the motor screw holes along the arm to tension the belt, 1.5 mm at the elbow and 1 mm at the wrist, where the motor's end cover leaves no more room; the slots are not drawn"], ["Two side plates of one arm link", "machine bearing bores as a pair, aligned within 0.03"], ["Column front face, rail seats", "flat within 0.1 over the length, rails parallel within 0.02"], ["Everything else", "ISO 2768-mK, edges broken 0.3"]]))
    add('<h2>9. Screw schedule</h2><p>Quantities are for the whole robot. "Grip" is the material under the head. Use class 12.9 socket screws at motor outputs and 8.8 or better elsewhere, with medium thread lock. Screws into motors are sized from the thread depths in the maker\'s STEP files. Do not use longer ones.</p>')
    add(table(["Part", "Joint", "Into", "Size", "Qty", "Grip mm", "Length mm"], [[p, E(l), m, M, q, g, L] for p, l, m, M, q, g, L in fasteners.schedule()], "small"))
    add('<p>Also needed: M3 rail screws every 20 mm (gripper) and 40 mm (lift), M5 screws clamping the spring strips, and mounting holes for the computer, lidar, stop button and boards. Mark those from the bought items.</p>')
    c = json.load(open("../control/kestrel_control.json")); mo = c["modes"]
    add(f'''<h2>10. Control for policies and language models</h2><img src="../drawings/assembly/A17.png">
<p><b>Three layers.</b> A language model picks a skill. A learned policy, or a planner, turns the skill into hand and base targets 10 to 50 times a second. The real-time controller turns those into motor commands at 500 Hz and enforces every limit. Nothing above the controller can command torque or raise the speed mode.</p>
<p><b>Policy action, 29 numbers.</b> Per hand: position (3), rotation as two matrix columns (6), jaw opening (1), stiffness (1). Then base velocity (3), lift, waist and head (4). Hand targets are in the carriage frame, so the same action works at any lift height and while driving. Astribot reports 18 of 20 successes with hand-space actions against 5 of 20 with joint-space on one whole-body task{ref(1)}. Actions arrive in chunks, as in ACT, Diffusion Policy and pi0{ref(18, 19, 21)}. The hand-frame format also fits UMI-style handheld data{ref(20)}. Stiffness is part of the action because it helped contact tasks in earlier work{ref(22)}. A 23-number joint format is there for leader-arm teleoperation.</p>
<p><b>Language-model tools.</b> Eight: {", ".join("<code>" + t["name"] + "</code>" for t in c["llm_tools"])}. Each returns a short reason on failure, such as "out of reach by 0.12 m, drive closer", so the model can correct itself. This follows the skill-calling pattern of SayCan and Code as Policies{ref(23, 24)}.</p>
<p><b>Speed modes.</b> These are proposed starting limits, not certified values.</p>''')
    add(table(["Mode", "Hand m/s", "Base m/s", "Lift m/s", "Use"], [[k, v["tcp_mps"], v["base_mps"], v["lift_mps"], v["who"]] for k, v in mo.items() if k != "rule"]))
    touched = [p.id for p in rb.P if p.make != "buy" and any(re.search(r"RS0\d (body mount|output flange)", o.label) for o in p.ops)]; touched = ", ".join(touched[:-1]) + " and " + touched[-1]
    add(f'''<h2>11. Safety and open risks</h2><ul>
<li><b>Arms fall when power is lost.</b> No holding brake was found in any RobStride page read. Stopping power safely means a controlled slow stop first and power removal second, with the arms lowered. If your use cannot allow a drop, J1, J2 and J4 need brakes, which adds mass and is not in this design.</li>
<li><b>The lift needs a brake.</b> Add a spring-applied, power-off brake of at least 5 Nm on the lift drive shaft. It is required and wired for, but not modelled. Springs hold only 200 N of the {y["lift"]["carried_kg"]:.1f} kg carried.</li>
<li><b>Not a collaborative robot.</b> Contact force and pressure limits for people{ref(25)} depend on tests with the finished machine. Start in <i>shared</i> mode, behind a fence for anything faster.</li>
<li><b>Motor interfaces come from CAD, not from a motor in hand.</b> Bolt circles, thread depths, pins and seats were read from RobStride's STEP files{ref(27)}. Measure one motor of each type before cutting {touched}. Two details need care: the output threads are only 3.5 mm deep on RS04 and 3.6 mm on RS05, so the dowel pins must carry the shock loads, and the rear screws reach the motor through 13 to 17 mm posts.</li>
<li><b>Hanging arms hit the base below 360 mm of lift.</b> Bend the elbows first. The stow pose (J1 -35, J2 5, J4 118) is clear at every height.</li>
<li><b>Cutting power does not stop the base.</b> The wheel motors have no brakes, so at 3 m/s it would roll on. The emergency stop should first ask the controller to brake, which takes about 2 m, and open the contactor a moment later through a delay relay. That relay is not in the design yet, and one stop button at the rear is not enough: add a wireless one.</li>
<li><b>Steering is capped at 25 rad/s</b> by software, because stock 22 mm capsule slip rings are rated for 250 to 300 rpm.</li>
<li><b>Heat.</b> Peak torque duration is not published. The mounting posts touch the motor only around its screws, so they carry little heat away. The rated torques in section 5 assume the maker's heat sink; measure motor temperature before relying on the continuous payloads. The controller must track motor temperature and average torque.</li></ul>''')
    add('''<h2>12. What the 3D reference leaves out</h2><p>Use the drawings and tables above to fill these in.</p>''')
    add(table(["Left out or simplified", "Where the real detail is"], [["All screws, nuts, washers, dowels, spacer tubes", "section 9; holes are modelled"], ["Threads", "holes are drawn at tapping size and labelled with the thread"], ["Edge breaks and inside corner radii", "0.3 mm and 3 mm, sheet notes"], ["Connectors and cable ties", "cable routes and joint loops are modelled; gauges, lengths, fuses and connectors are in reference/harness.csv"], ["Lift brake and end switches", "section 11"], ["Belt teeth; exact tooth form on pulleys", "pitch, tooth count and pitch diameter on sheets; order the real profile"], ["Motor outputs", "drawn as part of the motor body, pins included; in reality the output face and its pins turn with the joint"], ["Exact motor shape", "the maker's STEP files in vendor/robstride; the model keeps the mounting faces, holes, pins, end cover and cable positions"], ["Inside of motors, bearings, rails, cameras, computer, battery", "outside envelope only"], ["Belt tension slots", "fit table, section 8"], ["Curves are faceted (24 to 72 sides)", "radii on the sheets are exact"], ["Spring strips do not change length with the lift", "sheet SP-STRIP"], ["Materials are flat colours", "material per part in the list below"]]))
    add(f'''<h2>13. Assumptions and checks</h2><ul><li>Assumed: rotor inertia, belt efficiency 97%, torque falling in a line to zero at no-load speed with peak limited to 80%, the average power levels, and battery usable share of 85%.</li>
<li>Solids: all {len(rb.P)} parts and cable runs are watertight single bodies, {len(b.instances())} placed copies.</li><li>Fit: solid overlap was tested for all neighbouring pairs in the zero pose. Only {len(A("interference")["overlaps"])} remain, all intended (belts on teeth and the pressed idler shaft).</li>
<li>Screws: each clearance hole was tested for a matching thread and room for the head.</li><li>Motors: the maker's own STEP shapes were placed at all 14 distinct motor positions. Every motor screw lands on a real threaded hole within 0.1 mm, and no point of a real motor lies inside another part{ref(27)}.</li><li>Motion: each joint was swept in 2.5 to 20 unit steps against the rest of the robot, as were combinations of J4 with J5 and J6 with J7. Arm-to-arm contact in general poses was <b>not</b> swept; the controller must check it live.</li>
<li>Dynamics: the fast planar swing was fed back through a separate 3D dynamics routine. The largest torque difference was about 1e-12 Nm.</li><li>3D file: imported into Blender 4.5 without a user scene. Every part landed within 0.001 mm, at rest and with 22 joints moved.</li>
<li>Not verified: strength by finite elements, vibration, repeatability, backlash, heat, noise, cost and supply.</li></ul>
<p><b>First three things to test.</b> One elbow drive on a bench at 27, then 40 Nm. One caster at 3 m/s with 22 kg on it. One arm with an external speed measurement, starting at 1 m/s.</p>''')
    add('<h2>14. Parts and placement</h2><p>Location is in mm and rotation in degrees (XYZ order), in the parent frame. Arm parts list the left arm; quantities include the mirrored right arm. Frames are on sheet A03.</p>')
    add(table(["Part", "Name", "Qty", "Material", "Process", "g each", "Size mm", "Parent: location; rotation"], [[p, E(n), q, m, mk, g, z, "<br>".join(f"{a}: ({l}); ({r}) {x}" for a, l, r, x in pl)] for p, n, q, m, mk, g, z, pl in B], "small"))
    add("<h2>15. References</h2><ol>" + "".join(f'<li id="r{i}">{E(t)}' + (f'. <a href="{E(u)}">{E(u)}</a>' if u else "") + "</li>" for i, (t, u) in enumerate(REFS, 1)) + "</ol>")
    return "\n".join(H)


CSS = """@page{size:A4;margin:16mm 14mm}body{font:10.5pt/1.5 'Segoe UI',Arial,sans-serif;color:#1b2430;max-width:190mm;margin:auto;padding:8mm}h1{font-size:30pt;margin:0}h2{font-size:15pt;margin:9mm 0 2mm;border-bottom:1px solid #9aa7b4;break-after:avoid}h3{font-size:12pt;break-after:avoid}
.lead{font-size:13pt;color:#4a5868}table{border-collapse:collapse;width:100%;margin:3mm 0;font-size:9pt}th{background:#e6ecf2;text-align:left}td,th{border:1px solid #c8d1da;padding:1.2mm 1.8mm;vertical-align:top}tr{break-inside:avoid}thead{display:table-header-group}.small{font-size:7.4pt}.small td,.small th{padding:.7mm 1.1mm}
img{width:100%;margin:3mm 0;break-inside:avoid}.note{background:#fdf3e1;border-left:4px solid #e08e2b;padding:3mm 4mm;margin:4mm 0}a{color:#1f5f99;overflow-wrap:anywhere}code{background:#eef2f5;padding:0 1mm;font-size:.92em}li{margin:1mm 0}"""


if __name__ == "__main__":
    for kind in ("assembly", "parts"):
        w = PdfWriter(); fs = [f"../drawings/assembly/A{i:02d}.pdf" for i in range(1, 18)] if kind == "assembly" else [f"../drawings/parts/{p.id}.pdf" for p in rb.P if p.ops[0].kind != "tube"]
        for f in fs: n = len(w.pages); w.append(PdfReader(f), import_outline=False); w.add_outline_item(os.path.basename(f)[:-4] + ("" if kind == "assembly" else "  " + rb.PARTS[os.path.basename(f)[:-4]].name), n)
        w.write(f"../drawings/KESTREL-{kind}.pdf"); print(kind, len(w.pages))
    os.makedirs("../dossier", exist_ok=True); out = os.path.abspath("../dossier/KESTREL-dossier.html")
    open(out, "w", encoding="utf8").write(f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>KESTREL design dossier</title><style>{CSS}</style></head><body>{content()}</body></html>')
    exe = next(p for p in (os.environ.get("CHROME_BIN", ""), r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe") if os.path.exists(p))
    subprocess.run([exe, "--headless=new", "--no-sandbox", "--disable-gpu", f"--user-data-dir={b.WORK}/chrome", "--no-pdf-header-footer", f"--print-to-pdf={out[:-5]}.pdf", "file:///" + out.replace("\\", "/")], check=True, capture_output=True, timeout=120)
    print("dossier pages", len(PdfReader(out[:-5] + ".pdf").pages))
