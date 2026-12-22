"""MCP server that lets an AI model drive simulated Kestrel the way it would drive a real one: from camera images and the robot's own readings.
Run: python server.py, or let an MCP client start it."""
import io, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); wire = os.dup(1); os.dup2(2, 1); sys.stdout = os.fdopen(wire, "w", encoding="utf-8", newline="\n")      # the renderer logs to stdout, which must carry only the protocol
import numpy as np
from mcp.server.mcpserver import Image, MCPServer
from PIL import Image as Picture
import env, scene
from body import RANGE, Body
from control import BODY, CAP, MODES, MOTORS, SIDES

PLACES = "; ".join(f"{n}: middle ({f['pos'][0]}, {f['pos'][1]}), top {f['top']} high, {2*f['half'][0]:.2f} deep, {2*f['half'][1]:.2f} wide, work facing {f['heading']} deg" for n, f in scene.SURFACES.items())
app = MCPServer("kestrel", instructions=f"Drive a simulated two-arm mobile robot in a two-room home, from its camera images and its own readings only. Nothing tells you where objects are: look, find them in the image, and measure the pixels you care about. Metres, radians, newtons and seconds. World x points from the start to the dining table, y to its left, z up. Furniture map: {PLACES}. The doorway between the rooms is at x {(scene.ROOMS['store'][1] + scene.ROOMS['dining'][0])/2:.2f}, y {scene.DOOR[0]} to {scene.DOOR[1]}. Stand {scene.STAND:.2f} m short of a surface's near edge to work on it. Call reset first.")
sim = {}


def world():
    if not sim: start("apple_in_bowl", 0)
    return sim["env"], sim["env"].robot, sim["body"]


def start(task, seed):
    if not sim or sim["env"].task != task: sim.clear(); sim["env"] = (env.Home if task in env.CHORES else env.Tabletop)(task)
    sim["env"].reset(seed=seed); sim["body"] = Body(sim["env"], seed)


def report(ok=True, note=""):
    e, k, _ = world(); q = e.d.qpos[k.q]; r = lambda x: np.round(np.asarray(x, float), 3).tolist()
    hands = {h: dict(position=r(k.tcp(h)[0]), pointing=r(-k.tcp(h)[1][:, 2]), opening=round(float(k.gap(h)), 3)) for h in SIDES}
    return dict(ok=bool(ok), note=note, instruction=e.instruction, time=round(e.d.time, 2), base=dict(zip(("x", "y", "heading"), r(k.pose()))), hands=hands, joints=dict(zip(BODY, r(q))), motor_torque=dict(zip(MOTORS, r(k.tau))), mode=k.mode)


@app.tool()
async def reset(task: str = "apple_in_bowl", seed: int = 0) -> dict:
    """Start a new episode. Tasks: tidy, swap or fetch_apple across both rooms, lift_<object> or <object>_in_bowl at the table. The seed fixes the layout."""
    if task not in env.TASKS | env.CHORES: return dict(ok=False, note=f"unknown task; choose from {sorted(env.TASKS | env.CHORES)}")
    start(task, seed); return report()

@app.tool()
async def state() -> dict:
    """Everything the robot measures about itself."""
    return report()

@app.tool()
async def look(camera: str = "head") -> Image:
    """Photo from one of the robot's cameras: head, wrist_L or wrist_R. Turn the head with the joints head_pan (left is positive) and head_tilt (down is positive)."""
    if camera not in RANGE: raise ValueError(f"choose from {list(RANGE)}")
    b = io.BytesIO(); Picture.fromarray(world()[2].look(camera)).save(b, "PNG"); return Image(data=b.getvalue(), format="png")

@app.tool()
async def measure(camera: str, pixels: list[tuple[int, int]]) -> dict:
    """World positions of points in the last photo from a camera, from its depth sensor. Pixels are (across, down) from the top left; null where there is no reading."""
    body = world()[2]
    if camera not in body.photos: return dict(ok=False, note="take a photo with that camera first")
    return dict(ok=True, points=[p if p is None else np.round(p, 3).tolist() for p in body.measure(camera, pixels)])

@app.tool()
async def locate() -> dict:
    """Look left, right and ahead and match depth to the house map, to correct where the base thinks it is. Worth doing after a long drive."""
    ok = world()[2].locate(); return report(ok, "" if ok else "the view did not match the map; position unchanged")

@app.tool()
async def home() -> dict:
    """Return the arms to the ready pose, keeping hold of anything held."""
    world()[2].home(); return report()

@app.tool()
async def drive_to(x: float, y: float, heading: float | None = None) -> dict:
    """Roll the base to a floor position, turning on the way. It goes in a straight line and does not steer round furniture or walls: line up with the doorway first."""
    ok = world()[2].drive_to(x, y, heading); return report(ok, "" if ok else "did not get there; something may be in the way")

@app.tool()
async def drive(forward: float, left: float = 0, turn: float = 0, seconds: float = 1) -> dict:
    """Roll at a set speed (m/s, m/s, rad/s) for up to 10 seconds, then stop."""
    e, k, _ = world(); k.drive((forward, left, turn)); e.run(min(seconds, 10)); k.drive((0, 0, 0)); e.run(.5); return report()

@app.tool()
async def move_joints(targets: dict[str, float], seconds: float = 1) -> dict:
    """Send joints to angles in rad, or lift height in m. Joint names are in state."""
    bad = [n for n in targets if n not in BODY]; e, k, _ = world()
    if bad: return report(False, f"unknown joints {bad}")
    k.joints(targets); e.run(min(seconds, 10)); return report()

@app.tool()
async def move_hand(hand: str, x: float, y: float, z: float, pitch: float = .6, heading: float = 0, speed: float = 1, arc: bool = False) -> dict:
    """Move a fingertip centre in a straight line to a world point. pitch tilts the hand down from level (1.57 points straight down), heading is the world direction it reaches in; the jaws close sideways. speed 0 to 1. arc=true lets the hand swing sideways on the way, for places a straight line cannot reach. Refused, with the reason, if that is out of reach or would hit the mapped furniture or the robot."""
    if hand not in SIDES: return report(False, "hand must be left or right")
    return report(*world()[2].move_hand(hand, (x, y, z), pitch, heading, np.clip(speed, .1, 1), arc))

@app.tool()
async def gripper(hand: str, opening: float, force: float = 40) -> dict:
    """Open or close a hand: opening 0 to 0.09 m, grip force up to 140 N."""
    e, k, _ = world()
    if hand not in SIDES: return report(False, "hand must be left or right")
    k.gripper(hand, opening, force); e.run(.6); return report()

@app.tool()
async def apply_torque(torques: dict[str, float], seconds: float = .5) -> dict:
    """Drive motors directly in N m (N for lift and jaws), clipped to their real limits. Position control resumes afterwards."""
    bad = [n for n in torques if n not in MOTORS]; e, k, _ = world()
    if bad: return report(False, f"unknown motors {bad}; choose from {MOTORS}")
    over = [n for n, v in torques.items() if abs(v) > CAP[MOTORS.index(n)]]; k.torques(torques); e.run(min(seconds, 5)); out = report(True, f"clipped to the motor limit: {over}" if over else ""); k.release(); return out

@app.tool()
async def set_mode(mode: str) -> dict:
    """Speed limits: teach, shared, work or fast. Hands top out at the work speed; fast only speeds up the base and lift."""
    if mode not in MODES: return report(False, f"choose from {list(MODES)}")
    world()[1].set_mode(mode); return report()


if __name__ == "__main__": app.run()
