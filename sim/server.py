"""MCP server that lets an AI model drive simulated Kestrel the way it would drive a real one: from camera images and the robot's own readings.
Run: python server.py, or let an MCP client start it. With --record NAME it also saves the run for film.py."""
import asyncio, functools, io, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); wire = os.dup(1); os.dup2(2, 1); sys.stdout = os.fdopen(wire, "w", encoding="utf-8", newline="\n")      # the renderer logs to stdout, which must carry only the protocol
import mujoco
import numpy as np
from mcp.server.mcpserver import Image, MCPServer
from PIL import Image as Picture
import env, scene
from body import PARTS, RANGE, Body
from control import BODY, CAP, MODES, MOTORS, SIDES
from env import TICK

app = MCPServer("kestrel", instructions=f"Drive a simulated two-arm mobile robot in a two-room home, from its camera images and its own readings only. Nothing tells you where objects are: look, find them in the image, and measure the pixels you care about. The world runs in real time and does not wait for you: a command starts a move and returns at once, moves of different parts run side by side, and a new command for a part replaces its old one. Use wait to see a move through. Metres, radians, newtons and seconds. World x points from the start to the dining table, y to its left, z up. The doorway between the rooms is at x {scene.MID:.2f}, y {scene.DOOR[0]} to {scene.DOOR[1]}. Stand {scene.STAND:.2f} m short of a surface's near edge to work on it. Call reset first: its note lists the furniture.")
TASKS = env.TASKS | env.CHORES | env.KITCHEN
sim = {}
TAPE = sys.argv[sys.argv.index("--record") + 1] if "--record" in sys.argv else None


def tool(f):
    """An MCP tool whose calls go on the tape."""
    @functools.wraps(f)
    async def run(*a, **k):
        out = await f(*a, **k)
        if "calls" in sim: sim["calls"].write(json.dumps([round(world()[0].d.time, 2), f.__name__, k, out if isinstance(out, dict) else {}]) + "\n"); sim["calls"].flush()
        return out
    return app.tool()(run)


def world():
    if not sim: start("apple_in_bowl", 0)
    return sim["env"], sim["env"].robot, sim["body"]


def start(task, seed):
    if not sim or sim["env"].task != task: sim.clear(); sim["env"] = env.make(task)
    sim["env"].reset(seed=seed); sim["body"] = Body(sim["env"], seed)
    if TAPE: json.dump(dict(task=task), open(TAPE + ".json", "w")); sim["frames"], sim["calls"] = open(TAPE + ".qpos", "wb"), open(TAPE + ".jsonl", "w", encoding="utf-8")
    sim["clock"] = asyncio.create_task(clock(sim["env"], sim["body"]))


async def clock(e, body):
    """Keep the world level with the wall clock. After a slow picture or plan it catches up."""
    begun = time.perf_counter() - e.d.time
    while sim.get("body") is body:
        late = time.perf_counter() - begun - e.d.time
        if late > 2: begun += late      # the computer itself stalled
        if late < TICK: await asyncio.sleep(TICK - late); continue
        body.tick(); e.run(TICK); await asyncio.sleep(0)
        if TAPE: s = np.empty(mujoco.mj_stateSize(e.m, env.SHOT)); mujoco.mj_getState(e.m, e.d, s, env.SHOT); sim["frames"].write(np.float32(s).tobytes())


def report(ok=True, note=""):
    e, k, body = world(); q = e.d.qpos[k.q]; r = lambda x: np.round(np.asarray(x, float), 3).tolist(); news, body.news = body.news, []
    hands = {h: dict(position=r(k.tcp(h)[0]), pointing=r(-k.tcp(h)[1][:, 2]), opening=round(float(k.gap(h)), 3)) for h in SIDES}
    return dict(ok=bool(ok), note=note, news=news, moving=list(body.moves), instruction=e.instruction, time=round(e.d.time, 2), base=dict(zip(("x", "y", "heading"), r(k.pose()))), hands=hands, joints=dict(zip(BODY, r(q))), motor_torque=dict(zip(MOTORS, r(k.tau))), mode=k.mode)


def refusal(hand):
    if hand not in SIDES: return "hand must be left or right"
    return "the base or lift is still moving; wait or stop first" if world()[2].busy("base", "trunk") else ""


def begin(name, parts, move): world()[2].start(name, parts, move); return report()


@tool
async def reset(task: str = "apple_in_bowl", seed: int = 0) -> dict:
    """Start a new episode. Tasks: clean_up, or one part of it: clear_table, put_away, wash_up, in the home with a kitchen; tidy, swap or fetch_apple across the home with a store room; lift_<object> or <object>_in_bowl at the table. The seed fixes the layout."""
    if task not in TASKS: return dict(ok=False, note=f"unknown task; choose from {sorted(TASKS)}")
    if sim: sim["clock"].cancel(); sim["body"].stop(); await asyncio.sleep(0)      # let go of the old world before building the next
    start(task, seed); return report(note="Furniture map: " + "; ".join(f"{n}: {t}" for n, t in sim["env"].places.items()))

@tool
async def wait(seconds: float = 10) -> dict:
    """Let time pass until every move is over, but no longer than this. With nothing moving it waits the whole time."""
    e, _, body = world(); end, moving = e.d.time + min(seconds, 60), bool(body.moves or body.news)
    while e.d.time < end and (body.moves or not moving): await asyncio.sleep(TICK/2)
    return report()

@tool
async def stop(parts: list[str] = list(PARTS)) -> dict:
    """Stop moves at once. Name parts to stop only those: left, right, trunk, head, base."""
    if set(parts) - set(PARTS): return report(False, f"choose from {list(PARTS)}")
    world()[2].stop(parts); return report()

@tool
async def state() -> dict:
    """Everything the robot measures about itself, what is moving, and news: how moves ended since the last reply."""
    return report()

@tool
async def look(camera: str = "head") -> Image:
    """Photo from one of the robot's cameras: head, wrist_L or wrist_R. Turn the head with the joints head_pan (left is positive) and head_tilt (down is positive)."""
    if camera not in RANGE: raise ValueError(f"choose from {list(RANGE)}")
    b = io.BytesIO(); await asyncio.to_thread(Picture.fromarray(world()[2].look(camera)).save, b, "PNG"); return Image(data=b.getvalue(), format="png")

@tool
async def measure(camera: str, pixels: list[tuple[int, int]]) -> dict:
    """World positions of points in the last photo from a camera, from its depth sensor. Pixels are (across, down) from the top left; null where there is no reading."""
    body = world()[2]
    if camera not in body.photos: return dict(ok=False, note="take a photo with that camera first")
    return dict(ok=True, points=[p if p is None else np.round(p, 3).tolist() for p in body.measure(camera, pixels)])

@tool
async def locate() -> dict:
    """Look left, right and ahead and match depth to the house map, to correct where the base thinks it is. Worth doing after a long drive, with the base standing still."""
    body = world()[2]
    if body.busy("base"): return report(False, "the base is moving; wait or stop first")
    return begin("locate", ("head",), body.locate())

@tool
async def home() -> dict:
    """Return the arms to the ready pose, keeping hold of anything held."""
    return begin("home", ("left", "right", "trunk", "head"), world()[2].home())

@tool
async def drive_to(x: float, y: float, heading: float | None = None) -> dict:
    """Roll the base to a floor position, turning on the way. It goes in a straight line. The way is checked against the house map, not against chairs, loose things or anything held."""
    _, k, body = world(); h = k.pose()[2] if heading is None else heading; hit = body.track(x, y, h)
    return report(False, f"on the way {hit}; go by way of another point") if hit else begin("drive_to", ("base",), body.drive_to(x, y, h))

@tool
async def drive(forward: float, left: float = 0, turn: float = 0, seconds: float = 1) -> dict:
    """Roll at a set speed (m/s, m/s, rad/s) for up to 10 seconds, then stop."""
    return begin("drive", ("base",), world()[2].roll((forward, left, turn), min(seconds, 10)))

@tool
async def move_joints(targets: dict[str, float], speed: float = 1) -> dict:
    """Send joints to angles in rad, or lift height in m, at a share of full speed. Joint names are in state."""
    bad = [n for n in targets if n not in BODY]; _, k, body = world()
    if bad: return report(False, f"unknown joints {bad}")
    parts = tuple(p for p, js in PARTS.items() if {BODY[j] for j in js} & set(targets)); body.stop(parts); return begin(f"move_joints {' '.join(targets)}", parts, body.go(k.within(targets), speed=speed))

@tool
async def move_hand(hand: str, x: float, y: float, z: float, pitch: float = .6, heading: float = 0, roll: float = 0, speed: float = 1, arc: bool = False) -> dict:
    """Move a fingertip centre in a straight line to a world point. pitch tilts the hand down from level (1.57 points straight down), heading is the world direction it reaches in. The jaws close sideways; roll 1.57 turns them to close up and down. speed 0 to 1. arc=true lets the hand swing sideways on the way, for places a straight line cannot reach. Refused, with the reason, if that is out of reach or would hit the mapped furniture or the robot. The arm stops by itself when it meets something."""
    if why := refusal(hand): return report(False, why)
    body = world()[2]; body.stop((hand,)); stops, why = body.reach(hand, (x, y, z), pitch, heading, roll, arc)
    return report(False, why) if stops is None else begin(f"move_hand {hand}", (hand,), body.go(*stops, speed=speed))

@tool
async def swing_hand(hand: str, x: float, y: float, angle: float, speed: float = .4) -> dict:
    """Carry a hand round an upright axis at x, y by an angle in rad, positive anticlockwise seen from above: for opening or shutting a door by its handle, with the axis on its hinge. If only part of the turn is possible from here it does that part and says so."""
    if why := refusal(hand): return report(False, why)
    body = world()[2]; body.stop((hand,)); stops, why = body.swing(hand, x, y, angle)
    return (begin(f"swing_hand {hand}", (hand,), body.go(*stops, speed=speed)) if stops else report(False)) | dict(note=why)

@tool
async def gripper(hand: str, opening: float, force: float = 40) -> dict:
    """Open or close a hand: opening 0 to 0.09 m, grip force up to 140 N."""
    if hand not in SIDES: return report(False, "hand must be left or right")
    return begin(f"gripper {hand}", (f"{hand} fingers",), world()[2].grip(hand, opening, force))

@tool
async def apply_torque(torques: dict[str, float], seconds: float = .5) -> dict:
    """Drive motors directly in N m (N for lift and jaws), clipped to their real limits. Position control resumes afterwards."""
    bad = [n for n in torques if n not in MOTORS]; body = world()[2]
    if bad: return report(False, f"unknown motors {bad}; choose from {MOTORS}")
    over = [n for n, v in torques.items() if abs(v) > CAP[MOTORS.index(n)]]; return begin("apply_torque", tuple(PARTS), body.push(torques, min(seconds, 5))) | dict(note=f"clipped to the motor limit: {over}" if over else "")

@tool
async def set_mode(mode: str) -> dict:
    """Speed limits: teach, shared, work or fast. Hands top out at the work speed; fast only speeds up the base and lift."""
    if mode not in MODES: return report(False, f"choose from {list(MODES)}")
    world()[1].set_mode(mode); return report()


if __name__ == "__main__": app.run()
