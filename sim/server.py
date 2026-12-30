"""MCP server that lets an AI model drive simulated Kestrel the way it would drive a real one: from camera images and the robot's own readings.

Run: python server.py, or let an MCP client start it. With --record NAME it also saves the run for film.py.
"""

import asyncio
import functools
import io
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# The renderer logs to stdout, which must carry only the protocol. So the protocol gets a private
# copy of stdout, and everything else that is printed goes to stderr.
protocol_stream = os.dup(1)
os.dup2(2, 1)
sys.stdout = os.fdopen(protocol_stream, "w", encoding="utf-8", newline="\n")

import mujoco
import numpy as np
from mcp.server.mcpserver import Image, MCPServer
from PIL import Image as Picture

import env
import scene
from body import PARTS, RANGE, Body
from control import BODY_JOINTS, MODES, MOTORS, SIDES, TORQUE_LIMIT
from env import TICK

INSTRUCTIONS = (
    "Drive a simulated two-arm mobile robot in a two-room home, from its camera images and its own "
    "readings only. Nothing tells you where objects are: look, find them in the image, and measure "
    "the pixels you care about. The world runs in real time and does not wait for you: a command "
    "starts a move and returns at once, moves of different parts run side by side, and a new command "
    "for a part replaces its old one. Use wait to see a move through. Metres, radians, newtons and "
    "seconds. World x points from the start to the dining table, y to its left, z up. The doorway "
    f"between the rooms is at x {scene.DOORWAY_X:.2f}, y {scene.DOOR[0]} to {scene.DOOR[1]}. "
    f"Stand {scene.STAND_BACK:.2f} m short of a surface's near edge to work on it. "
    "Call reset first: its note lists the furniture."
)
TASKS = env.TASKS | env.CHORES | env.KITCHEN
MAX_LAG = 2  # s behind the wall clock before the world gives up catching up

app = MCPServer("kestrel", instructions=INSTRUCTIONS)


def _recording_name():
    if "--record" not in sys.argv:
        return None
    return sys.argv[sys.argv.index("--record") + 1]


class Tape:
    """A recording for film.py: the task, the simulator's state at every tick, and every tool call."""

    def __init__(self, name, task):
        with open(name + ".json", "w") as file:
            json.dump(dict(task=task), file)
        self.frames = open(name + ".qpos", "wb")
        self.calls = open(name + ".jsonl", "w", encoding="utf-8")

    def write_frame(self, model, data):
        state = np.empty(mujoco.mj_stateSize(model, env.RECORDED_STATE))
        mujoco.mj_getState(model, data, state, env.RECORDED_STATE)
        self.frames.write(np.float32(state).tobytes())

    def write_call(self, when, name, arguments, result):
        self.calls.write(json.dumps([when, name, arguments, result]) + "\n")
        self.calls.flush()


class Session:
    """The one simulated world this server runs, and the clock that keeps it going."""

    def __init__(self, recording=None):
        self.recording = recording
        self.env = None
        self.body = None
        self.clock = None
        self.tape = None

    def start(self, task, seed):
        """Begin an episode. The world is only built again when the task changes."""
        if self.env is None or self.env.task != task:
            self.env = self.body = self.tape = None  # let go of the old world first
            self.env = env.make(task)
        self.env.reset(seed=seed)
        self.body = Body(self.env, seed)
        if self.recording:
            self.tape = Tape(self.recording, task)
        self.clock = asyncio.create_task(self._run_clock(self.body))

    async def end(self):
        """Stop the clock and every move."""
        if self.body is None:
            return
        self.clock.cancel()
        self.body.stop()
        await asyncio.sleep(0)

    async def _run_clock(self, body):
        """Keep the world level with the wall clock. After a slow picture or plan it catches up."""
        world = body.env
        begun = time.perf_counter() - world.data.time
        while self.body is body:
            lag = time.perf_counter() - begun - world.data.time
            if lag > MAX_LAG:
                begun += lag  # the computer itself stalled
            if lag < TICK:
                await asyncio.sleep(TICK - lag)
                continue
            body.tick()
            world.run(TICK)
            await asyncio.sleep(0)
            if self.tape:
                self.tape.write_frame(world.model, world.data)


session = Session(_recording_name())


def current_body():
    """The robot's body in the running world. Starts a world if there is none yet."""
    if session.body is None:
        session.start("apple_in_bowl", 0)
    return session.body


def tool(function):
    """An MCP tool whose calls go on the tape. Its docstring is what the AI model reads about it."""

    @functools.wraps(function)
    async def recorded(*args, **kwargs):
        result = await function(*args, **kwargs)
        if session.tape:
            when = round(current_body().env.data.time, 2)
            result_on_tape = result if isinstance(result, dict) else {}
            session.tape.write_call(when, function.__name__, kwargs, result_on_tape)
        return result

    description = " ".join(function.__doc__.split())  # undo the line breaks
    return app.tool(description=description)(recorded)


# ---- replies ----
def rounded(values):
    return np.round(np.asarray(values, float), 3).tolist()


def report(ok=True, note=""):
    """The reply to most tools: everything the robot knows about itself, and the news since the last one."""
    body = current_body()
    world, robot = body.env, body.robot
    news, body.news = body.news, []

    hands = {}
    for side in SIDES:
        position, rotation = robot.hand_pose(side)
        hands[side] = dict(
            position=rounded(position),
            pointing=rounded(-rotation[:, 2]),
            opening=round(float(robot.opening(side)), 3),
        )
    joints = world.data.qpos[robot.body_qpos]
    return dict(
        ok=bool(ok),
        note=note,
        news=news,
        moving=list(body.moves),
        instruction=world.instruction,
        time=round(world.data.time, 2),
        base=dict(zip(("x", "y", "heading"), rounded(robot.base_pose()))),
        hands=hands,
        joints=dict(zip(BODY_JOINTS, rounded(joints))),
        motor_torque=dict(zip(MOTORS, rounded(robot.motor_torque))),
        mode=robot.mode,
    )


def refuse(why):
    return report(False, why)


def begin(name, parts, move):
    """Start a move and report."""
    current_body().start(name, parts, move)
    return report()


def why_hand_cannot_move(hand):
    """The reason to refuse any move of this hand, or an empty string."""
    if hand not in SIDES:
        return "hand must be left or right"
    if current_body().busy("base", "trunk"):
        return "the base or lift is still moving; wait or stop first"
    return ""


# ---- tools ----
@tool
async def reset(task: str = "apple_in_bowl", seed: int = 0) -> dict:
    """Start a new episode. Tasks: clean_up, or one part of it: clear_table, put_away, wash_up, in
    the home with a kitchen; tidy, swap or fetch_apple across the home with a store room;
    lift_<object> or <object>_in_bowl at the table. The seed fixes the layout."""
    if task not in TASKS:
        return dict(ok=False, note=f"unknown task; choose from {sorted(TASKS)}")
    await session.end()  # let go of the old world before building the next
    session.start(task, seed)
    furniture = "; ".join(f"{name}: {text}" for name, text in session.env.places.items())
    return report(note="Furniture map: " + furniture)


@tool
async def wait(seconds: float = 10) -> dict:
    """Let time pass until every move is over, but no longer than this. With nothing moving it waits
    the whole time."""
    body = current_body()
    data = body.env.data
    end = data.time + min(seconds, 60)
    for_moves = bool(body.moves or body.news)
    while data.time < end and (body.moves or not for_moves):
        await asyncio.sleep(TICK / 2)
    return report()


@tool
async def stop(parts: list[str] = list(PARTS)) -> dict:
    """Stop moves at once. Name parts to stop only those: left, right, trunk, head, base."""
    if set(parts) - set(PARTS):
        return refuse(f"choose from {list(PARTS)}")
    current_body().stop(parts)
    return report()


@tool
async def state() -> dict:
    """Everything the robot measures about itself, what is moving, and news: how moves ended since
    the last reply."""
    return report()


@tool
async def look(camera: str = "head") -> Image:
    """Photo from one of the robot's cameras: head, wrist_L or wrist_R. Turn the head with the joints
    head_pan (left is positive) and head_tilt (down is positive)."""
    if camera not in RANGE:
        raise ValueError(f"choose from {list(RANGE)}")
    picture = Picture.fromarray(current_body().look(camera))
    png = io.BytesIO()
    await asyncio.to_thread(picture.save, png, "PNG")
    return Image(data=png.getvalue(), format="png")


@tool
async def measure(camera: str, pixels: list[tuple[int, int]]) -> dict:
    """World positions of points in the last photo from a camera, from its depth sensor. Pixels are
    (across, down) from the top left; null where there is no reading."""
    body = current_body()
    if camera not in body.photos:
        return dict(ok=False, note="take a photo with that camera first")
    points = body.measure(camera, pixels)
    return dict(ok=True, points=[None if point is None else rounded(point) for point in points])


@tool
async def locate() -> dict:
    """Look left, right and ahead and match depth to the house map, to correct where the base thinks
    it is. Worth doing after a long drive, with the base standing still."""
    body = current_body()
    if body.busy("base"):
        return refuse("the base is moving; wait or stop first")
    return begin("locate", ("head",), body.locate())


@tool
async def home() -> dict:
    """Return the arms to the ready pose, keeping hold of anything held."""
    return begin("home", ("left", "right", "trunk", "head"), current_body().home())


@tool
async def drive_to(x: float, y: float, heading: float | None = None) -> dict:
    """Roll the base to a floor position, turning on the way. It goes in a straight line. The way is
    checked against the house map, not against chairs, loose things or anything held."""
    body = current_body()
    if heading is None:
        heading = body.robot.base_pose()[2]
    hit = body.drive_clash(x, y, heading)
    if hit:
        return refuse(f"on the way {hit}; go by way of another point")
    return begin("drive_to", ("base",), body.drive_to(x, y, heading))


@tool
async def drive(forward: float, left: float = 0, turn: float = 0, seconds: float = 1) -> dict:
    """Roll at a set speed (m/s, m/s, rad/s) for up to 10 seconds, then stop."""
    move = current_body().roll((forward, left, turn), min(seconds, 10))
    return begin("drive", ("base",), move)


@tool
async def move_joints(targets: dict[str, float], speed: float = 1) -> dict:
    """Send joints to angles in rad, or lift height in m, at a share of full speed. Joint names are
    in state."""
    body = current_body()
    unknown = [name for name in targets if name not in BODY_JOINTS]
    if unknown:
        return refuse(f"unknown joints {unknown}")
    parts = tuple(
        part
        for part, joints in PARTS.items()
        if any(BODY_JOINTS[joint] in targets for joint in joints)
    )
    body.stop(parts)
    move = body.go(body.robot.with_targets(targets), speed=speed)
    return begin(f"move_joints {' '.join(targets)}", parts, move)


@tool
async def move_hand(
    hand: str,
    x: float,
    y: float,
    z: float,
    pitch: float = 0.6,
    heading: float = 0,
    roll: float = 0,
    speed: float = 1,
    arc: bool = False,
) -> dict:
    """Move a fingertip centre in a straight line to a world point. pitch tilts the hand down from
    level (1.57 points straight down), heading is the world direction it reaches in. The jaws close
    sideways; roll 1.57 turns them to close up and down. speed 0 to 1. arc=true lets the hand swing
    sideways on the way, for places a straight line cannot reach. Refused, with the reason, if that
    is out of reach or would hit the mapped furniture or the robot. The arm stops by itself when it
    meets something."""
    if why := why_hand_cannot_move(hand):
        return refuse(why)
    body = current_body()
    body.stop((hand,))
    stops, why = body.plan_reach(hand, (x, y, z), pitch, heading, roll, arc)
    if stops is None:
        return refuse(why)
    return begin(f"move_hand {hand}", (hand,), body.go(*stops, speed=speed))


@tool
async def swing_hand(hand: str, x: float, y: float, angle: float, speed: float = 0.4) -> dict:
    """Carry a hand round an upright axis at x, y by an angle in rad, positive anticlockwise seen
    from above: for opening or shutting a door by its handle, with the axis on its hinge. If only
    part of the turn is possible from here it does that part and says so."""
    if why := why_hand_cannot_move(hand):
        return refuse(why)
    body = current_body()
    body.stop((hand,))
    stops, missing = body.plan_swing(hand, x, y, angle)
    if not stops:
        return refuse(missing)
    reply = begin(f"swing_hand {hand}", (hand,), body.go(*stops, speed=speed))
    return reply | dict(note=missing)


@tool
async def gripper(hand: str, opening: float, force: float = 40) -> dict:
    """Open or close a hand: opening 0 to 0.09 m, grip force up to 140 N."""
    if hand not in SIDES:
        return refuse("hand must be left or right")
    move = current_body().grip(hand, opening, force)
    return begin(f"gripper {hand}", (f"{hand} fingers",), move)


@tool
async def apply_torque(torques: dict[str, float], seconds: float = 0.5) -> dict:
    """Drive motors directly in N m (N for lift and jaws), clipped to their real limits. Position
    control resumes afterwards."""
    unknown = [name for name in torques if name not in MOTORS]
    if unknown:
        return refuse(f"unknown motors {unknown}; choose from {MOTORS}")
    clipped = [
        name for name, torque in torques.items() if abs(torque) > TORQUE_LIMIT[MOTORS.index(name)]
    ]
    move = current_body().push(torques, min(seconds, 5))
    reply = begin("apply_torque", tuple(PARTS), move)
    return reply | dict(note=f"clipped to the motor limit: {clipped}" if clipped else "")


@tool
async def set_mode(mode: str) -> dict:
    """Speed limits: teach, shared, work or fast. Hands top out at the work speed; fast only speeds
    up the base and lift."""
    if mode not in MODES:
        return refuse(f"choose from {list(MODES)}")
    current_body().robot.set_mode(mode)
    return report()


if __name__ == "__main__":
    app.run()
