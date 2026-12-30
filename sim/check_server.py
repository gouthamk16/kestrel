"""Drives the MCP server as a real client would, over stdio. Give a path to save the head camera's picture."""

import asyncio
import base64
import json
import os
import sys
import time

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "server.py")
TOOLS = {
    *("reset", "wait", "stop", "state", "look", "measure", "locate", "home", "drive_to", "drive"),
    *("move_joints", "move_hand", "swing_hand", "gripper", "apply_torque", "set_mode"),
}
READINGS = {
    *("ok", "note", "news", "moving", "instruction", "time", "base", "hands", "joints"),
    *("motor_torque", "mode"),
}


def near(point, target, tolerance):
    return max(abs(a - b) for a, b in zip(point, target)) < tolerance


def point(x, y, z):
    """The arguments of move_hand for a point."""
    return dict(x=x, y=y, z=z)


def hand_position(state, hand):
    return state["hands"][hand]["position"]


class Robot:
    """The server's tools, as a client sees them."""

    def __init__(self, session):
        self.session = session

    async def call(self, tool, **arguments):
        """Call a tool. Returns its answer as a dict, or the content itself if it is no JSON."""
        content = (await self.session.call_tool(tool, arguments)).content[0]
        if content.type == "text" and content.text.startswith("{"):
            return json.loads(content.text)
        return content

    async def do(self, tool, **arguments):
        """Send a command and see it through."""
        state = await self.call(tool, **arguments)
        if not state["ok"]:
            return state
        while state["moving"]:
            later = await self.call("wait")
            state = later | dict(news=state["news"] + later["news"])
        return state

    async def base_position(self):
        base = (await self.call("state"))["base"]
        return base["x"], base["y"]


# ---- checks, in the order they run ----
async def check_senses(robot, picture_path):
    state = await robot.call("reset", task="tidy", seed=3)
    assert set(state) == READINGS, "the robot reports something it could not measure"
    answer = await robot.call("measure", camera="head", pixels=[(320, 300)])
    assert not answer["ok"], "measured without a photo"
    answer = await robot.call("look", camera="room")
    assert answer.type == "text", "gave a picture from outside the robot"

    picture = await robot.call("look")
    with open(picture_path, "wb") as file:
        file.write(base64.b64decode(picture.data))
    answer = await robot.call("measure", camera="head", pixels=[(320, 275)])
    on_table = answer["points"][0]
    print("table point", on_table)
    assert abs(on_table[2] - 0.799) < 0.02


async def check_driving(robot):
    state = await robot.do("drive_to", x=-0.3, y=0.2, heading=0.3)
    arrived = near(state["base"].values(), (-0.3, 0.2, 0.3), 0.03)
    assert arrived and "drive_to: done" in state["news"], state["news"]
    assert "locate: done" in (await robot.do("locate"))["news"]
    state = await robot.do("drive", forward=-0.3, seconds=1)
    print("base", state["base"])
    assert state["base"]["x"] < -0.45


async def check_hands(robot):
    await robot.do("drive_to", x=-0.3, y=0, heading=0)
    x, y = await robot.base_position()
    above_table = (x + 0.6, y + 0.2, 1.0)
    state = await robot.do("move_hand", hand="left", **point(*above_table), arc=True)
    print("left hand", hand_position(state, "left"))
    assert near(hand_position(state, "left"), above_table, 0.01)
    lower = (x + 0.6, y + 0.2, 0.92)
    state = await robot.do("move_hand", hand="left", **point(*lower))
    assert near(hand_position(state, "left"), lower, 0.01)

    state = await robot.call("move_hand", hand="left", x=2, y=0, z=1)
    assert not state["ok"], "reached two metres"
    state = await robot.call("move_hand", hand="left", **point(x + 1.1, y + 0.2, 1.0), arc=True)
    print("too far:", state["note"])
    assert not state["ok"] and "It would be in reach with" in state["note"]


async def check_other_tools(robot):
    state = await robot.do("gripper", hand="left", opening=0.03)
    assert abs(state["hands"]["left"]["opening"] - 0.03) < 0.003
    state = await robot.do("move_joints", targets={"waist": 0.3})
    assert abs(state["joints"]["waist"] - 0.3) < 0.02
    torques = {"left_j7": 2.0, "right_j1": 500}
    state = await robot.call("apply_torque", torques=torques, seconds=0.2)
    assert "right_j1" in state["note"]
    assert (await robot.call("set_mode", mode="fast"))["mode"] == "fast"
    assert (await robot.do("home"))["ok"]


async def check_refusals(robot):
    for tool, arguments in (
        ("reset", dict(task="nope")),
        ("gripper", dict(hand="middle", opening=0)),
        ("move_joints", dict(targets={"tail": 1})),
        ("set_mode", dict(mode="warp")),
        ("stop", dict(parts=["tail"])),
    ):
        assert not (await robot.call(tool, **arguments))["ok"], tool

    await robot.do("drive_to", x=0, y=0, heading=0)
    await robot.do("move_joints", targets={"lift": 0.52})
    state = await robot.call("move_hand", hand="right", x=0.65, y=-0.1, z=0.78, pitch=0.9)
    print("into the table:", state["note"])
    assert not state["ok"] and "touch the house" in state["note"]


async def check_clock(robot):
    """The world keeps time with the wall clock, whatever is asked of it."""
    state = await robot.call("set_mode", mode="shared")
    world_start, wall_start = state["time"], time.perf_counter()
    await asyncio.sleep(2)
    await robot.call("look")
    await robot.do("locate")
    state = await robot.call("state")
    lag = time.perf_counter() - wall_start - (state["time"] - world_start)
    print(f"clock is {1000 * lag:.0f} ms behind")
    assert abs(lag) < 0.15


async def check_two_arms(robot):
    """Two arms at once, answering while they move, and stopping half way."""
    await robot.do("home")
    await robot.do("drive_to", x=-0.4, y=0, heading=0)
    x, y = await robot.base_position()
    left_target, right_target = (x + 0.62, y + 0.2, 1.05), (x + 0.62, y - 0.2, 1.05)
    slowly = dict(speed=0.3, arc=True)
    begun = time.perf_counter()
    await robot.call("move_hand", hand="left", **point(*left_target), **slowly)
    state = await robot.call("move_hand", hand="right", **point(*right_target), **slowly)
    both_moving = state["moving"] == ["move_hand left", "move_hand right"]
    assert both_moving and time.perf_counter() - begun < 0.8, state["moving"]

    await asyncio.sleep(0.5)
    await robot.call("look", camera="wrist_L")
    state = await robot.call("stop", parts=["left"])
    stopped_at = hand_position(state, "left")
    assert state["moving"] == ["move_hand right"]
    assert any("stopped" in news for news in state["news"])
    state = await robot.call("wait")
    print("stopped at", stopped_at, "other hand", hand_position(state, "right"))
    assert near(hand_position(state, "left"), stopped_at, 0.03), "the stopped hand moved on"
    assert not near(stopped_at, left_target, 0.05), "stopped only at the target"
    assert near(hand_position(state, "right"), right_target, 0.01)

    await robot.call("drive", forward=0.1, seconds=3)
    state = await robot.call("move_hand", hand="left", **point(x + 0.7, y + 0.2, 1.05))
    assert not state["ok"], "reached for a point while rolling"
    await robot.call("stop")


async def check_kitchen(robot):
    state = await robot.call("reset", task="clean_up", seed=1)
    is_kitchen = "robot vacuum" in state["note"] and "wash" in state["instruction"]
    assert set(state) == READINGS and is_kitchen, state["note"]
    await robot.do("drive_to", x=-1, y=0, heading=3.14)
    state = await robot.do("drive_to", x=-3.2, y=0, heading=3.14)
    assert state["ok"] and "locate: done" in (await robot.do("locate"))["news"]
    print("in the kitchen at", state["base"])


async def main(picture_path):
    server = StdioServerParameters(
        command=sys.executable, args=[SERVER], cwd=os.path.expanduser("~")
    )
    with open(os.devnull, "w") as no_log:
        async with (
            stdio_client(server, errlog=no_log) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            assert {tool.name for tool in (await session.list_tools()).tools} == TOOLS
            robot = Robot(session)
            await check_senses(robot, picture_path)
            await check_driving(robot)
            await check_hands(robot)
            await check_other_tools(robot)
            await check_refusals(robot)
            await check_clock(robot)
            await check_two_arms(robot)
            await check_kitchen(robot)
            print("server check passed")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
