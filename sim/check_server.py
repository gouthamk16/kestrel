"""Drives the MCP server as a real client would, over stdio. Give a path to save the head camera's picture."""
import asyncio, base64, json, os, sys, time
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
TOOLS = {"reset", "wait", "stop", "state", "look", "measure", "locate", "home", "drive_to", "drive", "move_joints", "move_hand", "swing_hand", "gripper", "apply_torque", "set_mode"}
READINGS = {"ok", "note", "news", "moving", "instruction", "time", "base", "hands", "joints", "motor_torque", "mode"}
near = lambda a, b, tol: max(abs(x - y) for x, y in zip(a, b)) < tol


async def main(out):
    server = StdioServerParameters(command=sys.executable, args=[os.path.join(os.path.dirname(os.path.abspath(__file__)), "server.py")], cwd=os.path.expanduser("~"))
    async with stdio_client(server, errlog=open(os.devnull, "w")) as (r, w), ClientSession(r, w) as s:
        await s.initialize(); assert {t.name for t in (await s.list_tools()).tools} == TOOLS
        async def call(name, **a): c = (await s.call_tool(name, a)).content[0]; return json.loads(c.text) if c.type == "text" and c.text[:1] == "{" else c
        async def do(name, **a):
            """Send a command and see it through."""
            v = await call(name, **a)
            if not v["ok"]: return v
            while v["moving"]: w = await call("wait"); v = w | dict(news=v["news"] + w["news"])
            return v
        hand = lambda v, h: v["hands"][h]["position"]
        v = await call("reset", task="tidy", seed=3); assert set(v) == READINGS, "the robot reports something it could not measure"
        assert not (await call("measure", camera="head", pixels=[(320, 300)]))["ok"], "measured without a photo"
        assert (await call("look", camera="room")).type == "text", "gave a picture from outside the robot"
        open(out, "wb").write(base64.b64decode((await call("look")).data)); p = (await call("measure", camera="head", pixels=[(320, 275)]))["points"][0]; print("table point", p); assert abs(p[2] - .799) < .02
        v = await do("drive_to", x=-.3, y=.2, heading=.3); assert near(v["base"].values(), (-.3, .2, .3), .03) and "drive_to: done" in v["news"], v["news"]; assert "locate: done" in (await do("locate"))["news"]
        v = await do("drive", forward=-.3, seconds=1); print("base", v["base"]); assert v["base"]["x"] < -.45
        await do("drive_to", x=-.3, y=0, heading=0); x, y = (v := await call("state"))["base"]["x"], v["base"]["y"]
        v = await do("move_hand", hand="left", x=x + .6, y=y + .2, z=1.0, arc=True); print("left hand", hand(v, "left")); assert near(hand(v, "left"), (x + .6, y + .2, 1.0), .01)
        v = await do("move_hand", hand="left", x=x + .6, y=y + .2, z=.92); assert near(hand(v, "left"), (x + .6, y + .2, .92), .01)
        assert not (await call("move_hand", hand="left", x=2, y=0, z=1))["ok"], "reached two metres"
        v = await call("move_hand", hand="left", x=x + 1.1, y=y + .2, z=1.0, arc=True); print("too far:", v["note"]); assert not v["ok"] and "It would be in reach with" in v["note"]
        assert abs((await do("gripper", hand="left", opening=.03))["hands"]["left"]["opening"] - .03) < .003; assert abs((await do("move_joints", targets={"waist": .3}))["joints"]["waist"] - .3) < .02
        assert "right_j1" in (await call("apply_torque", torques={"left_j7": 2.0, "right_j1": 500}, seconds=.2))["note"]; assert (await call("set_mode", mode="fast"))["mode"] == "fast"; assert (await do("home"))["ok"]
        for name, a in (("reset", dict(task="nope")), ("gripper", dict(hand="middle", opening=0)), ("move_joints", dict(targets={"tail": 1})), ("set_mode", dict(mode="warp")), ("stop", dict(parts=["tail"]))): assert not (await call(name, **a))["ok"], name
        await do("drive_to", x=0, y=0, heading=0); await do("move_joints", targets={"lift": .52}); v = await call("move_hand", hand="right", x=.65, y=-.1, z=.78, pitch=.9); print("into the table:", v["note"]); assert not v["ok"] and "touch the house" in v["note"]
        # the world keeps time with the wall clock, whatever is asked of it
        v = await call("set_mode", mode="shared"); a, b = v["time"], time.perf_counter(); await asyncio.sleep(2); await call("look"); await do("locate"); v = await call("state"); lag = time.perf_counter() - b - (v["time"] - a); print(f"clock is {1000*lag:.0f} ms behind"); assert abs(lag) < .15
        # two arms at once, answering while they move, and stopping half way
        await do("home"); await do("drive_to", x=-.4, y=0, heading=0); x, y = (v := await call("state"))["base"]["x"], v["base"]["y"]; begun = time.perf_counter()
        await call("move_hand", hand="left", x=x + .62, y=y + .2, z=1.05, speed=.3, arc=True); v = await call("move_hand", hand="right", x=x + .62, y=y - .2, z=1.05, speed=.3, arc=True); assert v["moving"] == ["move_hand left", "move_hand right"] and time.perf_counter() - begun < .8, v["moving"]
        await asyncio.sleep(.5); await call("look", camera="wrist_L"); v = await call("stop", parts=["left"]); at = hand(v, "left"); assert v["moving"] == ["move_hand right"] and any("stopped" in n for n in v["news"]); v = await call("wait")
        print("stopped at", at, "other hand", hand(v, "right")); assert near(hand(v, "left"), at, .03) and not near(at, (x + .62, y + .2, 1.05), .05) and near(hand(v, "right"), (x + .62, y - .2, 1.05), .01)
        await call("drive", forward=.1, seconds=3); assert not (await call("move_hand", hand="left", x=x + .7, y=y + .2, z=1.05))["ok"], "reached for a point while rolling"; await call("stop")
        v = await call("reset", task="clean_up", seed=1); assert set(v) == READINGS and "robot vacuum" in v["note"] and "wash" in v["instruction"], v["note"]
        await do("drive_to", x=-1, y=0, heading=3.14); v = await do("drive_to", x=-3.2, y=0, heading=3.14); assert v["ok"] and "locate: done" in (await do("locate"))["news"]; print("in the kitchen at", v["base"])
        print("server check passed")
asyncio.run(main(sys.argv[1]))
