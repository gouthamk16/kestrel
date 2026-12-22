"""Drives the MCP server as a real client would, over stdio. Give a path to save the head camera's picture."""
import asyncio, base64, json, os, sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
TOOLS = {"reset", "state", "look", "measure", "locate", "home", "drive_to", "drive", "move_joints", "move_hand", "gripper", "apply_torque", "set_mode"}
READINGS = {"ok", "note", "instruction", "time", "base", "hands", "joints", "motor_torque", "mode"}
near = lambda a, b, tol: max(abs(x - y) for x, y in zip(a, b)) < tol


async def main(out):
    server = StdioServerParameters(command=sys.executable, args=[os.path.join(os.path.dirname(os.path.abspath(__file__)), "server.py")], cwd=os.path.expanduser("~"))
    async with stdio_client(server, errlog=open(os.devnull, "w")) as (r, w), ClientSession(r, w) as s:
        await s.initialize(); assert {t.name for t in (await s.list_tools()).tools} == TOOLS
        async def call(name, **a): c = (await s.call_tool(name, a)).content[0]; return json.loads(c.text) if c.type == "text" and c.text[:1] == "{" else c
        v = await call("reset", task="tidy", seed=3); assert set(v) == READINGS, "the robot reports something it could not measure"
        assert not (await call("measure", camera="head", pixels=[(320, 300)]))["ok"], "measured without a photo"
        assert (await call("look", camera="room")).type == "text", "gave a picture from outside the robot"
        open(out, "wb").write(base64.b64decode((await call("look")).data)); p = (await call("measure", camera="head", pixels=[(320, 275)]))["points"][0]; print("table point", p); assert abs(p[2] - .799) < .02
        v = await call("drive_to", x=-.3, y=.2, heading=.3); assert v["ok"] and near(v["base"].values(), (-.3, .2, .3), .03); assert (await call("locate"))["ok"]
        v = await call("drive", forward=-.3, seconds=1); print("base", v["base"]); assert v["base"]["x"] < -.45
        await call("drive_to", x=-.3, y=0, heading=0); x, y = (v := await call("state"))["base"]["x"], v["base"]["y"]
        v = await call("move_hand", hand="left", x=x + .6, y=y + .2, z=1.0, arc=True); print("left hand", v["hands"]["left"]["position"]); assert v["ok"] and near(v["hands"]["left"]["position"], (x + .6, y + .2, 1.0), .01)
        v = await call("move_hand", hand="left", x=x + .6, y=y + .2, z=.92); assert v["ok"] and near(v["hands"]["left"]["position"], (x + .6, y + .2, .92), .01)
        assert not (await call("move_hand", hand="left", x=2, y=0, z=1))["ok"], "reached two metres"
        assert abs((await call("gripper", hand="left", opening=.03))["hands"]["left"]["opening"] - .03) < .003; assert abs((await call("move_joints", targets={"waist": .3}))["joints"]["waist"] - .3) < .02
        assert "right_j1" in (await call("apply_torque", torques={"left_j7": 2.0, "right_j1": 500}, seconds=.2))["note"]; assert (await call("set_mode", mode="fast"))["mode"] == "fast"; assert (await call("home"))["ok"]
        for name, a in (("reset", dict(task="nope")), ("gripper", dict(hand="middle", opening=0)), ("move_joints", dict(targets={"tail": 1})), ("set_mode", dict(mode="warp"))): assert not (await call(name, **a))["ok"], name
        await call("drive_to", x=0, y=0, heading=0); await call("move_joints", targets={"lift": .52}, seconds=1.5); v = await call("move_hand", hand="right", x=.65, y=-.1, z=.78, pitch=.9); print("into the table:", v["note"]); assert not v["ok"] and "hit" in v["note"]
        print("server check passed")
asyncio.run(main(sys.argv[1]))
