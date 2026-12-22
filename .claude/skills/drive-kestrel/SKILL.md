---
name: drive-kestrel
description: Drive the simulated Kestrel two-arm robot through its MCP server, choosing every move from its camera pictures and its own readings. Use when asked to make Kestrel look around, drive, pick up, carry, place or tidy something.
---

# Drive Kestrel

You are the driver. The robot has no idea what a lemon is: you look, decide, move and check. Work in short steps, because every reply shows you what really happened.

If the `kestrel` tools are missing, the MCP server is not connected. Ask the user to follow "Drive it with your AI" in the README.

**Play fair.** Use only the tools. Do not read the simulator's files or run its code to find out where things are.

## The basics

- Metres and radians. World x points from the start to the dining table, y to its left, z up. Heading 0 faces +x, 1.57 faces +y.
- `move_hand` goes in a straight line. If the arm cannot follow one, it refuses and says so.
- `reset` starts a task and its reply holds the instruction. The server's own instructions hold the furniture map.
- Every move returns `ok`, a `note` and the robot's readings. Read the note: it says why a move was refused.
- Pictures are 640 x 480 from `head` and 320 x 240 from `wrist_L` and `wrist_R`. `measure` takes pixels of the last picture from that camera, so look again after anything moves.
- Loose objects are not on the robot's map. It refuses hand moves that would hit furniture, but it will knock over a can.

| Work at | Stand at (x, y, heading) | Lift | Surface height |
|---|---|---|---|
| dining table | 0, y of the object, 0 | 0.52 | 0.80 |
| bench, other room | x of the object, 0.96, 1.57 | 0.52 | 0.80 |
| sideboard, other room | -5.36, y of the object, 3.14 | 0.42 | 0.68 |

## Find things

1. Stand about 0.35 m further back than the table says, arms at `home`, and `look`. Arms hide the surface when you stand close.
2. `measure` a few pixels on the object: its middle and its edges. Check the height makes sense for that surface.
3. Nothing there? Try the next surface. Some things may be in the other room.

## Drive

- `drive_to` goes in a straight line and does not avoid anything. Back away from furniture before you turn.
- Between rooms, stop at (-1.0, 0) and (-3.3, 0), so you cross the doorway straight.
- Call `locate` after going through the doorway and before working at a surface. The wheels drift by a few centimetres.
- Bring the arms `home` first. It keeps hold of what you carry.

## Pick up

1. Stand so the object is 0.1 to 0.15 m to the side of the base's middle that your hand is on. Set the lift.
2. Open the hand to 0.09, the widest it goes. Use `pitch` 0.9 and the heading you are facing.
3. Hover about 0.1 m short of the object, back along the way the hand points: roughly 0.06 m nearer to you and 0.08 m higher.
4. `look` with that wrist camera. The column x = 160 is midway between the fingers. `measure` the object's near, far, left and right edges and work out its middle. Move sideways until it is centred, then look again.
5. If the object is long, turn `heading` so the jaws close across its narrow side. Beyond about 0.4 rad the arm often cannot reach: turn the base as well.
6. Move in at `speed` 0.3 to 5 mm past the middle, at half the object's height above the surface.
7. Close with `gripper` opening 0, force 30.
8. **Check `opening` in the reply.** It should stay at the object's width. Near 0 means you missed: open, back off, look, measure again.
9. Lift 0.1 m or more, then check the wrist picture.

Remember the hand height at the grip. You need it to put the object down.

## Put down

- **On a surface:** choose a clear spot. Go above it, then down to the grip height plus 5 mm, corrected if this surface has a different height. Keep the same pitch as the grip, so cans stand upright.
- **In the bowl:** measure the left, right, near and far rim to get its middle. Lower until the fingertips are about 3 cm above the rim.
- Open the hand, back out the way you came, go `home`, step back and `look`. The job is done when you can see it is.

## When it goes wrong

- *Out of reach:* roll the base 5 to 10 cm, change the lift, or try pitch 0.6 to 1.2.
- *Would hit the furniture or the robot:* raise the hand first, go round, or move the other arm home.
- *Cannot follow a straight line:* go by way of a point in between. High above the surface, with nothing loose near, `arc=true` is fine. Never use it for the last move onto an object: the hand swings several centimetres sideways.
- *Things fell over while driving:* a hand was low over the surface. Raise it above 1.0 m, or go home, before the base moves.
- Two hands means two objects per trip.

At the end, tell the user what you did and anything you dropped or knocked over.
