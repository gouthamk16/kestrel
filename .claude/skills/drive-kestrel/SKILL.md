---
name: drive-kestrel
description: Drive the simulated Kestrel two-arm robot through its MCP server, choosing every move from its camera pictures and its own readings. Use when asked to make Kestrel look around, drive, pick up, carry, place, tidy, open doors, wash up or clear a table.
---

# Drive Kestrel

You are the driver. The robot has no idea what a lemon is: you look, decide, move and check. Work in short steps, because every reply shows you what really happened.

If the `kestrel` tools are missing, the MCP server is not connected. Ask the user to follow "Drive it with your AI" in the README.

**Play fair.** Use only the tools. Do not read the simulator's files or run its code to find out where things are.

## The basics

- Metres and radians. World x points from the start to the dining table, y to its left, z up. Heading 0 faces +x, 1.57 faces +y.
- **The world runs in real time.** A command starts a move and returns at once. Call `wait` to see it through; it returns early when everything has finished, so give it 10 to 25 seconds. A new command for the same arm cuts the old one short, often half way through a swing.
- Different parts can move together: both hands, or a hand and a `look`. Hands cannot start while the base or lift is moving.
- `reset` starts a task and its reply holds the instruction and the furniture map.
- Every reply has `ok`, a `note` that says why a move was refused, and `news` about how moves ended. *Met something and stopped*, *lost what it held*: look before you do anything else.
- **When a move is refused, drop the rest of your plan.** Opening the hand anyway drops things in the wrong place.
- Pictures are 640 x 480 from `head` and 320 x 240 from `wrist_L` and `wrist_R`. `measure` takes pixels of the last picture from that camera, so look again after anything moves.
- Loose objects are not on the robot's map, nor is what you hold. It refuses hand moves that would hit furniture, but it will knock over a can.

| Work at | Stand at (x, y, heading) | Lift | Surface height |
|---|---|---|---|
| dining table | 0 to 0.18, y of the object, 0 | 0.46 to 0.52 | 0.80 |
| bench, store room | x of the object, 0.96, 1.57 | 0.52 | 0.80 |
| sideboard, store room | -5.36, y of the object, 3.14 | 0.42 | 0.68 |
| kitchen worktop | x of the object, -1.04, -1.57 | 0.52 | 0.90 |

## Find things

1. Stand about 0.35 m further back than the table says, arms at `home`, and `look`. Arms hide the surface when you stand close.
2. `measure` a few pixels on the object: its middle and its edges. Check the height makes sense for that surface.
3. Nothing there? Try the next surface. Some things may be in the other room.

## Drive

- `drive_to` goes in a straight line and does not avoid anything. Back away from furniture before you turn.
- Between rooms, stop at (-1.0, 0) and (-3.2, 0), so you cross the doorway straight.
- Call `locate` after going through the doorway and before working at a surface. The wheels drift by a few centimetres. If a table edge then measures more than 2 cm off the map, `locate` again.
- Bring the arms `home` first. It keeps hold of what you carry. If a wrist is turned, straighten it out to the side before that, or the two hands meet in the middle.
- A robot vacuum may block the wheels. Wait for it to pass.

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

- **Fork, spoon:** `pitch` 1.5 at the middle of the stem, fingertips 6 mm above the table, force 60.
- **Mug:** turn the jaws at least 45° away from the handle.
- **From the floor:** stand so the object is about 0.35 m ahead of the base's middle and 0.45 m to the side of your hand. Lift 0, `pitch` 1.4.
- **Plate:** with `roll` 1.57 the jaws close up and down. Open 0.022, `pitch` 0.12, slide on level over the near rim until the fingertips are 25 mm inside it, force 110. The opening then reads 4 mm. If the plate's middle is more than 0.13 m in from the edge of the table, the hand meets the table first: press a closed fist on the plate and draw it closer.

## Put down

- **On a surface:** choose a clear spot. Go above it, then down to the grip height plus 5 mm, corrected if this surface has a different height. Keep the same pitch as the grip, so cans stand upright.
- **In the bowl:** measure the left, right, near and far rim to get its middle. Lower until the fingertips are about 3 cm above the rim.
- **In the bin or sink:** lower the hand inside first. Do not drop things from the rim.
- **On a shelf:** go in level with the opening, 5 cm above the shelf, then lower. Put the far one in first.
- Open the hand, back out the way you came, go `home`, step back and `look`. The job is done when you can see it is.

## Doors and drawers

- **Hinged door:** take the bar with `pitch` 0, opening 0.05, force 60. `swing_hand` round the hinge, about 1.6 rad. Let go, back off, then push the inside of the door with a closed fist until it stands wide open.
- **Drawer:** take the level bar with `roll` 1.57 and pull straight out 0.3 m, with the hand or the wheels. Let go before you move away.
- Doors do not show on the robot's collision map. Look where they stand before you drive past.
- To shut, push with a closed fist, then look: a gap of a few centimetres is not shut.

## Wash up

1. Hold the plate level by its rim over the sink, clear of the tap. Take the sponge in the other hand, `pitch` 1.4, force 30. Carry it at `speed` 0.3: faster swings tilt it or pull it out. If it tilts, lay it flat on the worktop and take it again.
2. `look` with the sponge hand's wrist camera and `measure` the marks.
3. Lower the sponge until the arm presses lightly on the plate and rub to and fro, about 4 cm at a time, with the whole mark under the sponge. Some marks need 15 strokes or more.
4. Move the sponge away and look again. Repeat until no marks are left.
5. In the rack a plate stands on edge between two wires, its face to the side. Turn the hand to `roll` 0 above the rack, line up with a slot, lower until it touches, let go, and lift straight up.

## When it goes wrong

- *Out of reach:* the note often names a place to stand or a lift height. Otherwise roll the base 5 to 10 cm, change the lift, or try pitch 0.6 to 1.2.
- *Would touch the house or itself:* raise the hand first, go round, or move the other arm home. If the hands are so close that every hand move is refused, turn one shoulder out with `move_joints`: raise `left_j2` or `right_j2` by 0.4.
- *Stopped: ... would touch ...:* two parts of the robot came too close, often because both arms or the lift moved at once. Move the named arm away, then try again. With the lift low, bend the elbows before you let an arm hang.
- *Cannot follow a straight line:* go by way of a point in between. High above the surface, with nothing loose near, `arc=true` is fine. Never use it for the last move onto an object: the hand swings wide and dips on the way.
- *Things fell over while driving:* a hand was low over the surface. Raise it above 1.0 m, or go home, before the base moves. Do not lower the lift while you hold something over a table.
- Two hands means two objects per trip.

At the end, tell the user what you did and anything you dropped or knocked over.
