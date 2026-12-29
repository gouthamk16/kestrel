# Kestrel v1.0

A two-arm robot on wheels, designed from scratch, that an AI can drive from its cameras in a realistic simulated home.

https://github.com/user-attachments/assets/68aa61b6-9c2e-4d87-b85e-0a18297256c2

**There is no VLA and no specially trained policy.** Any LLM that can read images and use MCP tools can drive Kestrel from a prompt. So far it has been run with Claude.

In the clip, Claude is driving and the insets show the head and wrist cameras. It sees only the robot's camera pictures and its own readings, chooses every move, and is never told where the objects are. All five objects ended up in the right place, in 169 tool calls and about 3 minutes of robot time. That is one run, not a success rate. [Full-quality clip](sim/media/kestrel_claude.mp4)

**A longer job: cleaning up after dinner.** From one instruction, Claude bins the rubbish, puts the food in the cupboard and the cutlery in the drawer, sets the mug in the sink, then washes two plates and racks them. A plate counts as clean when the sponge has rubbed every mark: there is no water. It tried five layouts, and the robot's software was improved along the way. The last run finished everything in 27 minutes. Two others did all but the washing, leaving marks on the plates, and two failed after dropping something. Watch that last run, uncut: [5x speed, full quality](sim/media/kitchen_5x.mp4) (5 minutes) or [normal speed](sim/media/kitchen_full_run_small.mp4) (27 minutes)

## The robot

| | |
|---|---|
| Arms | two, 7 joints each, 760 mm reach, 90 mm grippers |
| Body | lift, waist, pan-tilt head |
| Base | open deck on four powered casters: drives and turns in any direction, every motor in view |
| Wiring | 29 circuits with routes, lengths, gauges, fuses and connectors |
| Motors | 28, off-the-shelf RobStride units |
| Cameras | one on the head, one on each wrist, all with depth |
| Mass | about 92 kg |
| Payload per arm | 1.5 kg at 0.74 m, 3 kg at 0.60 m (calculated) |
| Hand speed | 10.1 m/s (calculated) |
| Battery | two 48 V packs, 29.6 Ah together |
| Stop | button on the robot and a wireless one; a brake holds the lift when the power goes |

Every part is modelled in code, down to its 846 screws, and every bought part is a product you can order. No hardware has been built, and the arms have no brakes: they sink when the power goes. The full design is here:

![Kestrel](reference/preview.png)

- **[Design document](dossier/KESTREL-dossier.pdf):** how the robot works, with motor choices, torques and speeds
- **[Assembly drawings](drawings/KESTREL-assembly.pdf):** 17 sheets
- **[Part drawings](drawings/KESTREL-parts.pdf):** 127 sheets, one for each part
- **[Exact CAD](reference/step/parts):** a STEP file for each made part, for the machine shop
- **[Cable cutting list](reference/harness.csv)**
- **[Parts list](reference/parts.csv)**, **[3D model](reference/KESTREL.glb)**, **[STL files](reference/stl)** and **[URDF](reference/kestrel.urdf)**

## The simulation

- **Physics:** [MuJoCo](https://mujoco.org), in 2 ms steps. The robot model is generated from the design, with its real masses, joint limits and motor limits.
- **Control:** a 500 Hz controller turns each command into motor torques and never exceeds what the motors can give. A guard looks ahead and stops the robot from hitting itself.
- **Home:** two rooms joined by a doorway. For cleaning up, the second room is a kitchen with doors and a drawer that open. Furniture, objects and surfaces are [Poly Haven](https://polyhaven.com) scans, with simple hidden shapes for contact.
- **Pictures:** MuJoCo's Filament renderer, lit by a photographed room and a sun through the windows.
- **Real time:** the world keeps moving while the AI thinks.
- **Real-world flaws:** noisy depth, slightly misplaced cameras and wheels that drift. The sizes of these errors are assumed, not measured.
- **Tasks:** [Gymnasium](https://gymnasium.farama.org) environments that lay out the objects at random and know when a task is done.

## How the AI drives

The MCP server offers what a real robot could:

| | |
|---|---|
| See | `look` takes a picture, `measure` gives the 3D position of a pixel |
| Sense | `state` reads the joints, torques, hands and base, `locate` finds the robot on the house map |
| Move | `drive_to`, `drive`, `move_hand`, `swing_hand`, `gripper`, `home`, `move_joints`, `apply_torque`, `set_mode` |
| Time | `wait` lets moves finish, `stop` ends them early |

The robot knows the map of the rooms and furniture and refuses hand moves that would hit them. It knows nothing about the loose objects. `reset` starts a task: try `clean_up`, `tidy`, `swap`, `fetch_apple` or `lemon_in_bowl`.

## Drive it with your AI

Tested on Windows 11 with Python 3.12 and an RTX 4060.

```
git clone https://github.com/gouthamk16/kestrel
cd kestrel
pip install mujoco==4.2.0 gymnasium==1.4.0 mcp==2.4.0 pillow opencv-python
```

**Claude Code:** run `claude` in this folder, approve the `kestrel` server, and ask: *"Drive Kestrel and tidy the house."* The server and the [`drive-kestrel` skill](.claude/skills/drive-kestrel/SKILL.md) load by themselves.

**Any other AI that supports MCP and images:** add a server with the command `python` and the full path to `sim/server.py`, then give the AI the skill file as instructions.

## The code

- `sim/`: simulator and MCP server
- `source/`: generates the robot, its drawings and the design document
