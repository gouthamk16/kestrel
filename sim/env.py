"""Gymnasium environments for Kestrel.

Example: gymnasium.make("Kestrel/Tabletop-v0", task="apple_in_bowl", control="joint")
"""

import os

os.environ.setdefault(
    "SHIM_MCCOMPAT", "0x800000001"
)  # ask Windows for the NVIDIA chip; ignored elsewhere
import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

import kitchen
import scene
from control import BODY_JOINTS, MAX_OPENING, MOTORS, READY, SIDES, TORQUE_LIMIT, Kestrel

# Picture size of each camera: (height, width).
CAMERAS = {
    "head": (480, 640),
    "wrist_L": (240, 320),
    "wrist_R": (240, 320),
    "room": (720, 1280),
}

# ---- tasks ----
# Table-top tasks: (object, "lift" or "bowl", instruction).
TASKS = {f"lift_{name}": (name, "lift", f"pick up the {name}") for name in scene.OBJECTS} | {
    f"{name}_in_bowl": (name, "bowl", f"put the {name} in the bowl")
    for name in ("apple", "lemon", "lime", "onion", "baseball")
}

# Two-room chores: ({object: where it belongs}, instruction).
CHORES = {
    "fetch_apple": ({"apple": "bowl"}, "find the apple and put it in the bowl"),
    "swap": (
        {"lemon": "dining table", "spray_can": "sideboard"},
        "bring the lemon to the dining table and take the spray can to the sideboard",
    ),
    "tidy": (
        {
            "apple": "bowl",
            "lemon": "dining table",
            "lime": "dining table",
            "spray_can": "sideboard",
            "milk_can": "sideboard",
        },
        "tidy the house: the apple goes in the bowl, the lemon and lime on the dining table, "
        "the spray can and milk can on the sideboard in the other room",
    ),
}

KITCHEN = {
    "clear_table": (
        {"mug": "sink", "tin_can": "bin", "paper": "bin"},
        "clear the table: the mug goes in the sink, the empty tin and the crumpled paper in the bin",
    ),
    "put_away": (
        {"milk_can": "cupboard", "salt_box": "cupboard", "fork": "drawer", "spoon": "drawer"},
        "put things away: the milk can and the salt in the food cupboard, "
        "the fork and spoon in the cutlery drawer, and leave both shut",
    ),
    "wash_up": (
        {"plate_1": "rack", "plate_2": "rack"},
        "wash both plates with the sponge until no dirt is left and stand them in the dish rack",
    ),
}


def _all_kitchen_chores():
    """One long task made of every kitchen chore."""
    goals = {
        name: place for chore_goals, _ in KITCHEN.values() for name, place in chore_goals.items()
    }
    steps = [instruction.split(": ")[-1] for _, instruction in KITCHEN.values()]
    return goals, "clean up after dinner: " + "; ".join(steps)


KITCHEN["clean_up"] = _all_kitchen_chores()

# ---- timing and poses ----
STEPS_PER_SECOND = 25  # environment steps
TICK = 0.02  # s between everything slower than the physics and the motor loop
MAX_CREEP = 1e-4  # m in a tick; anything faster is a real slip

# Elbows bent, so the hands are clear of the table, the head camera's view and the doorway.
HOME = READY.copy()
HOME[:14] = [0, -0.15, -0.03, 1.95, -0.1, -0.2, 0.33] * 2
HOME[BODY_JOINTS.index("lift")] = 0.42
HOME[BODY_JOINTS.index("head_tilt")] = 0.66

# What a recording keeps of each moment.
RECORDED_STATE = sum(
    int(getattr(mujoco.mjtState, f"mjSTATE_{name}"))
    for name in ("TIME", "QPOS", "MOCAP_POS", "MOCAP_QUAT")
)


class Camera:
    """Offscreen images of one size from MuJoCo's physically based renderer. Changing size mid-run costs 200 ms, so each size gets its own."""

    def __init__(self, model, size):
        from mujoco import mjrf
        from mujoco.rendering.filament import model_scene, renderer

        self.model = model
        config = mjrf.ContextConfig()
        config.graphics_api = mjrf.GraphicsApi.GRAPHICS_API_OPENGL
        self.context = mjrf.Context(config)
        self.View = renderer.View
        self.renderer = renderer.Renderer(self.context)
        self.context.set_clear_color([0.80, 0.88, 1.0])
        self.scene = model_scene.ModelScene(self.context, model, self.renderer.scene("s"))

        # Per kind of picture: how to draw it, and the buffer it lands in.
        self.draw_modes = {
            "rgb": mjrf.DrawMode.DRAW_MODE_DEFAULT,
            "depth": mjrf.DrawMode.DRAW_MODE_DEPTH,
        }
        self.buffers = {
            "rgb": np.empty((*size, 3), np.uint8),
            "depth": np.empty(size, np.float32),
        }
        self.renderer.target("rgb", self.buffers["rgb"], mjrf.PixelFormat.PIXEL_FORMAT_RGB8)
        self.renderer.target("depth", self.buffers["depth"], mjrf.PixelFormat.PIXEL_FORMAT_R32F)

    def shoot(self, data, name, kind="rgb"):
        """A picture from a named camera. kind: "rgb" or "depth" (metres along the view axis)."""
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        camera.fixedcamid = self.model.camera(name).id
        self.scene.update(data)
        view = self.View(
            scene="s",
            target=kind,
            camera=mujoco.mjv_camera2GLCamera(self.model, data, camera),
            draw_mode=self.draw_modes[kind],
            post_processing=kind == "rgb",
        )
        self.renderer.render([view])

        buffer = self.buffers[kind]
        if kind == "rgb":
            return buffer.copy()
        near = self.model.vis.map.znear * self.model.stat.extent
        far = self.model.vis.map.zfar * self.model.stat.extent
        return near * far / (buffer * (far - near) + near)


def _float_box(low, high):
    return spaces.Box(np.float32(low), np.float32(high), dtype=np.float32)


def _unbounded(size):
    return spaces.Box(-np.inf, np.inf, (size,), np.float32)


class Tabletop(gym.Env):
    """One object, the bowl and two distractors on the dining table."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": STEPS_PER_SECOND}

    tells_objects = True  # observations include the true object positions
    places = scene.PLACES  # the furniture, in words
    aside = (
        {}
    )  # joints of things that move by themselves, and where to put them so they are off the map

    def __init__(
        self,
        task="apple_in_bowl",
        control="joint",
        cameras=(),
        render_mode=None,
        seconds=20,
        looks=True,
    ):
        """control: "joint" 23 joint targets and base speed, "hand" 29 hand-pose targets,
        "torque" 28 motor torques as a share of each limit.
        looks=False skips all textures when no camera is needed."""
        self.task = task
        self.control = control
        self.cameras = tuple(cameras)
        self.render_mode = render_mode
        self.max_steps = int(seconds * STEPS_PER_SECOND)
        self.setup(task)

        # The cache would keep a second copy of every texture, 0.5 GB.
        mujoco.mj_setCacheCapacity(mujoco.mj_getCache(), 0)
        self.model = self.build(looks).compile()
        self.data = mujoco.MjData(self.model)
        self.robot = Kestrel(self.model, self.data)
        self.renderers = {}  # one Camera for each picture size
        self.action_space = self._make_action_space(control)
        self.observation_space = self._make_observation_space()

    def _make_action_space(self, control):
        lower, upper = self.robot.lower, self.robot.upper
        base_speed = [1, 1, 1.5]
        if control == "joint":
            return _float_box(
                [*lower[:7], 0, *lower[7:14], 0, *lower[14:], *np.negative(base_speed)],
                [*upper[:7], MAX_OPENING, *upper[7:14], MAX_OPENING, *upper[14:], *base_speed],
            )
        if control == "hand":
            # Position, two columns of the rotation matrix, and jaw opening.
            hand_low = [-1.2, -1.2, -1.0, *[-1] * 6, 0]
            hand_high = [1.2, 1.2, 1.0, *[1] * 6, MAX_OPENING]
            return _float_box(
                [*hand_low, *hand_low, 0, 0, *np.negative(base_speed), *lower[14:]],
                [*hand_high, *hand_high, 1, 1, *base_speed, *upper[14:]],
            )
        if control == "torque":
            return _float_box([-1] * 28, [1] * 28)
        raise KeyError(control)

    def _make_observation_space(self):
        entries = {
            "joint_pos": _unbounded(20),
            "joint_vel": _unbounded(20),
            "joint_torque": _unbounded(20),
            "hand_pose": _unbounded(18),
            "base": _unbounded(6),
        }
        if self.tells_objects:
            entries["objects"] = _unbounded(7 * len(self.bodies))
        for name in self.cameras:
            entries[name] = spaces.Box(0, 255, (*CAMERAS[name], 3), np.uint8)
        return spaces.Dict(entries)

    # ---- what a task adds; the other homes override these ----
    def setup(self, task):
        """Read the task: its goal, and the loose things it needs."""
        self.object, self.kind, self.instruction = TASKS[task]
        distractors = [name for name in ("apple", "lemon", "spray_can") if name != self.object][:2]
        self.objects = [self.object, *distractors]
        self.bodies = [*self.objects, "bowl"]

    def build(self, looks):
        return scene.build(self.objects, looks)

    def start_surfaces(self):
        """{loose thing: the surface it starts on}."""
        return dict.fromkeys(self.bodies, "dining table")

    # ---- episode ----
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.robot.reset(HOME)
        self.place_objects()
        if not self.tells_objects:
            self.robot.start_dead_reckoning((0, 0, 0), self.np_random)
        self.steps = 0
        self.grasps = {}
        mujoco.mj_forward(self.model, self.data)
        self.run(0.4)
        self.start_height = self.data.body(self.object).xpos[2]
        return self.observe(), self.info()

    def place_objects(self):
        """Scatter the loose things over their surfaces, at least 15 cm apart."""
        taken = {surface: [] for surface in scene.SURFACES}
        for name, surface in self.start_surfaces().items():
            position = self._free_spot(surface, taken[surface])
            taken[surface].append(position)
            half_height = 0 if name == "bowl" else scene.size(name)[2] / 2
            turn = self.np_random.uniform(-180, 180)
            height = scene.SURFACES[surface]["top"] + half_height + 0.001
            self.data.joint(name).qpos = [*position, height, *scene.yaw(turn)]

    def _free_spot(self, surface, taken):
        """A random spot on a surface, on alternating sides of the robot, away from those already taken."""
        side = 1 if len(taken) % 2 else -1
        for _ in range(500):
            depth = self.np_random.uniform(*scene.REACH_IN)
            sideways = side * self.np_random.uniform(0.06, scene.REACH_SIDEWAYS)
            position = scene.spot(surface, depth, sideways)
            if all(np.hypot(*(position - other)) > 0.15 for other in taken):
                break
        return position

    def run(self, seconds):
        """Let the 500 Hz controller and the physics run on."""
        timestep = self.model.opt.timestep
        steps_per_tick = round(TICK / timestep)
        for step in range(max(1, round(seconds / timestep))):
            mujoco.mj_step1(self.model, self.data)
            if step % steps_per_tick == 0:
                self._undo_grasp_creep()
            self.robot.update()
            mujoco.mj_step2(self.model, self.data)

    def _undo_grasp_creep(self):
        """Take back motion in the hand that is too slow to be a real slip.

        MuJoCo's friction stops speed but not drift: every step a turning hand flings what it
        holds a hair outward, enough to lose a fork in seconds."""
        previous, self.grasps = self.grasps, {}
        for side, name in self.held_objects().items():
            fingertips = self.data.site(f"tcp_{side[0].upper()}")
            body = self.data.body(name)
            rotation = fingertips.xmat.reshape(3, 3)
            position = rotation.T @ (body.xpos - fingertips.xpos)
            # Across the jaws (y) the fingers decide.
            creep = (position - previous.get((side, name), position)) * (1, 0, 1)
            if np.linalg.norm(creep) < MAX_CREEP:
                self.data.joint(name).qpos[:3] -= rotation @ creep
                position = position - creep
            self.grasps[side, name] = position

    def step(self, action):
        action = np.asarray(action, np.float64)
        in_reach = self.apply(np.clip(action, self.action_space.low, self.action_space.high))
        self.run(1 / STEPS_PER_SECOND)
        self.steps += 1

        info = self.info() | {"in_reach": in_reach}
        tipped_over = self.data.xmat[self.robot.base][8] < 0.9
        dropped = self.data.body(self.object).xpos[2] < 0.3
        terminated = info["success"] or tipped_over or dropped
        truncated = self.steps >= self.max_steps
        return self.observe(), self.reward(info), terminated, truncated, info

    # ---- actions ----
    def apply(self, action):
        """Pass an action to the controller. Returns False if a hand target was out of reach."""
        apply = {
            "joint": self._apply_joint_targets,
            "hand": self._apply_hand_targets,
            "torque": self._apply_torques,
        }[self.control]
        return apply(action)

    def _apply_torques(self, action):
        self.robot.set_torques(dict(zip(MOTORS, action * TORQUE_LIMIT)))
        return True

    def _apply_joint_targets(self, action):
        joints = [*action[:7], *action[8:15], *action[16:20]]
        self.robot.set_joints(dict(zip(BODY_JOINTS, joints)))
        self.robot.set_gripper("left", action[7])
        self.robot.set_gripper("right", action[15])
        self.robot.drive(action[20:])
        return True

    def _apply_hand_targets(self, action):
        in_reach = True
        for side, hand in zip(SIDES, action[:20].reshape(2, 10)):
            in_reach &= self.robot.set_hand(
                side, hand[:3], _rotation_from_columns(hand[3:6], hand[6:9])
            )
            self.robot.set_gripper(side, hand[9])
        self.robot.arm_stiffness = np.clip(action[20:22], 0, 1)
        self.robot.drive(action[22:25])
        self.robot.set_joints(dict(zip(BODY_JOINTS[14:], action[25:])))
        return in_reach

    # ---- what the robot knows ----
    def observe(self):
        robot, qpos = self.robot, self.data.qpos
        body_joints = qpos[robot.body_qpos]
        jaws = qpos[robot.jaw_qpos].sum(1)
        hands = []
        for side in SIDES:
            position, rotation = robot.hand_pose(side, "carriage")
            hands += [position, rotation[:, 0], rotation[:, 1]]

        observation = {
            "joint_pos": np.concatenate([body_joints[:14], jaws, body_joints[14:]]),
            "joint_vel": robot.motor_speeds()[:20],
            "joint_torque": robot.motor_torque[:20],
            "hand_pose": np.concatenate(hands),
            "base": np.concatenate([robot.base_pose(), robot.base_speed]),
        }
        if self.tells_objects:
            observation["objects"] = np.concatenate(
                [self.data.joint(name).qpos for name in self.bodies]
            )
        observation = {name: value.astype(np.float32) for name, value in observation.items()}
        return observation | self.look(self.cameras)

    def look(self, names, kind="rgb"):
        """{camera: picture} for the named cameras. kind: "rgb" or "depth"."""
        for size in {CAMERAS[name] for name in names} - self.renderers.keys():
            self.renderers[size] = Camera(self.model, size)
        return {name: self.renderers[CAMERAS[name]].shoot(self.data, name, kind) for name in names}

    # ---- goals ----
    def holder(self, name):
        """Which hand holds the object, or None: both finger pads must touch it."""
        body = self.model.body(name).id
        contacts = self.model.geom_bodyid[self.data.contact.geom]
        touching = contacts[(contacts == body).any(1)].ravel()
        touching = {self.model.body(int(i)).name for i in touching}
        for side in SIDES:
            letter = side[0].upper()
            if {f"jawL_{letter}", f"jawR_{letter}"} <= touching:
                return side
        return None

    def held_objects(self):
        """{hand: the object it holds}."""
        return {side: name for name in self.objects if (side := self.holder(name))}

    def is_at(self, name, place):
        """Is the object really in the bowl, or standing on the named surface, and let go?"""
        if self.holder(name):
            return False
        position = self.data.body(name).xpos
        bowl = self.data.body("bowl")
        from_bowl = position - bowl.xpos
        if place == "bowl":
            inside = np.hypot(*from_bowl[:2]) < 0.045 and 0 < from_bowl[2] < 0.08
            return bool(inside and bowl.xmat[8] > 0.9)

        surface = scene.SURFACES[place]
        over_surface = np.all(np.abs(scene.local(place, position)) < surface["half"])
        on_surface = over_surface and 0 < position[2] - surface["top"] < 0.1
        return bool(on_surface and np.hypot(*from_bowl[:2]) > 0.06)

    def info(self):
        holder = self.holder(self.object)
        if self.kind == "lift":
            height = self.data.body(self.object).xpos[2]
            success = height > self.start_height + 0.10 and holder is not None
        else:
            success = self.is_at(self.object, "bowl")
        return {"success": bool(success), "held": holder, "instruction": self.instruction}

    def reward(self, info):
        """Up to 1 for a hand near the object, 1 for holding it, up to 1 for bringing it to the bowl, and 10 for success."""
        position = self.data.body(self.object).xpos
        distance = min(np.linalg.norm(self.robot.hand_pose(side)[0] - position) for side in SIDES)
        reward = 1 - np.tanh(4 * distance) + (info["held"] is not None)
        if self.kind == "bowl" and info["held"]:
            to_bowl = position - self.data.body("bowl").xpos - (0, 0, 0.08)
            reward += 1 - np.tanh(4 * np.linalg.norm(to_bowl))
        return float(reward + 10 * info["success"])

    def render(self):
        return self.look(["room"])["room"]


def _rotation_from_columns(first, second):
    """A rotation matrix from its first two columns, made perpendicular and of unit length."""
    first = first / max(np.linalg.norm(first), 1e-6)
    second = second - first * (first @ second)
    second = second / max(np.linalg.norm(second), 1e-6)
    return np.stack([first, second, np.cross(first, second)], 1)


class Home(Tabletop):
    """Two rooms and a chore that needs both. Nothing in the observations says where the objects are: only the cameras can tell."""

    tells_objects = False

    def __init__(self, task="tidy", seconds=900, **options):
        super().__init__(task, seconds=seconds, **options)

    def setup(self, task):
        self.goals, self.instruction = CHORES[task]
        self.objects = list(self.goals)
        self.bodies = [*self.objects, "bowl"]
        self.object = self.objects[0]

    def start_surfaces(self):
        """Each object starts on a random surface that is not where it belongs."""
        surfaces = {}
        for name, place in self.goals.items():
            goal_surface = "dining table" if place == "bowl" else place
            others = [surface for surface in scene.SURFACES if surface != goal_surface]
            surfaces[name] = self.np_random.choice(others)
        return surfaces | {"bowl": "dining table"}

    def info(self):
        done = {name: self.is_at(name, place) for name, place in self.goals.items()}
        return {
            "success": all(done.values()),
            "done": done,
            "held": self.held_objects(),
            "instruction": self.instruction,
        }

    def reward(self, info):
        return float(np.mean(list(info["done"].values())) + 10 * info["success"])


class Kitchen(Home):
    """The dining room after dinner, a kitchen next door, and a robot vacuum going about its own business in both."""

    places = {
        "dining table": scene.PLACES["dining table"],
        **kitchen.PLACES,
        "robot vacuum": "roams both rooms",
    }
    aside = {"vac_x": 30}
    RUB_DISTANCE = 0.12  # how far the sponge must slide over a smear to lift it, m

    def __init__(self, task="clean_up", **options):
        super().__init__(task, **options)
        self.plates = [name for name in self.objects if name.startswith("plate")]
        self.smears = {plate: self._smear_ids(plate) for plate in self.plates}
        self.vacuum_dofs = self.model.joint("vac_x").dofadr[0] + np.arange(3)

    def _smear_ids(self, plate):
        """Indices of a plate's smears among MuJoCo's motion-capture bodies."""
        bodies = [self.model.body(f"dirt_{plate}_{i}").id for i in range(len(kitchen.SMEAR_SPOTS))]
        return self.model.body_mocapid[bodies]

    def setup(self, task):
        self.goals, self.instruction = KITCHEN[task]
        self.objects = [*self.goals]
        if "plate_1" in self.goals:
            self.objects.append("sponge")
        self.bodies = self.objects
        self.object = self.objects[0]

    def build(self, looks):
        return kitchen.build(self.objects, looks)

    # ---- episode ----
    def place_objects(self):
        """Lay the table for two, with the things to clear up in a row behind the plates."""
        rng = self.np_random
        layout = self._table_layout(rng)
        for name in self.objects:
            joint = self.data.joint(name)
            if name == "sponge":
                x, y = rng.uniform(-4.36, -4.28), rng.uniform(-1.76, -1.70)
                joint.qpos = [x, y, kitchen.WORKTOP + 0.001, *scene.yaw(rng.uniform(70, 110))]
                continue

            depth, sideways, turn = layout[name]
            is_cutlery = turn == 180
            depth = depth + rng.uniform(-0.006, 0.006) + self._depth_scatter(name, rng)
            sideways += rng.uniform(-0.03, 0.03) * (0.3 if is_cutlery else 1)
            position = scene.spot("dining table", depth, sideways)
            half_height = scene.size(name)[2] / 2 if name in kitchen.SCANNED else 0
            height = scene.SURFACES["dining table"]["top"] + 0.001 + half_height
            joint.qpos = [*position, height, *scene.yaw(turn + rng.uniform(-12, 12))]

        self._start_vacuum(rng)
        self.rubbed = {plate: np.zeros(len(kitchen.SMEAR_SPOTS)) for plate in self.plates}
        self.sponge_on_plate = {}  # where the sponge last touched each plate, seen from the plate

    @staticmethod
    def _table_layout(rng):
        """{name: (depth in from the table's edge, metres to the left, turn in degrees)}."""
        row = rng.permutation([-0.42, -0.21, 0, 0.21, 0.42])
        plate_sides = rng.permutation([-1, 1])
        cutlery_sides = rng.permutation([-1, 1])
        layout = {f"plate_{i + 1}": (0.116, 0.30 * plate_sides[i], 0) for i in range(2)}
        for i, name in enumerate(("fork", "spoon")):
            layout[name] = (0.15, 0.065 * cutlery_sides[i], 180)
        for i, name in enumerate(("mug", "milk_can", "salt_box", "tin_can", "paper")):
            layout[name] = (0.35, row[i], rng.uniform(-180, 180))
        return layout

    @staticmethod
    def _depth_scatter(name, rng):
        """Extra scatter towards or away from the edge, m. Plates get none, but still use up the random draw."""
        scale = 0 if name.startswith("plate") else 1
        return scale * rng.uniform(-0.02, 0.02)

    def _start_vacuum(self, rng):
        self.data.joint("vac_x").qpos = rng.uniform(-5, -3)
        self.data.joint("vac_y").qpos = rng.uniform(-0.6, 0.6)
        self.data.joint("vac_turn").qpos = rng.uniform(-3, 3)
        self.vacuum_backing_for = 0.0  # s left of backing off
        self.vacuum_stuck_for = 0.0  # s without getting anywhere
        self.vacuum_new_heading = None  # rad, while it turns on the spot

    def run(self, seconds):
        for _ in range(max(1, round(seconds / TICK))):
            self._drive_vacuum(TICK)
            super().run(TICK)
            self._scrub_plates()

    def _drive_vacuum(self, dt):
        """The vacuum rolls straight until something stops it, backs off and picks a new way."""
        velocity = self.data.qvel[self.vacuum_dofs]
        heading = float(self.data.joint("vac_turn").qpos[0])
        speed_ahead = velocity[0] * np.cos(heading) + velocity[1] * np.sin(heading)

        roll, turn = 0.22, 0.0
        if self.vacuum_backing_for > 0:
            roll = -0.12
            self.vacuum_backing_for -= dt
            if self.vacuum_backing_for <= 0:
                side = self.np_random.choice([-1, 1])
                self.vacuum_new_heading = heading + side * self.np_random.uniform(1, 2.6)
        elif self.vacuum_new_heading is not None:
            error = self.vacuum_new_heading - heading
            roll, turn = 0.0, np.clip(4 * error, -1.8, 1.8)
            if abs(error) < 0.04:
                self.vacuum_new_heading = None
        else:
            self.vacuum_stuck_for = self.vacuum_stuck_for + dt if speed_ahead < 0.05 else 0
            if self.vacuum_stuck_for > 0.5:
                self.vacuum_stuck_for = 0
                self.vacuum_backing_for = 0.6

        wanted = [roll * np.cos(heading), roll * np.sin(heading), turn]
        force = np.array([80, 80, 1.0]) * (wanted - velocity)
        self.data.qfrc_applied[self.vacuum_dofs] = np.clip(force, [-12, -12, -0.6], [12, 12, 0.6])

    def _scrub_plates(self):
        """Smears follow their plate; a sponge sliding over one wears it away."""
        data = self.data
        touching = np.sort(self.model.geom_bodyid[data.contact.geom], 1)
        for plate, smear_ids in self.smears.items():
            body, sponge = data.body(plate), data.body("sponge")
            rotation = body.xmat.reshape(3, 3)
            spots = np.c_[kitchen.SMEAR_SPOTS, np.full(len(smear_ids), 0.0065)]

            if (touching == sorted((body.id, sponge.id))).all(1).any():
                sponge_position = (sponge.xpos - body.xpos) @ rotation
                if plate in self.sponge_on_plate:
                    slid = min(np.linalg.norm(sponge_position - self.sponge_on_plate[plate]), 0.02)
                    sponge_rotation = rotation.T @ sponge.xmat.reshape(3, 3)
                    covered = self._under_sponge((spots - sponge_position) @ sponge_rotation)
                    self.rubbed[plate][covered] += slid
                self.sponge_on_plate[plate] = sponge_position
            else:
                self.sponge_on_plate.pop(plate, None)

            is_left = self.rubbed[plate] < self.RUB_DISTANCE
            out_of_sight = (0, 0, -1)
            on_plate = body.xpos + spots @ rotation.T
            data.mocap_pos[smear_ids] = np.where(is_left[:, None], on_plate, out_of_sight)
            data.mocap_quat[smear_ids] = body.xquat

    def _under_sponge(self, points):
        """Which points, seen from the sponge, lie inside it or just below."""
        pad = self.model.geom("sponge")
        return np.all(np.abs(points - pad.pos) < pad.size + (0.003, 0.005, 0.0075), axis=1)

    # ---- goals ----
    def is_at(self, name, place):
        """Is the object where it belongs, let go, with doors shut and plates clean?"""
        if self.holder(name):
            return False
        body = self.data.body(name)
        x, y, z = body.xpos

        if place == "sink":
            left, right, back, front = kitchen.SINK
            return bool(left < x < right and back < y < front and z < kitchen.WORKTOP)

        if place == "bin":
            bin_x, bin_y, radius, height = kitchen.BIN
            return bool(np.hypot(x - bin_x, y - bin_y) < radius and z < height)

        if place == "cupboard":
            left, right, front = kitchen.LARDER
            inside = left < x < right and front < y and kitchen.LARDER_SHELVES[0] < z < 2.0
            return bool(inside) and self.is_shut("cupboard_left") and self.is_shut("cupboard_right")

        if place == "drawer":
            drawer = body.xpos - self.data.body("drawer").xpos
            inside = abs(drawer[0]) < 0.33 and -0.5 < drawer[1] < 0 and 0.69 < z < 0.82
            return bool(inside) and self.is_shut("drawer")

        # The rack: a plate stands on edge in it, and is clean.
        rack_x, rack_y = kitchen.RACK
        in_rack = abs(x - rack_x) < 0.25 and abs(y - rack_y) < 0.12 and z > kitchen.WORKTOP + 0.06
        on_edge = abs(body.xmat[8]) < 0.4
        return bool(in_rack and on_edge) and bool(np.all(self.rubbed[name] >= self.RUB_DISTANCE))

    def is_shut(self, joint):
        return bool(abs(self.data.joint(joint).qpos[0]) < 0.03)


def make(task, **options):
    """The environment that a task belongs to."""
    if task in KITCHEN:
        return Kitchen(task, **options)
    if task in CHORES:
        return Home(task, **options)
    return Tabletop(task, **options)


gym.register("Kestrel/Tabletop-v0", entry_point=Tabletop)
gym.register("Kestrel/Home-v0", entry_point=Home)
gym.register("Kestrel/Kitchen-v0", entry_point=Kitchen)
