"""What stands between the MCP tools and the controller: cameras with a real sensor's flaws, finding its own place on the house map, and moves that are checked against that map first.

Every move is a generator that sets targets and yields once per TICK, so the world's clock never has to wait for it.
"""

import cv2
import mujoco
import numpy as np

import scene
from control import ARM_SLICE, LIFT, SIDES, kinematics
from env import CAMERAS, HOME, TICK
from localize import DepthShot, MapMatcher, base_frame

# ---- cameras ----
# Usable depth of the RealSense D455 and D405, m.
RANGE = {"head": (0.4, 6.0), "wrist_L": (0.07, 0.6), "wrist_R": (0.07, 0.6)}
# ASSUMED depth noise at 1 m, growing with distance squared.
GRAIN = {"head": 0.0022, "wrist_L": 0.0068, "wrist_R": 0.0068}

# ---- moves ----
# What a move can keep busy, and its joints.
PARTS = {
    "left": range(7),
    "right": range(7, 14),
    "trunk": (14, 15),
    "head": (16, 17),
    "base": (),
}
WAIST = 15
BUMP = 0.09  # an arm joint this far behind its target has met something, rad: free moves reach .06
SQUEEZE = 1.6  # grip per newton of pull: holds down to a friction of 0.3
MAX_SQUEEZE = 140  # N
SLIPPED = 0.003  # fingers this close to their target opening hold nothing, m
TOUCH = 0.002  # fingertips may press this far into a surface to get hold of something flat, m
TURN = 1.2  # base turning speed, rad/s
CRAWL = 0.05  # slower than this, tyre friction would stall the wheels, m/s

# What to consider when a hand cannot reach: moves of the base, and lift heights, m.
BASE_STEPS = np.arange(-5, 6) / 10
LIFT_HEIGHTS = np.arange(0, 0.53, 0.13)


def first(clashes):
    """The first clash that is not empty, or an empty string."""
    return next(filter(None, clashes), "")


def grasp_frame(pitch, yaw, roll):
    """Hand rotation that approaches along (yaw, pitch down). The jaws close horizontally at roll 0 and up and down at a quarter turn."""
    return (
        kinematics.rot("z", yaw)
        @ kinematics.rot("y", pitch - np.pi / 2)
        @ kinematics.rot("z", roll)
    )


class Body:
    """Knows the house map and the robot's own readings. It never reads where the objects are, nor where the base really is."""

    def __init__(self, env, seed=0):
        self.env, self.robot, self.model = env, env.robot, env.model
        self.rng = np.random.default_rng(seed)
        self._read_model()
        self._assemble_cameras()
        self._empty_the_house()

        self.photos = {}  # the last depth shot from each camera, and where the base was
        self.moves = {}  # name: (parts it keeps busy, generator)
        self.news = []
        self.held = [False, False]

        # ASSUMED: whoever parked the robot was 3 cm and 1 deg off the mark.
        self.robot.start_dead_reckoning(self.rng.normal(0, (0.03, 0.03, 0.02)), self.rng)
        self.start("locate", ("head",), self.locate())
        self.finish()

    def _read_model(self):
        model = self.model
        self.is_robot = model.body_rootid == model.body_rootid[self.robot.base]
        self.is_robot[self.robot.cables.bodies] = True
        self.is_fixed = model.body_weldid == 0
        self.floor = model.geom("floor").id
        self.focal_length = {  # pixels
            name: CAMERAS[name][0] / 2 / np.tan(np.radians(model.camera(name).fovy[0] / 2))
            for name in RANGE
        }

    def _assemble_cameras(self):
        """ASSUMED: cameras sit 2 mm and 0.2 deg off the drawing."""
        self.camera_error = {}
        for name in RANGE:
            shift = self.rng.normal(0, 0.002, 3)
            tilt_x = kinematics.rot("x", self.rng.normal(0, 0.0035))
            tilt_y = kinematics.rot("y", self.rng.normal(0, 0.0035))
            self.camera_error[name] = shift, tilt_x @ tilt_y

    def _empty_the_house(self):
        """Set up a private copy of the world, the robot's map, with everything loose out of the way."""
        self.map = mujoco.MjData(self.model)
        for i, name in enumerate(self.env.bodies):
            self.map.joint(name).qpos = i, 0, -5, 1, 0, 0, 0
        for name, position in self.env.aside.items():
            self.map.joint(name).qpos = position
        self.empty_house = self.map.qpos.copy()

    def imagine(self, joints=None, step=(0, 0, 0)):
        """The mapped house with the robot where it believes it is, or a step ahead, to the left and round from there, and none of the loose objects."""
        robot, qpos = self.robot, self.map.qpos
        ahead, left, turn = step
        x, y, heading = robot.base_pose()
        cos, sin = np.cos(heading), np.sin(heading)

        qpos[:] = self.empty_house
        qpos[:7] = (
            x + cos * ahead - sin * left,
            y + sin * ahead + cos * left,
            0,
            *scene.yaw(np.degrees(heading + turn)),
        )
        for index in (robot.body_qpos, robot.jaw_qpos, robot.steer_qpos):
            qpos[index] = self.env.data.qpos[index]
        if joints is not None:
            qpos[robot.body_qpos] = joints
        mujoco.mj_kinematics(self.model, self.map)

    def _joints_now(self):
        """Measured joint positions, in the order of BODY_JOINTS."""
        return self.env.data.qpos[self.robot.body_qpos]

    # ---- moves over time ----
    def start(self, name, parts, move):
        """Begin a move. It takes over from any other that uses the same parts."""
        self.stop(parts)
        self.moves[name] = parts, move

    def stop(self, parts=tuple(PARTS)):
        """End every move that uses one of these parts, and hold its joints where they are."""
        overlapping = [name for name, (busy, _) in self.moves.items() if set(busy) & set(parts)]
        for name in overlapping:
            busy, move = self.moves.pop(name)
            move.close()
            self.news.append(f"{name}: stopped")
            joints = [joint for part in busy for joint in PARTS.get(part, ())]
            self.robot.goal[joints] = self._joints_now()[joints]
            if "base" in busy:
                self.robot.drive((0, 0, 0))

    def busy(self, *parts):
        """Whether a move is using any of these parts."""
        return any(set(busy) & set(parts) for busy, _ in self.moves.values())

    def tick(self):
        """Take every move one step further."""
        for name, (_, move) in list(self.moves.items()):
            try:
                next(move)
            except StopIteration as end:
                del self.moves[name]
                self.news.append(f"{name}: {end.value or 'done'}")
        for side in SIDES:
            self._keep_hold(side)

    def _keep_hold(self, side):
        """Squeeze in step with the pull on the hand, before what it holds can slide out."""
        hand = SIDES.index(side)
        if not self.held[hand]:
            return
        robot = self.robot
        pull = np.linalg.norm(robot.hand_load(side))
        if robot.opening(side) < robot.jaw_opening[hand] + SLIPPED:
            self.held[hand] = False
            self.news.append(f"{side} hand: lost what it held")
        elif robot.grip_force[hand] < min(SQUEEZE * pull, MAX_SQUEEZE):
            robot.set_gripper(side, robot.jaw_opening[hand], 1.25 * SQUEEZE * pull)
            self.news.append(f"{side} hand: {pull:.0f} N pull, gripping harder")

    def finish(self):
        """Run the world until every move is over."""
        while self.moves:
            self.tick()
            self.env.run(TICK)

    # ---- cameras ----
    def look(self, camera):
        """A colour picture. Its depth is kept for measure()."""
        self.photos[camera] = self.depth(camera), self.robot.base_pose()
        return self.env.look([camera])[camera]

    def measure(self, camera, pixels):
        """World points under pixels of the last picture from a camera, None where there is no reading."""
        shot, pose = self.photos[camera]
        origin, base_rotation = base_frame(pose)
        points = []
        for column, row in pixels:
            patch = shot.depth[max(row - 2, 0) : row + 3, max(column - 2, 0) : column + 3]
            readings = patch[patch > 0]
            if not len(readings):
                points.append(None)
                continue
            ray = self._pixel_rays(camera, np.array([row]), np.array([column]))[0]
            from_base = shot.rotation @ ray * np.median(readings) + shot.position
            points.append(base_rotation @ from_base + origin)
        return points

    def depth(self, camera):
        """A depth image with a real sensor's flaws, and where the camera was, seen from the base."""
        depth = self.env.look([camera], "depth")[camera]
        window = np.ones((3, 3))
        at_edge = cv2.dilate(depth, window) - cv2.erode(depth, window) > 0.02 + 0.02 * depth
        coarse = self.rng.normal(0, 1, (depth.shape[0] // 2, depth.shape[1] // 2))
        noise = cv2.resize(coarse, depth.shape[::-1]) * 1.5
        depth = depth + GRAIN[camera] * depth * depth * noise
        nearest, farthest = RANGE[camera]
        depth[at_edge | (depth < nearest) | (depth > farthest)] = 0
        return DepthShot(depth, *self._camera_from_base(camera))

    def _camera_from_base(self, camera):
        """Where a camera really sits, seen from the base: the drawing plus its assembly error."""
        self.imagine()
        mujoco.mj_camlight(self.model, self.map)
        drawn = self.map.cam(camera)
        drawn_rotation = drawn.xmat.reshape(3, 3)
        base_position = self.map.xpos[self.robot.base]
        base_rotation = self.map.xmat[self.robot.base].reshape(3, 3)
        shift, tilt = self.camera_error[camera]
        position = base_rotation.T @ (drawn.xpos + drawn_rotation @ shift - base_position)
        return position, base_rotation.T @ drawn_rotation @ tilt

    def _pixel_rays(self, camera, rows, columns):
        """Directions through pixels in the camera's own axes, one metre deep."""
        height, width = CAMERAS[camera]
        focal_length = self.focal_length[camera]
        return np.stack(
            [
                (columns + 0.5 - width / 2) / focal_length,
                -(rows + 0.5 - height / 2) / focal_length,
                -np.ones(len(columns)),
            ],
            1,
        )

    def locate(self):
        """Look left, right and ahead, then correct the base's place by matching depth to the house map."""
        shots = []
        for pan in (0.6, -0.6, 0):
            self.robot.set_joints(dict(head_pan=pan, head_tilt=0.62))
            for _ in range(23):
                yield
            shots.append(self.depth("head"))
        pose = self.match(shots)
        if pose is None:
            return "the view did not match the map; position unchanged"
        self.robot.reckoned_pose[:] = pose
        self.robot.parked_at = None

    def match(self, shots):
        """The base pose from which the head's depth images fit the house map best, or None."""

        def head_rays(rows, columns):
            return self._pixel_rays("head", rows, columns)

        cables = self.robot.cables
        matcher = MapMatcher(
            self.model, self.map, self.is_robot, cables, shots, head_rays, self.rng
        )
        self.imagine()
        cables.place(self.map)
        return matcher.match(self.robot.base_pose())

    # ---- checking against the map ----
    def clash(self, joints=None, step=(0, 0, 0)):
        """What the robot, with its joints there, would touch: the mapped house or itself. Empty when nothing. Doors and drawers move, so they do not count."""
        with_itself = self._self_clash(joints)
        if with_itself:
            return with_itself
        self.imagine(joints, step)
        mujoco.mj_collision(self.model, self.map)
        contact = self.map.contact
        bodies = self.model.geom_bodyid[contact.geom]
        is_robot, is_house = self.is_robot[bodies], self.is_fixed[bodies]
        clashes = (
            (is_robot[:, 0] & is_house[:, 1] | is_robot[:, 1] & is_house[:, 0])
            & (contact.geom != self.floor).all(1)
            & (contact.dist < -TOUCH)
        )
        if not clashes.any():
            return ""
        worst = clashes.argmax()
        part = self.model.body(bodies[worst][0 if is_robot[worst][0] else 1]).name
        x, y, z = contact.pos[worst]
        return f"{part} would touch the house at x {x:.2f}, y {y:.2f}, z {z:.2f}"

    def _self_clash(self, joints):
        """Which parts of the robot would come closer to each other than the controller lets them."""
        guard = self.robot.guard
        guard.set_fingers(self.env.data.qpos[self.robot.jaw_qpos].ravel())
        return guard.clash(self._joints_now() if joints is None else joints)

    def path_clash(self, start, end, step=(0, 0, 0)):
        """The first clash on the way between two sets of joint positions."""
        return first(
            self.clash(start + (end - start) * share, step) for share in np.linspace(1, 0, 15)
        )

    def drive_clash(self, x, y, heading):
        """The first clash on a straight drive to a floor position. The base turns as it rolls, so the corners swing out."""
        if self.clash():
            return ""  # already against something: let it get away
        offset = self.robot.seen_from_base((x, y, heading))
        distance = np.hypot(*offset[:2])
        speed = 0.8 * self.robot.max_base_speed
        duration = max(distance / speed, abs(offset[2]) / TURN)

        def step_after(t):
            ahead, left = offset[:2] * min(1, t * speed / max(distance, 1e-9))
            return ahead, left, np.clip(offset[2], -TURN * t, TURN * t)

        times = np.linspace(0, duration, int(duration / 0.06) + 2)[1:]
        return first(self.clash(step=step_after(t)) for t in times)

    # ---- planning a hand's way ----
    def plan_reach(self, side, point, pitch, heading, roll, arc):
        """Joint positions that take a hand to a world point, straight unless an arc is allowed. Returns (stops or None, why not)."""
        robot, arm = self.robot, ARM_SLICE[side]
        origin, axes = robot.body_pose(robot.carriage)
        position = axes.T @ (np.asarray(point) - origin)
        rolls = [roll]
        if abs(np.sin(roll)) > 0.5:  # turned on its side, the hand works either way up
            rolls.append(roll - np.copysign(np.pi, roll))
        rotations = [axes.T @ grasp_frame(pitch, heading, r) for r in rolls]

        solutions = [
            (joints, rotation)
            for rotation in rotations
            if (joints := robot.solve_arm(side, position, rotation)) is not None
        ]
        solutions.sort(key=lambda solution: np.abs(solution[0] - robot.goal[arm]).max())

        why = "out of reach"
        for joints, rotation in solutions:
            end = robot.goal.copy()
            end[arm] = joints
            stops = [end] if arc else self._straight_line(side, position, rotation)
            if stops is None:
                why = (
                    "in reach, but not in a straight line from here; go by way of another point, "
                    "or set arc=true if there is nothing loose nearby to knock over"
                )
                continue
            hit = self.path_clash(robot.goal, end) if arc else first(map(self.clash, stops))
            if not hit:
                return stops, ""
            why = f"on the way {hit}; go round by way of another point"
        return None, why + self._advise(side, position, rotations)

    def _straight_line(self, side, position, rotation):
        """Joint positions that take a hand straight to a pose in the carriage frame, or None if the arm cannot follow the line."""
        robot, arm = self.robot, ARM_SLICE[side]
        start_position, start_rotation = robot.hand_pose(side, "carriage")
        start_quat = scene.quat(start_rotation)
        turn = np.zeros(3)
        mujoco.mju_subQuat(turn, scene.quat(rotation), start_quat)
        distance = np.linalg.norm(position - start_position)
        count = int(np.ceil(max(distance / 0.02, np.linalg.norm(turn) / 0.1, 1)))

        stops = [robot.goal]
        for share in np.arange(1, count + 1) / count:
            quat, matrix = start_quat.copy(), np.zeros(9)
            mujoco.mju_quatIntegrate(quat, turn, share)
            mujoco.mju_quat2Mat(matrix, quat)
            joints = stops[-1].copy()
            solution = robot.solve_arm(
                side,
                start_position + (position - start_position) * share,
                matrix.reshape(3, 3),
                joints[arm],
            )
            # A jump means the elbow would have to flip on the way.
            if solution is None or np.abs(solution - joints[arm]).max() > 0.5:
                return None
            joints[arm] = solution
            stops.append(joints)
        return stops[1:]

    def _advise(self, side, position, rotations):
        """The smallest change of lift height and base position from which a hand could swing to a pose."""
        robot, arm = self.robot, ARM_SLICE[side]
        height_now = robot.goal[LIFT]
        waist = kinematics.rot("z", robot.goal[WAIST])
        x, y, heading = robot.base_pose()
        cos, sin = np.cos(heading), np.sin(heading)

        changes = [
            (ahead, left, height)
            for ahead in BASE_STEPS
            for left in BASE_STEPS
            for height in (height_now, *LIFT_HEIGHTS)
        ]
        changes.sort(key=lambda c: np.hypot(c[0], c[1]) + 0.5 * abs(c[2] - height_now))

        for ahead, left, height in changes:
            for rotation in rotations:
                shifted = position - waist.T @ (ahead, left, height - height_now)
                solution = robot.solve_arm(side, shifted, rotation)
                if solution is None:
                    continue
                start = robot.goal.copy()
                start[LIFT] = height
                end = start.copy()
                end[arm] = solution
                if self.path_clash(start, end, (ahead, left, 0)):
                    continue
                if (ahead, left, height) == (0, 0, height_now):
                    return ". From here an arc would do it"
                return (
                    f". It would be in reach with the lift at {height:.2f} and the base at "
                    f"x {x + cos * ahead - sin * left:.2f}, y {y + sin * ahead + cos * left:.2f}"
                )
        return ". No lift height or base position within 0.5 m helps; try another pitch or heading"

    def plan_swing(self, side, x, y, angle):
        """Joint positions that carry a hand round an upright axis, as with a door on its hinge. The wrist turns as the arm needs, trying other ways out of a dead end.

        Returns (stops, what is missing).
        """
        robot, arm = self.robot, ARM_SLICE[side]
        origin, axes = robot.body_pose(robot.carriage)
        start_position, start_rotation = robot.hand_pose(side)
        axis = np.array([x, y, start_position[2]])
        angles = np.linspace(0, angle, int(np.ceil(abs(angle) / 0.05)) + 1)
        last = len(angles) - 1

        # A depth-first search over (angle number, wrist turn in twentieths of a rad).
        best, seen = [], set()
        to_try = [(0, 0, robot.goal.copy(), [])]  # number, wrist turn, joints, stops on the way
        while to_try and len(best) < last:
            number, wrist_turn, joints, stops = to_try.pop()
            best = max(best, stops, key=len)
            if number == last or (number, wrist_turn) in seen:
                continue
            seen.add((number, wrist_turn))

            next_angle = angles[number + 1]
            carried = axis + kinematics.rot("z", next_angle) @ (start_position - axis)
            position = axes.T @ (carried - origin)
            wrist_turns = sorted(
                range(wrist_turn - 2, wrist_turn + 3),
                key=lambda t: -abs(t / 20 - next_angle / 2),  # the last one pushed is tried first
            )
            for next_turn in wrist_turns:
                rotation = axes.T @ kinematics.rot("z", next_turn / 20) @ start_rotation
                solution = robot.solve_arm(side, position, rotation, joints[arm])
                if solution is None or np.abs(solution - joints[arm]).max() > 0.35:
                    continue
                next_joints = joints.copy()
                next_joints[arm] = solution
                if not self.clash(next_joints):
                    to_try.append((number + 1, next_turn, next_joints, [*stops, next_joints]))

        if len(best) == last:
            return best, ""
        return best, f"only the first {abs(angles[len(best)]):.2f} rad are possible from here"

    # ---- moving ----
    def go(self, *stops, speed=1.0):
        """Smooth, coordinated move through sets of joint positions at a share of the mode's speed. An arm that meets something stops there."""
        robot = self.robot
        waypoints = np.array([robot.goal, *stops])
        # Which joints are its own is settled here, before another move can shift them.
        moving = np.ptp(waypoints, axis=0) > 1e-6
        moving_arms = moving & (np.arange(18) < LIFT)

        top_speed = robot.max_joint_speed * np.clip(speed, 0.1, 1) * 0.6
        top_speed[LIFT] = robot.max_lift_speed * 0.8
        leg_times = np.abs(np.diff(waypoints, axis=0) / top_speed).max(1)
        times = np.r_[0, np.cumsum(leg_times)]
        return self._follow(waypoints, times, moving, moving_arms)

    def _follow(self, waypoints, times, moving, moving_arms):
        """The move that go() plans."""
        if not moving.any():
            return
        robot = self.robot
        ticks = int(np.ceil(max(0.3, 1.5 * times[-1]) / TICK))
        ticks_behind = ticks_held = 0
        for share in np.r_[np.arange(1, ticks + 1) / ticks, np.ones(6)]:
            now = times[-1] * share * share * (3 - 2 * share)  # start and stop gently
            robot.goal[moving] = [np.interp(now, times, joint) for joint in waypoints.T[moving]]
            yield

            is_held = (robot.held_joints & moving).any()
            ticks_held = ticks_held + 1 if is_held else 0
            if ticks_held > 2:
                why = robot.held_back
                robot.goal[moving] = robot.reference[moving]
                return f"stopped: {why}"

            joints = self._joints_now()
            bumped = moving_arms.any() and (
                np.abs(robot.reference - joints)[moving_arms].max() > BUMP
            )
            ticks_behind = ticks_behind + 1 if bumped else 0
            if ticks_behind > 2:
                robot.goal[moving] = robot.reference[moving] = joints[moving]
                robot.reference_speed[moving] = 0
                return "met something and stopped"

    def grip(self, side, opening, force):
        """Set the fingers going and wait until they are still."""
        robot = self.robot
        hand = SIDES.index(side)
        self.held[hand] = False
        robot.set_gripper(side, opening, force)
        for tick in range(75):
            yield
            finger_speed = np.abs(self.env.data.qvel[robot.jaw_dof[hand]]).max()
            if tick > 8 and finger_speed < 0.002:
                break
        gap = robot.opening(side)
        if gap < opening + SLIPPED:
            return
        self.held[hand] = True
        if not self.busy(side):
            # Something fixed, like a door handle, pulls the hand to itself: settle there.
            arm = PARTS[side]
            robot.goal[arm] = self._joints_now()[arm]
        return f"holding something {1000 * gap:.0f} mm wide"

    def push(self, torques, seconds):
        """Drive motors directly for a while."""
        self.robot.set_torques(torques)
        try:
            for _ in range(round(seconds / TICK)):
                yield
        finally:
            self.robot.release()

    def home(self):
        """Raise the lift if it is low, bring the arms in, then settle at the ready height when that is clear. Gently, if a hand is full."""
        speed = 0.4 if any(self.held) else 1
        raised = self.robot.goal.copy()
        raised[LIFT] = max(raised[LIFT], HOME[LIFT])
        arms_in = np.r_[HOME[:LIFT], raised[LIFT:]]

        hit = yield from self.go(raised, speed=speed)
        if not hit:
            hit = yield from self.go(arms_in, speed=speed)
        if not hit and not self.path_clash(arms_in, HOME):
            hit = yield from self.go(HOME, speed=speed)
        return hit

    def roll(self, twist, seconds):
        """Roll the base at a set speed for a while."""
        self.robot.drive(twist)
        for _ in range(round(seconds / TICK)):
            yield
        yield from self.halt()

    def halt(self):
        """Stop the base and wait until it stands."""
        self.robot.drive((0, 0, 0))
        for _ in range(25):
            yield

    def drive_to(self, x, y, heading):
        """Roll the base in a straight line to a floor position."""
        robot = self.robot
        target = (x, y, heading)
        closest, ticks_stuck = np.inf, 0
        for _ in range(1000):
            offset = robot.seen_from_base(target)
            distance, turn = np.hypot(*offset[:2]), abs(offset[2])
            is_far, is_turned = distance > 0.008, turn > 0.015

            remaining = distance + 0.3 * turn
            ticks_stuck = 0 if remaining < closest - 0.002 else ticks_stuck + 1
            closest = min(closest, remaining)
            if not (is_far or is_turned) or ticks_stuck > 80:
                break  # there, or no closer for 1.6 s: something is in the way

            speed = np.clip(2 * distance, CRAWL * is_far, 0.8 * robot.max_base_speed)
            turn_rate = np.clip(2.5 * turn, CRAWL * 2 * is_turned, TURN)
            ahead, left = offset[:2] * speed / max(distance, 1e-9)
            robot.drive([ahead, left, np.copysign(turn_rate, offset[2])])
            yield

        yield from self.halt()
        if np.hypot(*robot.seen_from_base(target)[:2]) < 0.03:
            return "done"
        return "did not get there; something may be in the way. The wheels may have slipped, so locate before anything else"
