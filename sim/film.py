"""Turns a run recorded with `server.py --record NAME` into a video at normal speed, thinking pauses and all.
Run: python film.py NAME out.mp4 [from to]   (seconds, to film only a part)"""

import json
import subprocess
import sys
from typing import NamedTuple

import cv2
import mujoco
import numpy as np

import env
import scene

WIDTH, HEIGHT, FPS = 1920, 1080, 30
INSET_WIDTH, INSET_HEIGHT = 480, 360  # of the robot's own cameras
INSET_X = WIDTH - 504
WHITE, AMBER = (255, 255, 255), (255, 205, 90)


# ---- recording ----
class Call(NamedTuple):
    """One tool call to the server."""

    time: float
    tool: str
    arguments: dict
    answer: dict


class Recording:
    """What `server.py --record` wrote: NAME.json, NAME.jsonl and NAME.qpos."""

    def __init__(self, name):
        with open(name + ".json") as file:
            self.task = json.load(file)["task"]
        with open(name + ".jsonl", encoding="utf-8") as file:
            self.calls = [Call(*json.loads(line)) for line in file]
        self.env = env.make(self.task)
        row = mujoco.mj_stateSize(self.env.model, env.RECORDED_STATE)
        states = np.fromfile(name + ".qpos", np.float32)
        self.states = states[: len(states) // row * row].reshape(-1, row)  # the last may be cut off
        self.times = self.states[:, 0]

    def show(self, time):
        """Put the simulation in the state it had at a time."""
        number = min(np.searchsorted(self.times, time), len(self.states) - 1)
        state = self.states[number].astype(float)
        model, data = self.env.model, self.env.data
        mujoco.mj_setState(model, data, state, env.RECORDED_STATE)
        mujoco.mj_forward(model, data)

    def calls_until(self, time):
        return [call for call in self.calls if call.time <= time]


# ---- picture ----
def write(image, words, x, y, size=0.8, color=WHITE):
    cv2.putText(image, words, (x, y), cv2.FONT_HERSHEY_DUPLEX, size, color, 1, cv2.LINE_AA)


def describe(call):
    arguments = ", ".join(f"{name}={value}" for name, value in call.arguments.items())
    return f"{call.tool}({arguments})"


class Film:
    def __init__(self, recording):
        self.recording = recording
        self.view = None  # the room camera in use
        self.hand = "right"  # the one whose camera is shown

    def frame(self, time):
        recording = self.recording
        recording.show(time)
        calls = recording.calls_until(time)
        self._choose_view()
        self.hand = next(
            (call.arguments["hand"] for call in reversed(calls) if "hand" in call.arguments),
            self.hand,
        )
        image = recording.env.look([self.view])[self.view]
        self._draw_inset(image, "head", "head camera", 24)
        wrist = f"wrist_{self.hand[0].upper()}"
        self._draw_inset(image, wrist, f"{self.hand} wrist camera", 408)
        self._draw_caption(image, time, calls)
        return image

    def _choose_view(self):
        """Film the room that the robot is in."""
        data, base = self.recording.env.data, self.recording.env.robot.base
        x = data.xpos[base][0]
        for view, (low, high) in scene.VIEWS.items():
            if low < x < high:
                self.view = view
                break
        if self.view != "room" and self.recording.task in env.KITCHEN:
            # The kitchen has work along both walls: film the one the robot faces.
            facing_left = data.xmat[base][3]
            limit = 0.3 if self.view == "kitchen" else -0.3
            self.view = "kitchen" if facing_left < limit else "store"

    def _draw_inset(self, image, camera, label, y):
        picture = cv2.resize(
            self.recording.env.look([camera])[camera],
            (INSET_WIDTH, INSET_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )
        right, bottom = INSET_X + INSET_WIDTH, y + INSET_HEIGHT
        image[y - 2 : bottom + 2, INSET_X - 2 : right + 2] = 255
        image[y:bottom, INSET_X:right] = picture
        write(image, label, INSET_X + 10, bottom - 14, 0.7)

    def _draw_caption(self, image, time, calls):
        """The clock and the last call, on a dark band."""
        band = image[HEIGHT - 116 : HEIGHT - 20, 24:1380]
        band[:] = band // 4
        seconds = int(time - self.recording.times[0])
        write(image, f"{seconds // 60:02d}:{seconds % 60:02d}", 44, HEIGHT - 56, 1.1)
        if calls:
            last = calls[-1]
            write(image, describe(last)[:84], 190, HEIGHT - 74)
            note = f"   {last.answer.get('note', '')}"[:70]
            text = f"call {len(calls)}, {time - last.time:.0f} s ago{note}"
            write(image, text, 190, HEIGHT - 38, 0.65, AMBER)


def start_encoder(path):
    """An ffmpeg process that takes raw frames and writes a video."""
    command = [
        *("ffmpeg", "-loglevel", "error", "-y"),
        *("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS)),
        *("-i", "-"),
        *("-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p"),
        *("-movflags", "+faststart", path),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def main():
    name, out = sys.argv[1:3]
    for camera in (*scene.VIEWS, "kitchen"):
        env.CAMERAS[camera] = (HEIGHT, WIDTH)
    recording = Recording(name)
    start, end = recording.times[[0, -1]]
    if len(sys.argv) > 3:
        first = recording.times[0]
        start, end = (float(seconds) + first for seconds in sys.argv[3:5])

    film = Film(recording)
    encoder = start_encoder(out)
    for time in np.arange(start, end, 1 / FPS):
        encoder.stdin.write(film.frame(time).tobytes())
    encoder.stdin.close()
    encoder.wait()
    print(f"{end - start:.0f} s filmed")


if __name__ == "__main__":
    main()
