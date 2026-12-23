"""Turns a run recorded with `server.py --record NAME` into a video at normal speed, thinking pauses and all.
Run: python film.py NAME out.mp4 [from to]   (seconds, to film only a part)"""
import json, subprocess, sys
import cv2
import numpy as np
import mujoco
import env, scene

W, H, FPS = 1920, 1080, 30
name, out = sys.argv[1:3]; info = json.load(open(name + ".json")); calls = [json.loads(x) for x in open(name + ".jsonl", encoding="utf-8")]
env.CAMERAS.update(dict.fromkeys([*scene.VIEWS, "kitchen"], (H, W))); e = env.make(info["task"]); d = e.d
row = mujoco.mj_stateSize(e.m, env.SHOT); tape = np.fromfile(name + ".qpos", np.float32); tape = tape[:len(tape)//row*row].reshape(-1, row); t0, t1 = (float(x) + tape[0, 0] for x in sys.argv[3:5]) if len(sys.argv) > 3 else tape[[0, -1], 0]


def text(img, words, x, y, size=.8, colour=(255, 255, 255)): cv2.putText(img, words, (x, y), cv2.FONT_HERSHEY_DUPLEX, size, colour, 1, cv2.LINE_AA)

def inset(img, cam, label, y):
    pic = cv2.resize(e.look([cam])[cam], (480, 360), interpolation=cv2.INTER_AREA); img[y-2:y+362, W-506:W-22] = 255; img[y:y+360, W-504:W-24] = pic; text(img, label, W - 494, y + 346, .7)

def saying(call): return f"{call[1]}({', '.join(f'{k}={v}' for k, v in call[2].items())})"


pipe = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
side, view = "right", None
for t in np.arange(t0, t1, 1/FPS):
    mujoco.mj_setState(e.m, d, tape[min(np.searchsorted(tape[:, 0], t), len(tape) - 1)].astype(float), env.SHOT); mujoco.mj_forward(e.m, d); past = [c for c in calls if c[0] <= t]; x, ahead = d.xpos[e.robot.base][0], d.xmat[e.robot.base][3]
    view = next((v for v, (lo, hi) in scene.VIEWS.items() if lo < x < hi), view)
    if view != "room" and info["task"] in env.KITCHEN: view = "kitchen" if ahead < -.3 or view == "kitchen" and ahead < .3 else "store"      # the kitchen has work along both walls
    side = next((c[2]["hand"] for c in reversed(past) if "hand" in c[2]), side); img = e.look([view])[view]
    inset(img, "head", "head camera", 24); inset(img, f"wrist_{side[0].upper()}", f"{side} wrist camera", 408)
    img[H-116:H-20, 24:1380] = img[H-116:H-20, 24:1380]//4; s = int(t - tape[0, 0]); text(img, f"{s//60:02d}:{s%60:02d}", 44, H - 56, 1.1)
    if past: text(img, saying(past[-1])[:84], 190, H - 74); text(img, f"call {len(past)}, {t - past[-1][0]:.0f} s ago" + (f"   {past[-1][3].get('note', '')}"[:70]), 190, H - 38, .65, (255, 205, 90))
    pipe.stdin.write(img.tobytes())
pipe.stdin.close(); pipe.wait(); print(f"{t1 - t0:.0f} s filmed")
