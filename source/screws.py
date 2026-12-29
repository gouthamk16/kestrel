"""The screws of the robot: one part for each size, length and head, placed at every screwed joint.

fasteners.py works out where screws go from the holes in the parts, and writes that to screws.json. Run it again after
moving a hole. Threads are drawn at root size, like the tapped holes they sit in.
"""

import json
import os
from typing import NamedTuple

from components import part
from dsl import aim, cyl

PLACEMENTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "screws.json")
PREFIX = "SC-"  # of the part ids

ROOT_RADIUS = {2: 0.75, 3: 1.2, 4: 1.6, 5: 2.05, 6: 2.5}  # mm, for each M size
HEAD_RADIUS = 0.85  # of the M size
# Head heights, as shares of the M size.
HEAD_HEIGHTS = {"socket": 1.0, "low": 0.6, "countersunk": 0.5}
HEAD_NAMES = {
    "socket": "socket screw ISO 4762",
    "low": "low-head screw DIN 7984",
    "countersunk": "countersunk screw ISO 10642",
}


class Screw(NamedTuple):
    """One kind of screw. It is drawn with the seat of its head at z = 0 and its thread towards -z."""

    size: int  # 5 for M5
    length: int  # mm
    head: str


def part_id(screw):
    initial = {"socket": "", "low": "L", "countersunk": "C"}[screw.head]
    return f"{PREFIX}M{screw.size}x{screw.length}{initial}"


def is_screw(id):
    return id.startswith(PREFIX)


def shape(screw):
    size, length, head = screw
    height = HEAD_HEIGHTS[head] * size
    shank = cyl("z", 0, 0, ROOT_RADIUS[size], -length, 0, f"M{size} thread, drawn at root size")
    # A countersunk head sits in its countersink, which is drawn as a counterbore.
    bottom = -height if head == "countersunk" else 0
    return [shank, cyl("z", 0, 0, HEAD_RADIUS * size, bottom, bottom + height, "head")]


def facing(direction):
    """Euler angles that turn a screw's head towards this direction."""
    x, y, z = direction
    is_upright = abs(z) > 0.9
    across = (z, 0, -x) if is_upright else (-y, x, 0)
    return aim(direction, across)


def add_parts():
    """Add every screw in screws.json to the robot."""
    if not os.path.exists(PLACEMENTS):  # only before fasteners.py has first run
        return
    with open(PLACEMENTS) as file:
        kinds = json.load(file)
    for kind in kinds:
        screw = Screw(kind["size"], kind["length"], kind["head"])
        places = [
            (link, tuple(position), facing(direction))
            for link, position, direction in kind["places"]
        ]
        (link, position, turn), *others = places
        part(
            part_id(screw),
            f"M{screw.size} x {screw.length} {HEAD_NAMES[screw.head]}",
            "STEEL",
            link,
            shape(screw),
            loc=position,
            rot=turn,
            more=others,
            color="steel",
            make="buy",
        )
