"""Turns every caster through a full circle and measures the smallest gap between the fork or wheel and the rest of the base."""

import json
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import trimesh

import build
import mobile_base

# The parts that swing below the deck.
SWINGING = ("CM-01", "CM-10", "CM-11", "CM-05", "CM-06", "CM-12", "RS06")
STEP = 6  # deg
OUTPUT = "../analysis/caster_sweep.json"


def corner_parts(corner):
    """World vertices of the parts that swing at one corner, and a collision scene of the rest of the base."""
    world = build.pose()
    swinging, still = [], trimesh.collision.CollisionManager()
    count = 0
    for instance in build.instances():
        part_id, frame = instance.part.id, instance.frame
        swings = frame in (f"steer{corner}", f"wheel{corner}") and part_id in SWINGING
        is_still = frame == "base" or frame.startswith("mount")
        if not swings and not is_still:
            continue
        vertices, triangles = build.load_mesh(part_id)
        vertices = build.placed_vertices(vertices, world, instance)
        if swings:
            swinging.append(vertices)
        else:
            mesh = trimesh.Trimesh(vertices, triangles, process=False)
            still.add_object(f"{part_id}.{frame}.{count}", mesh)  # the count keeps names unique
            count += 1
    return swinging, still


def sweep_corner(corner):
    swinging, still = corner_parts(corner)
    steer_axis = np.array([*mobile_base.STEER_AXES[corner], 0])
    hulls = [trimesh.convex.convex_hull(vertices - steer_axis) for vertices in swinging]

    smallest, at_angle, nearest = math.inf, None, None
    for angle in range(0, 360, STEP):
        transform = np.eye(4)
        transform[:3, :3] = build.axis_rotation((0, 0, 1), np.radians(angle))
        transform[:3, 3] = steer_axis
        for hull in hulls:
            gap, name = still.min_distance_single(hull, transform, return_name=True)
            if gap < smallest:
                smallest, at_angle, nearest = gap, angle, name

    from_axis = (np.vstack(swinging) - steer_axis)[:, :2]
    return dict(
        corner=corner,
        smallest_gap_mm=round(float(smallest), 1),
        at_deg=at_angle,
        to=nearest.rsplit(".", 1)[0],
        swing_radius_mm=round(float(np.hypot(*from_axis.T).max()), 1),
    )


def main():
    build.build()
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(sweep_corner, range(4)))
    print(*results, sep="\n")
    with open(OUTPUT, "w") as file:
        json.dump(results, file, indent=1)


if __name__ == "__main__":
    main()
