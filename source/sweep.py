"""Prepares link meshes and runs the collision sweeps in parallel background Blender processes."""

import json
import os
import subprocess
import sys
from dataclasses import replace

import numpy as np

import build
import robot
import screws

BLENDER = os.environ.get(
    "BLENDER_BIN", "C:/Program Files/Blender Foundation/Blender 4.5/blender.exe"
)
# Cables, flexible or concentric running fits, and what sits inside its holes.
SKIPPED = ("W-", "CH-", "BL-", "BR-", "EL-SLIP", "SP-STRIP", screws.PREFIX)
SHRINK = 0.2  # mm
JOBS = ["j1", "j3", "j45", "j67a", "j67b", "misc"]
OUTPUT = "../analysis/joint_sweeps.json"


def shrunk(vertices, triangles):
    """Pull every surface in a little, so bolted faces that merely touch are not reported."""
    a, b, c = (vertices[triangles[:, corner]] for corner in range(3))
    face_normals = np.cross(b - a, c - a)
    normals = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(normals, triangles[:, corner], face_normals)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return vertices - SHRINK * normals / np.maximum(lengths, 1e-9)


def link_meshes(solids):
    """{link: (vertices, triangles)} in link frames, from all the parts that can collide."""
    links = {}
    for instance in build.instances():
        part = instance.part
        if part.id.startswith(SKIPPED) or part.id == "TS-10":
            continue
        solid = solids[part.id]
        vertices = instance.in_frame(shrunk(solid.vertices, solid.triangles))
        triangles = solid.triangles[:, ::-1] if instance.mirrored else solid.triangles
        no_mesh = (np.empty((0, 3)), np.empty((0, 3), int))
        link_vertices, link_triangles = links.get(instance.frame, no_mesh)
        links[instance.frame] = (
            np.vstack([link_vertices, vertices]),
            np.vstack([link_triangles, triangles + len(link_vertices)]),
        )
    return links


def remove_output_pins(solids):
    """Output pins turn with the joint, the rest of the motor does not."""
    for part in robot.ALL_PARTS:
        steps = [op for op in part.ops if "stands" not in op.label]
        if len(steps) < len(part.ops):
            without_pins = replace(part, id=part.id + "-nopins", ops=steps)
            build.solve(without_pins)
            solid = solids[part.id]
            solid.vertices, solid.triangles = build.load_mesh(without_pins.id)


def run_blender(jobs, meshes_path):
    """Run sweep_blender.py once per job, all at the same time. Returns their results in one dict."""
    processes = []
    for job in jobs:
        output = os.path.join(build.WORK_DIR, f"sweep_{job}.json")
        command = [
            *(BLENDER, "-b", "--factory-startup", "--python-exit-code", "1"),
            *("--python", "sweep_blender.py", "--", job, meshes_path, output),
        ]
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        processes.append((job, output, process))

    results = {}
    for job, output, process in processes:
        text = process.communicate()[0]
        if process.returncode:
            print(job, "FAILED", text[-1200:])
            continue
        with open(output) as file:
            results.update(json.load(file))
    return results


def report(results):
    for sweep, rows in results.items():
        if len(rows[0]) == 2:
            print(sweep, "collides at", [value for value, hit in rows if hit])
    if "j45" in results:
        rows = results["j45"]
        for j4 in sorted({row[0] for row in rows}):
            print("j4", j4, "blocked j5:", [j5 for angle, j5, hit in rows if angle == j4 and hit])
    if "j67a" in results:
        rows = results["j67a"] + results["j67b"]
        for j6 in sorted({row[0] for row in rows}):
            blocked = {j7 for angle, j7, _, hit in rows if angle == j6 and hit}
            print("j6", j6, "blocked j7:", sorted(blocked))


def main():
    solids = build.build()
    remove_output_pins(solids)
    meshes_path = os.path.join(build.WORK_DIR, "links.npz")
    np.savez(meshes_path, data=dict(mesh=link_meshes(solids)))
    results = run_blender(sys.argv[1:] or JOBS, meshes_path)
    with open(OUTPUT, "w") as file:
        json.dump(results, file)
    report(results)


if __name__ == "__main__":
    main()
