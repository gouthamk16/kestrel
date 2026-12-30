"""Meshes made from formulas: softened boxes, turned profiles and swept bars.

Every shape is (vertices, normals, texture coordinates, triangles).
"""

import mujoco
import numpy as np


def add_to_spec(spec, name, vertices, normals, texcoords, faces):
    """Add a shape to a MuJoCo model as a mesh, unless it is there already. Returns its name."""
    if spec.mesh(name):
        return name
    vertices, normals, texcoords, faces = (
        np.asarray(a) for a in (vertices, normals, texcoords, faces)
    )

    # Wind every triangle so that it faces the way its normals point, and drop the empty ones.
    corners = vertices[faces]
    face_normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    is_flipped = np.einsum("ij,ij->i", face_normals, normals[faces].mean(1)) < 0
    faces = np.where(is_flipped[:, None], faces[:, ::-1], faces)
    has_area = np.linalg.norm(face_normals, axis=1) > 1e-12
    faces = faces[has_area].ravel().tolist()

    spec.add_mesh(
        name=name,
        uservert=vertices.ravel(),
        usernormal=normals.ravel(),
        usertexcoord=texcoords.ravel(),
        userface=faces,
        userfacenormal=faces,
        userfacetexcoord=faces,
        inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
        maxhullvert=60,
    )
    return name


def _quad(a, b, c, d):
    """Two triangles for a four-cornered face."""
    return [[a, b, c], [a, c, d]]


def block(low, high, tile=1.0, edge=0.002):
    """A box with softened edges, its texture at true scale. tile: metres per repeat of the texture."""
    low, high = np.array(low, float), np.array(high, float)
    edge = min(edge, (high - low).min() / 2.01)
    vertices, normals, texcoords, faces = [], [], [], []
    vertex_at = {}  # (axis of the face, corner of the box as three 0s and 1s) -> vertex number

    # Six flat faces, each drawn in from the edges of the box.
    for axis in range(3):
        across, along = [(1, 2), (0, 2), (0, 1)][axis]
        for end in (0, 1):
            for across_end, along_end in np.ndindex(2, 2):
                corner = np.zeros(3, int)
                corner[[axis, across, along]] = end, across_end, along_end
                point = np.zeros(3)
                point[axis] = (low, high)[end][axis]
                for k, k_end in ((across, across_end), (along, along_end)):
                    point[k] = (low[k] + edge, high[k] - edge)[k_end]
                vertex_at[axis, tuple(corner)] = len(vertices)
                vertices.append(point)
                normals.append(np.eye(3)[axis] * (2 * end - 1))
                texcoords.append((point[across] / tile, -point[along] / tile))
            faces += _quad(
                *(
                    vertex_at[axis, tuple(np.insert(ends, axis, end))]
                    for ends in ([0, 0], [1, 0], [1, 1], [0, 1])
                )
            )

    # Twelve bevels that join two faces along an edge.
    for a, b, along in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        for a_end, b_end in np.ndindex(2, 2):
            start, stop = np.zeros(3, int), np.zeros(3, int)
            start[[a, b, along]] = a_end, b_end, 0
            stop[[a, b, along]] = a_end, b_end, 1
            faces += _quad(
                vertex_at[a, tuple(start)],
                vertex_at[a, tuple(stop)],
                vertex_at[b, tuple(stop)],
                vertex_at[b, tuple(start)],
            )

    # Eight small triangles that close the corners.
    faces += [[vertex_at[axis, corner] for axis in range(3)] for corner in np.ndindex(2, 2, 2)]
    return vertices, normals, texcoords, faces


def lathe(profile, sides=56):
    """An outline (radius, height) turned about z, drawn from the underside round to the top. Corners sharper than 45 degrees stay crisp."""
    profile = np.array(profile, float)
    steps = np.diff(profile, axis=0)
    step_normals = np.stack([steps[:, 1], -steps[:, 0]], 1) / np.linalg.norm(steps, axis=1)[:, None]
    angles = np.linspace(0, 2 * np.pi, sides + 1)
    cos, sin = np.cos(angles), np.sin(angles)
    ones = np.ones(sides + 1)

    vertices, normals, texcoords, faces = [], [], [], []
    for i in range(len(steps)):
        for (radius, height), neighbour in ((profile[i], i - 1), (profile[i + 1], i + 1)):
            normal = step_normals[i]
            has_neighbour = 0 <= neighbour < len(steps)
            if has_neighbour and step_normals[i] @ step_normals[neighbour] > 0.7:
                normal = step_normals[i] + step_normals[neighbour]
            normal = normal / np.linalg.norm(normal)
            vertices += np.stack([radius * cos, radius * sin, height * ones], 1).tolist()
            normals += np.stack([normal[0] * cos, normal[0] * sin, normal[1] * ones], 1).tolist()
            texcoords += np.stack([angles, height * ones], 1).tolist()

        lower = 2 * i * (sides + 1)  # first vertex of this band's lower ring
        upper = lower + sides + 1
        for k in range(sides):
            faces.append([lower + k, lower + k + 1, upper + k])
            faces.append([lower + k + 1, upper + k + 1, upper + k])
    return vertices, normals, texcoords, faces


def sweep(path, half_width, half_thickness, side=(0, 1, 0), dish=0, sides=14):
    """An oval bar along a path. half_width runs along `side`, which the path is square to; dish: how far the edges curl up."""
    path = np.array(path, float)
    count = len(path)
    half_width, half_thickness, dish = (
        np.broadcast_to(np.asarray(v, float), count) for v in (half_width, half_thickness, dish)
    )
    tangents = np.gradient(path, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1)[:, None]
    side = np.array(side, float)
    up = np.cross(tangents, side)
    angles = np.linspace(0, 2 * np.pi, sides + 1)
    cos, sin = np.cos(angles), np.sin(angles)

    # Close both ends with an extra, nearly pointed ring.
    def with_ends(values, scale):
        return np.r_[values[0] * scale, values, values[-1] * scale]

    path = np.vstack([path[:1], path, path[-1:]])
    half_width = with_ends(half_width, 0.01)
    half_thickness = with_ends(half_thickness, 0.01)
    dish = with_ends(dish, 0)
    up = np.vstack([up[:1], up, up[-1:]])

    sideways = (half_width[:, None] * cos)[..., None] * side
    upwards = half_thickness[:, None] * sin + dish[:, None] * cos * cos
    vertices = path[:, None] + sideways + upwards[..., None] * up[:, None]

    normals = (cos / np.maximum(half_width, 1e-5)[:, None])[..., None] * side + (
        sin / np.maximum(half_thickness, 1e-5)[:, None]
    )[..., None] * up[:, None]
    normals[0], normals[-1] = -tangents[0], tangents[-1]
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)

    texcoords = np.stack(np.broadcast_arrays(angles / 6, np.arange(count + 2)[:, None] / 9), 2)

    ring, k = np.meshgrid(np.arange(count + 1), np.arange(sides), indexing="ij")
    corner = ring * (sides + 1) + k
    next_ring = corner + sides + 1
    faces = np.concatenate(
        [
            np.stack([corner, corner + 1, next_ring], 2),
            np.stack([corner + 1, next_ring + 1, next_ring], 2),
        ]
    )
    return (
        vertices.reshape(-1, 3),
        normals.reshape(-1, 3),
        texcoords.reshape(-1, 2),
        faces.reshape(-1, 3),
    )


def round_corners(points, radius=0.02):
    """A path with its corners rounded."""
    points = np.array(points, float)
    path = [points[0]]
    for before, corner, after in zip(points, points[1:], points[2:]):
        start = corner + radius * (before - corner) / np.linalg.norm(before - corner)
        end = corner + radius * (after - corner) / np.linalg.norm(after - corner)
        for t in np.linspace(0, 1, 6):
            path.append((1 - t) ** 2 * start + 2 * t * (1 - t) * corner + t * t * end)
    return np.array([*path, points[-1]])
