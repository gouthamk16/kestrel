"""Path-traced stills of any simulation moment, made by the installed Blender in the background. Nothing is saved as a .blend."""

import json
import os
import subprocess
import tempfile

import mujoco
import numpy as np

import scene

HERE = os.path.dirname(os.path.abspath(__file__))
BLENDER = os.environ.get("BLENDER", r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe")


def original_textures():
    """{texture name: path of the 4K original} for the colour and normal maps."""
    index = scene.index()
    all_maps = list(index["surfaces"].values())
    for part in index["parts"].values():
        all_maps += [mesh["maps"] for mesh in part["meshes"]]
    return {
        png: source for maps in all_maps for role, (png, source) in maps.items() if role != "orm"
    }


def export_materials(model):
    originals = original_textures()

    def texture_path(texture):
        png = model.texture(texture).name
        if png in originals:
            return os.path.join(HERE, originals[png])
        return os.path.join(HERE, "assets", "scans", png)

    materials = []
    for i in range(model.nmat):
        textures = {role: model.mat_texid[i, slot] for role, slot in scene.TEXTURE_ROLES.items()}
        materials.append(
            dict(
                rgba=model.mat_rgba[i].tolist(),
                metallic=float(model.mat_metallic[i]),
                roughness=float(model.mat_roughness[i]),
                repeat=model.mat_texrepeat[i].tolist(),
                maps={
                    role: texture_path(texture)
                    for role, texture in textures.items()
                    if texture >= 0
                },
            )
        )
    return materials


def export_mesh(model, mesh):
    """Vertices (v), faces (f), and normals (n) and texture coordinates (t) of every face corner."""

    def rows(array, start, count):
        return array[start[mesh] : start[mesh] + count[mesh]]

    faces = (model.mesh_faceadr, model.mesh_facenum)
    normals = rows(model.mesh_normal, model.mesh_normaladr, model.mesh_normalnum)
    arrays = {
        f"v{mesh}": rows(model.mesh_vert, model.mesh_vertadr, model.mesh_vertnum),
        f"f{mesh}": rows(model.mesh_face, *faces),
        f"n{mesh}": normals[rows(model.mesh_facenormal, *faces)],
    }
    if model.mesh_texcoordadr[mesh] >= 0:
        texcoords = rows(model.mesh_texcoord, model.mesh_texcoordadr, model.mesh_texcoordnum)
        arrays[f"t{mesh}"] = texcoords[rows(model.mesh_facetexcoord, *faces)]
    return arrays


def export_geoms(model, data):
    """Every visible shape, and the arrays of the meshes they use."""
    geoms, arrays = [], {}
    for geom in np.flatnonzero(model.geom_group < 3):
        kind = mujoco.mjtGeom(model.geom_type[geom])
        mesh = int(model.geom_dataid[geom]) if kind == mujoco.mjtGeom.mjGEOM_MESH else -1
        transform = np.eye(4)
        transform[:3, :3] = data.geom_xmat[geom].reshape(3, 3)
        transform[:3, 3] = data.geom_xpos[geom]
        geoms.append(
            dict(
                kind=kind.name.removeprefix("mjGEOM_").lower(),
                size=model.geom_size[geom].tolist(),
                T=transform.tolist(),
                mesh=mesh,
                mat=int(model.geom_matid[geom]),
                rgba=model.geom_rgba[geom].tolist(),
            )
        )
        if mesh >= 0 and f"v{mesh}" not in arrays:
            arrays |= export_mesh(model, mesh)
    return geoms, arrays


def export_suns(model, data):
    directional = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    return [
        dict(dir=data.light_xdir[i].tolist(), colour=model.light_diffuse[i].tolist())
        for i in range(model.nlight)
        if model.light_type[i] == directional
    ]


def export_camera(model, data, name):
    camera = model.camera(name).id
    return dict(
        pos=data.cam_xpos[camera].tolist(),
        rot=data.cam_xmat[camera].reshape(3, 3).tolist(),
        fovy=float(model.cam_fovy[camera]),
    )


def take(model, data, camera, out, size=(1600, 900), samples=192):
    """Photograph the current state from a named camera into a PNG."""
    mujoco.mj_forward(model, data)
    geoms, arrays = export_geoms(model, data)
    room = scene.index()["room"]
    description = dict(
        geoms=geoms,
        mats=export_materials(model),
        suns=export_suns(model, data),
        room=dict(room, hdr=os.path.join(HERE, room["hdr"])),
        camera=export_camera(model, data, camera),
        size=size,
        samples=samples,
        out=os.path.abspath(out),
    )
    with tempfile.TemporaryDirectory() as folder:
        np.savez(os.path.join(folder, "mesh.npz"), **arrays)
        with open(os.path.join(folder, "scene.json"), "w") as file:
            json.dump(description, file)
        command = [
            *(BLENDER, "-b", "--factory-startup", "--python-exit-code", "1"),
            *("-P", os.path.join(HERE, "blender_photo.py"), "--", folder),
        ]
        result = subprocess.run(command, capture_output=True, text=True, errors="replace")
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout)[-1500:])
