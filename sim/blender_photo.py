"""Runs inside Blender: rebuilds the scene that photo.py exported and renders it with Cycles."""

import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

SUN_STRENGTH = 14
SUN_ANGLE = 0.012  # rad, how large it looks: softens the shadows
ROOM_STRENGTH = 2.4


# ---- materials ----
def linear(srgb):
    """An sRGB colour as linear RGBA."""
    return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in srgb[:3]] + [1]


def find_node(nodes, kind):
    return next(node for node in nodes if node.type == kind)


def make_material(look):
    material = bpy.data.materials.new("m")
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    shader = find_node(nodes, "BSDF_PRINCIPLED").inputs
    shader["Base Color"].default_value = linear(look["rgba"])
    shader["Metallic"].default_value = max(0, look["metallic"])
    shader["Roughness"].default_value = look["roughness"] if look["roughness"] >= 0 else 0.5
    maps = look["maps"]
    if not maps:
        return material

    coordinates = nodes.new("ShaderNodeTexCoord")
    repeat = nodes.new("ShaderNodeMapping")
    repeat.inputs["Scale"].default_value = (*look["repeat"], 1)
    links.new(coordinates.outputs["UV"], repeat.inputs["Vector"])

    def texture(role):
        node = nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(maps[role], check_existing=True)
        node.image.colorspace_settings.name = "sRGB" if role == "rgb" else "Non-Color"
        links.new(repeat.outputs["Vector"], node.inputs["Vector"])
        return node.outputs["Color"]

    if "rgb" in maps:
        links.new(texture("rgb"), shader["Base Color"])
    if "normal" in maps:
        normal_map = nodes.new("ShaderNodeNormalMap")
        links.new(texture("normal"), normal_map.inputs["Color"])
        links.new(normal_map.outputs["Normal"], shader["Normal"])
    if "orm" in maps:  # occlusion, roughness, metal
        channels = nodes.new("ShaderNodeSeparateColor")
        links.new(texture("orm"), channels.inputs["Color"])
        links.new(channels.outputs["Green"], shader["Roughness"])
        links.new(channels.outputs["Blue"], shader["Metallic"])
    return material


# ---- shapes ----
def make_mesh(number, arrays):
    mesh = bpy.data.meshes.new("mesh")
    mesh.from_pydata(arrays[f"v{number}"].tolist(), [], arrays[f"f{number}"].tolist())
    if f"t{number}" in arrays:
        texcoords = arrays[f"t{number}"].reshape(-1, 2) * [1, -1] + [0, 1]  # v runs the other way
        mesh.uv_layers.new().data.foreach_set("uv", texcoords.ravel().astype(np.float32))
    shade_smooth(mesh)
    mesh.normals_split_custom_set(arrays[f"n{number}"].reshape(-1, 3).tolist())
    return mesh


def shade_smooth(mesh):
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))


def make_primitive(kind, size):
    """One of MuJoCo's simple shapes, as a mesh of its own size."""
    if kind == "ellipsoid":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48)
        scale = size
    elif kind == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(vertices=96)
        scale = (size[0], size[0], size[1])
    elif kind == "capsule":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48)
        scale = (size[0], size[0], size[0])
    elif kind == "plane":
        bpy.ops.mesh.primitive_plane_add()
        scale = (size[0], size[1], 1)
    elif kind == "box":
        bpy.ops.mesh.primitive_cube_add()
        scale = size
    else:
        raise ValueError(f"no Blender shape for {kind}")
    added = bpy.context.object
    mesh = added.data
    mesh.transform(Matrix.Diagonal((*scale, 1)))
    bpy.data.objects.remove(added)
    if kind == "capsule":  # pull the two halves of the sphere apart
        for vertex in mesh.vertices:
            vertex.co.z += size[1] if vertex.co.z >= 0 else -size[1]
    if kind in ("ellipsoid", "capsule"):
        shade_smooth(mesh)
    return mesh


# ---- scene ----
def add_object(name, data):
    added = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(added)
    return added


def add_geoms(geoms, looks, arrays):
    materials = [make_material(look) for look in looks]
    meshes = {}  # shared by the geoms that use the same one
    for geom in geoms:
        number = geom["mesh"]
        if number < 0:
            mesh = make_primitive(geom["kind"], geom["size"])
        else:
            if number not in meshes:
                meshes[number] = make_mesh(number, arrays)
            mesh = meshes[number]
        added = add_object("g", mesh)
        added.matrix_world = Matrix(geom["T"])

        if geom["mat"] >= 0:
            material = materials[geom["mat"]]
        else:
            material = make_material(dict(rgba=geom["rgba"], metallic=0, roughness=0.6, maps={}))
        # The material goes on the object, because objects with different ones can share a mesh.
        if not mesh.materials:
            mesh.materials.append(None)
        added.material_slots[0].link = "OBJECT"
        added.material_slots[0].material = material


def add_sun(sun):
    light = bpy.data.lights.new("sun", "SUN")
    light.energy, light.angle, light.color = SUN_STRENGTH, SUN_ANGLE, sun["colour"]
    direction = Vector(sun["dir"]).to_track_quat("-Z", "Y")
    add_object("sun", light).rotation_euler = direction.to_euler()


def add_room_light(room):
    """Light everything with the panorama: turned, white balanced, then made stronger."""
    world = bpy.data.worlds.new("room")
    bpy.context.scene.world = world
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    background = find_node(nodes, "BACKGROUND")
    background.inputs["Strength"].default_value = ROOM_STRENGTH

    coordinates = nodes.new("ShaderNodeTexCoord")
    turn = nodes.new("ShaderNodeMapping")
    turn.inputs["Rotation"].default_value[2] = -math.radians(room["turn"])
    panorama = nodes.new("ShaderNodeTexEnvironment")
    panorama.image = bpy.data.images.load(room["hdr"])
    tint = nodes.new("ShaderNodeVectorMath")
    tint.operation = "MULTIPLY"
    tint.inputs[1].default_value = room["gain"]

    links.new(coordinates.outputs["Generated"], turn.inputs["Vector"])
    links.new(turn.outputs["Vector"], panorama.inputs["Vector"])
    links.new(panorama.outputs["Color"], tint.inputs[0])
    links.new(tint.outputs["Vector"], background.inputs["Color"])


def add_camera(view):
    camera = bpy.data.cameras.new("c")
    camera.sensor_fit = "VERTICAL"
    camera.angle_y = math.radians(view["fovy"])
    camera.clip_start = 0.01
    added = add_object("c", camera)
    added.matrix_world = Matrix.Translation(view["pos"]) @ Matrix(view["rot"]).to_4x4()
    bpy.context.scene.camera = added


def use_gpu_if_there_is_one():
    preferences = bpy.context.preferences.addons["cycles"].preferences
    preferences.compute_device_type = "OPTIX"
    preferences.get_devices()
    for device in preferences.devices:
        device.use = device.type == "OPTIX"
    has_gpu = any(device.use for device in preferences.devices)
    cycles = bpy.context.scene.cycles
    cycles.device = "GPU" if has_gpu else "CPU"
    cycles.denoising_use_gpu = has_gpu


def render(size, samples, path):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.filepath = path
    scene.render.image_settings.file_format = "PNG"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.view_settings.view_transform = "AgX"
    use_gpu_if_there_is_one()
    bpy.ops.render.render(write_still=True)


def main():
    folder = sys.argv[-1]
    with open(os.path.join(folder, "scene.json")) as file:
        description = json.load(file)
    arrays = np.load(os.path.join(folder, "mesh.npz"))

    for default_object in list(bpy.data.objects):
        bpy.data.objects.remove(default_object)
    add_geoms(description["geoms"], description["mats"], arrays)
    for sun in description["suns"]:
        add_sun(sun)
    add_room_light(description["room"])
    add_camera(description["camera"])
    render(description["size"], description["samples"], description["out"])


if __name__ == "__main__":
    main()
