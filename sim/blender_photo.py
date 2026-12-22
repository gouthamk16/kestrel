"""Runs inside Blender: rebuilds the scene that photo.py exported and renders it with Cycles."""
import json, math, os, sys
import bpy
import numpy as np
from mathutils import Matrix, Vector

tmp = sys.argv[-1]; S = json.load(open(os.path.join(tmp, "scene.json"))); A = np.load(os.path.join(tmp, "mesh.npz"))
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
scene = bpy.context.scene; linear = lambda c: [x/12.92 if x <= .04045 else ((x + .055)/1.055)**2.4 for x in c[:3]] + [1]


def material(m):
    mat = bpy.data.materials.new("m"); mat.use_nodes = True; N, L = mat.node_tree.nodes, mat.node_tree.links; p = next(n for n in N if n.type == "BSDF_PRINCIPLED"); p.inputs["Base Color"].default_value = linear(m["rgba"]); p.inputs["Metallic"].default_value = max(0, m["metallic"]); p.inputs["Roughness"].default_value = m["roughness"] if m["roughness"] >= 0 else .5
    if not m["maps"]: return mat
    uv, scale = N.new("ShaderNodeTexCoord"), N.new("ShaderNodeMapping"); scale.inputs["Scale"].default_value = (*m["repeat"], 1); L.new(uv.outputs["UV"], scale.inputs["Vector"])
    def tex(role): t = N.new("ShaderNodeTexImage"); t.image = bpy.data.images.load(m["maps"][role], check_existing=True); t.image.colorspace_settings.name = "sRGB" if role == "rgb" else "Non-Color"; L.new(scale.outputs["Vector"], t.inputs["Vector"]); return t.outputs["Color"]
    if "rgb" in m["maps"]: L.new(tex("rgb"), p.inputs["Base Color"])
    if "normal" in m["maps"]: n = N.new("ShaderNodeNormalMap"); L.new(tex("normal"), n.inputs["Color"]); L.new(n.outputs["Normal"], p.inputs["Normal"])
    if "orm" in m["maps"]: s = N.new("ShaderNodeSeparateColor"); L.new(tex("orm"), s.inputs["Color"]); L.new(s.outputs["Green"], p.inputs["Roughness"]); L.new(s.outputs["Blue"], p.inputs["Metallic"])
    return mat


def shape(g):
    k, z = g["kind"], g["size"]
    if k == "mesh":
        i = g["mesh"]; me = bpy.data.meshes.new("mesh"); me.from_pydata(A[f"v{i}"].tolist(), [], A[f"f{i}"].tolist())
        if f"t{i}" in A: me.uv_layers.new().data.foreach_set("uv", (A[f"t{i}"].reshape(-1, 2)*[1, -1] + [0, 1]).ravel().astype(np.float32))
        me.polygons.foreach_set("use_smooth", [True]*len(me.polygons)); me.normals_split_custom_set(A[f"n{i}"].reshape(-1, 3).tolist()); return me
    if k == "ellipsoid": bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48); s = z
    elif k == "cylinder": bpy.ops.mesh.primitive_cylinder_add(vertices=96); s = (z[0], z[0], z[1])
    elif k == "plane": bpy.ops.mesh.primitive_plane_add(); s = (z[0], z[1], 1)
    elif k == "box": bpy.ops.mesh.primitive_cube_add(); s = z
    else: raise ValueError(f"no Blender shape for {k}")
    o = bpy.context.object; me = o.data; me.transform(Matrix.Diagonal((*s, 1))); bpy.data.objects.remove(o)
    if k == "ellipsoid": me.polygons.foreach_set("use_smooth", [True]*len(me.polygons))
    return me


mats = [material(m) for m in S["mats"]]; cache = {}
for g in S["geoms"]:
    key = g["mesh"] if g["mesh"] >= 0 else None; me = cache[key] if key in cache else shape(g)
    if key is not None: cache[key] = me
    o = bpy.data.objects.new("g", me); o.matrix_world = Matrix(g["T"]); scene.collection.objects.link(o); mat = mats[g["mat"]] if g["mat"] >= 0 else material(dict(rgba=g["rgba"], metallic=0, roughness=.6, maps={}))
    if not me.materials: me.materials.append(None)
    o.material_slots[0].link = "OBJECT"; o.material_slots[0].material = mat
for s in S["suns"]: l = bpy.data.lights.new("sun", "SUN"); l.energy, l.angle, l.color = 14, .012, s["colour"]; o = bpy.data.objects.new("sun", l); o.rotation_euler = Vector(s["dir"]).to_track_quat("-Z", "Y").to_euler(); scene.collection.objects.link(o)
world = bpy.data.worlds.new("room"); scene.world = world; world.use_nodes = True; N, L = world.node_tree.nodes, world.node_tree.links; e, turn, at = N.new("ShaderNodeTexEnvironment"), N.new("ShaderNodeMapping"), N.new("ShaderNodeTexCoord"); e.image = bpy.data.images.load(S["room"]["hdr"]); turn.inputs["Rotation"].default_value[2] = -math.radians(S["room"]["turn"]); bg = next(n for n in N if n.type == "BACKGROUND"); bg.inputs["Strength"].default_value = 2.4
L.new(at.outputs["Generated"], turn.inputs["Vector"]); L.new(turn.outputs["Vector"], e.inputs["Vector"]); tint = N.new("ShaderNodeVectorMath"); tint.operation = "MULTIPLY"; tint.inputs[1].default_value = S["room"]["gain"]; L.new(e.outputs["Color"], tint.inputs[0]); L.new(tint.outputs["Vector"], bg.inputs["Color"])
c = S["camera"]; cam = bpy.data.cameras.new("c"); cam.sensor_fit, cam.angle_y, cam.clip_start = "VERTICAL", math.radians(c["fovy"]), .01; o = bpy.data.objects.new("c", cam); o.matrix_world = Matrix.Translation(c["pos"]) @ Matrix(c["rot"]).to_4x4(); scene.collection.objects.link(o); scene.camera = o
r = scene.render; r.engine = "CYCLES"; r.resolution_x, r.resolution_y = S["size"]; r.filepath = S["out"]; r.image_settings.file_format = "PNG"; scene.cycles.samples, scene.cycles.use_denoising = S["samples"], True; scene.view_settings.view_transform = "AgX"
prefs = bpy.context.preferences.addons["cycles"].preferences; prefs.compute_device_type = "OPTIX"; prefs.get_devices()
for x in prefs.devices: x.use = x.type == "OPTIX"
scene.cycles.device = "GPU" if any(x.use for x in prefs.devices) else "CPU"; scene.cycles.denoising_use_gpu = scene.cycles.device == "GPU"; bpy.ops.render.render(write_still=True)
