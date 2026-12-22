"""Path-traced stills of any simulation moment, made by the installed Blender in the background. Nothing is saved as a .blend."""
import json, os, subprocess, tempfile
import mujoco
import numpy as np
import scene

HERE = os.path.dirname(os.path.abspath(__file__)); BLENDER = os.environ.get("BLENDER", r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe")



def take(m, d, camera, out, size=(1600, 900), samples=192):
    """Photograph the current state from a named camera into a PNG."""
    mujoco.mj_forward(m, d); arrays, geoms, mats, room = {}, [], [], scene.index()["room"]; full = {png: src for maps in [*scene.index()["surfaces"].values(), *(x["maps"] for p in scene.index()["parts"].values() for x in p["meshes"])] for r, (png, src) in maps.items() if r != "orm"}
    def path(t): png = m.texture(t).name; return os.path.join(HERE, full[png]) if png in full else os.path.join(HERE, "assets", "scans", png)      # colour and normals from the 4K originals
    for i in range(m.nmat): mats.append(dict(rgba=m.mat_rgba[i].tolist(), metallic=float(m.mat_metallic[i]), roughness=float(m.mat_roughness[i]), repeat=m.mat_texrepeat[i].tolist(), maps={r: path(t) for r, v in scene.ROLES.items() if (t := m.mat_texid[i, v]) >= 0}))
    for g in np.flatnonzero(m.geom_group < 3):
        mesh = int(m.geom_dataid[g]) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else -1; T = np.eye(4); T[:3, :3], T[:3, 3] = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        geoms.append(dict(kind=mujoco.mjtGeom(m.geom_type[g]).name[7:].lower(), size=m.geom_size[g].tolist(), T=T.tolist(), mesh=mesh, mat=int(m.geom_matid[g]), rgba=m.geom_rgba[g].tolist()))
        if mesh < 0 or f"v{mesh}" in arrays: continue
        v, f, n, t = (slice(a[mesh], a[mesh] + b[mesh]) for a, b in ((m.mesh_vertadr, m.mesh_vertnum), (m.mesh_faceadr, m.mesh_facenum), (m.mesh_normaladr, m.mesh_normalnum), (m.mesh_texcoordadr, m.mesh_texcoordnum)))
        arrays |= {f"v{mesh}": m.mesh_vert[v], f"f{mesh}": m.mesh_face[f], f"n{mesh}": m.mesh_normal[n][m.mesh_facenormal[f]]}
        if m.mesh_texcoordadr[mesh] >= 0: arrays[f"t{mesh}"] = m.mesh_texcoord[t][m.mesh_facetexcoord[f]]
    suns = [dict(dir=d.light_xdir[i].tolist(), colour=m.light_diffuse[i].tolist()) for i in range(m.nlight) if m.light_type[i] == mujoco.mjtLightType.mjLIGHT_DIRECTIONAL]; c = m.camera(camera).id
    with tempfile.TemporaryDirectory() as tmp:
        np.savez(os.path.join(tmp, "mesh.npz"), **arrays); json.dump(dict(geoms=geoms, mats=mats, suns=suns, room=dict(room, hdr=os.path.join(HERE, room["hdr"])), camera=dict(pos=d.cam_xpos[c].tolist(), rot=d.cam_xmat[c].reshape(3, 3).tolist(), fovy=float(m.cam_fovy[c])), size=size, samples=samples, out=os.path.abspath(out)), open(os.path.join(tmp, "scene.json"), "w"))
        r = subprocess.run([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "-P", os.path.join(HERE, "blender_photo.py"), "--", tmp], capture_output=True, text=True, errors="replace")
    if r.returncode: raise RuntimeError((r.stderr or r.stdout)[-1500:])
