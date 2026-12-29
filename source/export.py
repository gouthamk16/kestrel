"""3D reference: jointed GLB, one STL per part, and a URDF with computed inertias."""
import json, os, struct
import xml.etree.ElementTree as ET
import numpy as np
import build as b, robot as rb, kinematics as k, performance as pf
from draw import COL

OUT = os.path.join("..", "reference"); C = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.]])        # Z-up to glTF Y-up
TCP = (0, 0, -rb.LT)
EFFORT = {j: (pf.MOTOR[m][1], pf.MOTOR[m][2]*pf.RPM) for j, m in dict(waist="RS04", head_pan="RS05", head_tilt="RS05", steer="RS02", drive="RS06").items()} | {"lift": (420, .96), "jaw": (140, .5)}   # belt and pinion caps, N and m/s


def limits(j):
    """(lower, upper, effort, speed) in SI for a joint name."""
    if j[-3:-1] == "_j": i = int(j[-1]) - 1; return (*k.LIMITS[i], pf.PEAK[i], pf.W0[i])
    if "_jaw_" in j: j = "jaw"
    if j in rb.RANGE: lo, hi = rb.RANGE[j]; s = .001 if j in ("lift", "jaw") else np.pi/180; return (lo*s, hi*s, *EFFORT[j])
    return (None, None, *EFFORT[j[:5]])


def quat(R):
    w = np.sqrt(max(0, 1 + np.trace(R)))/2
    if w > 1e-6: return [*(np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])/(4*w)), w]
    v = np.sqrt(np.maximum(0, (np.diag(R) + 1)/2)); i = v.argmax(); v = np.sign(R[i] + (R[i] == 0))*v; return [*v, 0.0]


def shaded(V, T, crease=35):
    """Split vertices so faces meeting at more than the crease angle keep a hard edge."""
    n = np.cross(V[T[:,1]] - V[T[:,0]], V[T[:,2]] - V[T[:,0]]); area = np.linalg.norm(n, axis=1); keep = area > 1e-9; T, n = T[keep], n[keep]; u = n/area[keep][:, None]
    _, vid = np.unique(np.round(V, 4), axis=0, return_inverse=True); vid = vid.ravel(); by = {}
    for f, t in enumerate(vid[T]):
        for v in t: by.setdefault(v, []).append(f)
    N = np.array([[(lambda g: n[g][u[g] @ u[f] > np.cos(np.radians(crease))].sum(0))(np.array(by[v])) for v in t] for f, t in enumerate(vid[T])]).reshape(-1, 3)
    P = V[T].reshape(-1, 3); N /= np.linalg.norm(N, axis=1)[:, None]; A, idx = np.unique(np.round(np.hstack([P, N]), 5), axis=0, return_inverse=True)
    return A[:, :3], A[:, 3:]/np.linalg.norm(A[:, 3:], axis=1)[:, None], idx.ravel()


def glb(mesh, path):
    J = dict(asset=dict(version="2.0", generator="KESTREL export.py"), scene=0, scenes=[dict(name="KESTREL", nodes=[0])], nodes=[], meshes=[], materials=[], accessors=[], bufferViews=[], buffers=[]); blob = bytearray()
    def acc(a, typ, comp, target):
        while len(blob) % 4: blob.append(0)
        J["bufferViews"].append(dict(buffer=0, byteOffset=len(blob), byteLength=a.nbytes, target=target)); blob.extend(a.tobytes()); d = dict(bufferView=len(J["bufferViews"]) - 1, componentType=comp, count=len(a), type=typ)
        if target == 34962 and typ == "VEC3": d.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        J["accessors"].append(d); return len(J["accessors"]) - 1
    mats = {}
    for c, v in COL.items():
        mats[c] = len(mats); J["materials"].append(dict(name=c, pbrMetallicRoughness=dict(baseColorFactor=[*(float(x)**2.2 for x in v), 1.0], metallicFactor=.6 if c in ("alu", "steel") else 0.0, roughnessFactor=.45)))
    ids = {}
    for p in rb.P:
        for mir in {i[4] for i in b.instances() if i[0].id == p.id}:
            V, T = mesh[p.id]["V"], mesh[p.id]["T"]
            if mir: V, T = V @ b.M, T[:, ::-1]                     # real mirrored geometry, so no negative scales in Blender
            P, N, I = shaded(V, T); q = lambda a: (a @ C.T).astype("<f4")
            ids[p.id, mir] = len(J["meshes"]); J["meshes"].append(dict(name=p.id + ("_mirror" if mir else ""), primitives=[dict(attributes=dict(POSITION=acc(q(P)*np.float32(.001), "VEC3", 5126, 34962), NORMAL=acc(q(N), "VEC3", 5126, 34962)), indices=acc(I.astype("<u4"), "SCALAR", 5125, 34963), material=mats[p.color])]))
    at = {}
    for f, (par, org, e, typ, ax, jn) in b.FR.items():
        at[f] = len(J["nodes"]); lo, hi, *_ = limits(jn) if jn else (None, None)
        J["nodes"].append(dict(name=f"JOINT_{f}", translation=(C @ np.array(org)/1000).tolist(), rotation=quat(C @ b.euler(e) @ C.T), children=[], extras=dict(joint=jn or "fixed", type=typ, axis_zup=list(ax or ()), lower=lo, upper=hi)))
        if par: J["nodes"][at[par]]["children"].append(at[f])
    for f in ("arm7_L", "arm7_R"): J["nodes"][at[f]]["children"].append(len(J["nodes"])); J["nodes"].append(dict(name=f"TCP_{f[-1]}", translation=(C @ np.array(TCP)/1000).tolist()))
    n = {}
    for p, f, R, t, mir in b.instances():
        if mir: R, t = b.M @ R @ b.M, b.M @ t
        n[p.id] = n.get(p.id, 0) + 1; J["nodes"][at[f]]["children"].append(len(J["nodes"]))
        J["nodes"].append(dict(name=f"{p.id}.{f}.{n[p.id]}", mesh=ids[p.id, mir], translation=(C @ t/1000).tolist(), rotation=quat(C @ R @ C.T), extras=dict(part=p.name, material=p.mat, make=p.make)))
    for m in J["nodes"]:
        if not m.get("children", 1): del m["children"]
    J["buffers"] = [dict(byteLength=len(blob))]; js = json.dumps(J, separators=(",", ":")).encode(); js += b" "*(-len(js) % 4); blob += b"\0"*(-len(blob) % 4)
    open(path, "wb").write(struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(blob)) + struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(blob), b"BIN\0") + blob)


def stl(V, T, path):
    a = V[T].astype("<f4"); n = np.cross(a[:,1] - a[:,0], a[:,2] - a[:,0]); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    r = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("x", "<u2")]); r["n"], r["v"] = n, a; open(path, "wb").write(b"KESTREL part, millimetres".ljust(80) + struct.pack("<I", len(T)) + r.tobytes())


def urdf(mesh, path):
    s = lambda v: " ".join(f"{x:.6g}" for x in v); link = {f: [] for f in b.FR}; props = pf.links(mesh)
    for p, f, R, t, mir in b.instances(): link[f].append((p, R, t, mir))
    root = ET.Element("robot", name="kestrel"); os.makedirs(f"{OUT}/urdf_meshes", exist_ok=True)
    for f, items in link.items():
        L = ET.SubElement(root, "link", name=f); VV, TT, n = [], [], 0
        for p, R, t, mir in items:
            V, T = mesh[p.id]["V"] @ R.T + t, mesh[p.id]["T"]
            if mir: V, T = V @ b.M, T[:, ::-1]
            VV.append(V); TT.append(T + n); n += len(V)
        if not VV: continue
        M, com, I = props[f]
        e = ET.SubElement(L, "inertial"); ET.SubElement(e, "origin", xyz=s(com), rpy="0 0 0"); ET.SubElement(e, "mass", value=f"{M:.6g}")
        ET.SubElement(e, "inertia", **{"i" + a + c: f"{I['xyz'.index(a), 'xyz'.index(c)]:.6g}" for a, c in ("xx", "xy", "xz", "yy", "yz", "zz")})
        stl(np.vstack(VV)/1000, np.vstack(TT), f"{OUT}/urdf_meshes/{f}.stl")
        for tag in ("visual", "collision"): ET.SubElement(ET.SubElement(ET.SubElement(L, tag), "geometry"), "mesh", filename=f"urdf_meshes/{f}.stl")
    for f, (par, org, e, typ, ax, jn) in b.FR.items():
        if not par: continue
        j = ET.SubElement(root, "joint", name=jn or f"{f}_mount", type=typ); ET.SubElement(j, "parent", link=par); ET.SubElement(j, "child", link=f); ET.SubElement(j, "origin", xyz=s(np.array(org)/1000), rpy=s(np.radians(e)))
        if ax: ET.SubElement(j, "axis", xyz=s(ax))
        if jn:
            lo, hi, ef, sp = limits(jn); ET.SubElement(j, "limit", effort=f"{ef:g}", velocity=f"{sp:g}", **({} if lo is None else dict(lower=f"{lo:.6g}", upper=f"{hi:.6g}")))
            if jn.endswith("jaw_b"): ET.SubElement(j, "mimic", joint=jn[:-1] + "a")
    for q in "LR":
        ET.SubElement(root, "link", name=f"tcp_{q}"); j = ET.SubElement(root, "joint", name=f"tcp_{q}_mount", type="fixed"); ET.SubElement(j, "parent", link=f"arm7_{q}"); ET.SubElement(j, "child", link=f"tcp_{q}"); ET.SubElement(j, "origin", xyz=s(np.array(TCP)/1000), rpy="0 0 0")
    ET.indent(root); ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    mesh = b.build(); os.makedirs(f"{OUT}/stl", exist_ok=True)
    glb(mesh, f"{OUT}/KESTREL.glb"); urdf(mesh, f"{OUT}/kestrel.urdf")
    for f in os.listdir(f"{OUT}/stl"):                                      # parts that no longer exist
        if f[:-4] not in rb.PARTS or rb.PARTS[f[:-4]].ops[0].kind == "tube": os.remove(f"{OUT}/stl/{f}")
    for pid, m in mesh.items():
        if rb.PARTS[pid].ops[0].kind != "tube": stl(m["V"], m["T"], f"{OUT}/stl/{pid}.stl")
    print({f: os.path.getsize(f"{OUT}/{f}") for f in ("KESTREL.glb", "kestrel.urdf")}, len(os.listdir(f"{OUT}/stl")), "STL parts", len(os.listdir(f"{OUT}/urdf_meshes")), "URDF meshes")
