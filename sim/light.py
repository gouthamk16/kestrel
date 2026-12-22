"""Turns a 360 degree room photo into the image-based light MuJoCo's Filament renderer reads (KTX, prefiltered for roughness)."""
import struct
import numpy as np
from scipy.ndimage import map_coordinates

BASIS = lambda n: np.stack([np.ones(len(n)), n[:, 1], n[:, 2], n[:, 0], n[:, 1]*n[:, 0], n[:, 1]*n[:, 2], 3*n[:, 2]**2 - 1, n[:, 2]*n[:, 0], n[:, 0]**2 - n[:, 1]**2], 1)


def sample(img, d):
    """Colour seen along directions d (x forward, y left, z up). The middle of the picture is +x."""
    h, w, _ = img.shape; d = d/np.linalg.norm(d, axis=-1, keepdims=True)
    u, v = (.5 - np.arctan2(d[..., 1], d[..., 0])/(2*np.pi))*w - .5, np.arccos(np.clip(d[..., 2], -1, 1))/np.pi*h - .5
    return np.stack([map_coordinates(img[..., c], [np.clip(v, 0, h-1), u], order=1, mode="grid-wrap") for c in range(3)], -1)


def faces(n):
    """Texel directions of the six cube faces in Filament's y-up frame."""
    t = (np.arange(n) + .5)/n*2 - 1; s, t = np.meshgrid(t, t); o = np.ones_like(s)
    return np.stack([np.stack(f, -1) for f in ((o, -t, -s), (-o, -t, s), (s, o, t), (s, -o, -t), (s, -t, o), (-s, -t, -o))])


def pack(c):
    """Linear RGB to GL_R11F_G11F_B10F."""
    def small(x, bits): f = np.clip(x, 0, 6e4).astype(np.float16).view(np.uint16).astype(np.uint32); return f >> (10 - bits)
    return small(c[..., 0], 6) | small(c[..., 1], 6) << 11 | small(c[..., 2], 5) << 22


def write_ktx(img, path, size):
    to_world = lambda d: np.stack([d[..., 0], -d[..., 2], d[..., 1]], -1); levels = [img]
    while levels[-1].shape[0] > 16: a = levels[-1]; a = a[:a.shape[0]//2*2, :a.shape[1]//2*2]; levels.append((a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2])/4)
    lv = lambda rows: min(levels, key=lambda a: abs(a.shape[0] - rows)); mips = []; N = 5
    for k in range(N):
        d = faces(size >> k).astype(np.float32); n = to_world(d); n /= np.linalg.norm(n, axis=-1, keepdims=True); a = (1 - np.sqrt(1 - k/(N-1)))**2
        if k == 0: mips.append(sample(lv(2*size), n)); continue
        up = np.where(np.abs(n[..., 2:]) < .9, [0, 0, 1.0], [1.0, 0, 0]); t = np.cross(up, n); t /= np.linalg.norm(t, axis=-1, keepdims=True); bt = np.cross(n, t)
        S = 96; u, phi = (np.arange(S) + .5)/S, np.arange(S)*2.39996; ct = np.sqrt((1 - u)/(1 + (a*a - 1)*u)); st = np.sqrt(1 - ct**2); acc = 0; tot = 0; src = lv(max(16, size/(4*a*size/16 + 1)))
        for c, s, p in zip(ct, st, phi):
            hv = t*(s*np.cos(p)) + bt*(s*np.sin(p)) + n*c; l = 2*c*hv - n; nl = 2*c*c - 1
            if nl > 0: acc = acc + sample(src, l)*nl; tot += nl
        mips.append(acc/tot)
    small = lv(32); H, L = small.shape[:2]; th, ph = (np.arange(H) + .5)/H*np.pi, np.pi - (np.arange(L) + .5)/L*2*np.pi; th, ph = np.meshgrid(th, ph, indexing="ij")
    D = np.stack([np.sin(th)*np.cos(ph), np.sin(th)*np.sin(ph), np.cos(th)], -1).reshape(-1, 3); wgt = (np.sin(th)*np.pi/H*2*np.pi/L).ravel()
    f = faces(6).reshape(-1, 3); f /= np.linalg.norm(f, axis=1, keepdims=True); E = (np.clip(to_world(f) @ D.T, 0, None)*wgt) @ small.reshape(-1, 3)/np.pi; sh = np.linalg.lstsq(BASIS(f), E, rcond=None)[0]
    kv = b"sh\0" + "".join("%.6g %.6g %.6g\n" % tuple(r) for r in sh).encode() + b"\0"; kv = struct.pack("<I", len(kv)) + kv; kv += b"\0"*(-len(kv) % 4)
    out = b"\xabKTX 11\xbb\r\n\x1a\n" + struct.pack("<13I", 0x04030201, 0x8C3A, 1, 0x1907, 0x8C3A, 0x8C3A, size, size, 0, 0, 6, N, len(kv)) + kv
    for m in mips: p = pack(m); out += struct.pack("<I", p[0].nbytes) + p.astype("<u4").tobytes()
    open(path, "wb").write(out)
