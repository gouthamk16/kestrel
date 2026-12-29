"""Bending check of the chassis plate: a thin-plate finite element model clamped under the waist housing and loaded at one wheel.

Prints the corner stiffness, how uneven a floor the four rigid wheels can follow, the rocking frequency and the peak stress.
"""
import json, math
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from matplotlib.path import Path
import robot as rb
from dsl import outline, centres

H = 6.0                                   # element size, mm
E, NU, YIELD = 69e3, .33, 240             # 6061-T6, N/mm2
G = 9.81


def solid(points):
    """True where the plate has material."""
    keep = np.zeros(len(points), bool)
    for op in rb.PARTS["BS-01"].ops:
        if op.kind == "cyl":
            inside = np.any([np.hypot(*(points - c).T) < op.data[2] for c in np.array(centres(op))], 0)
        else:
            inside = Path(outline(op)).contains_points(points)
        keep = keep & ~inside if op.cut else keep | inside
    return keep


def element(h, t):
    """Stiffness of a square Kirchhoff element (12 degrees of freedom: w, dw/dy, -dw/dx) and its curvature matrix at the centre."""
    powers = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3), (3, 1), (1, 3)]
    def d(p, q, x, y, a, b):
        c = math.perm(p, a)*math.perm(q, b)
        return c*x**(p - a)*y**(q - b) if c else 0.0
    nodes = [(0, 0), (h, 0), (h, h), (0, h)]
    A = np.array([r for x, y in nodes for r in ([d(p, q, x, y, 0, 0) for p, q in powers], [d(p, q, x, y, 0, 1) for p, q in powers], [-d(p, q, x, y, 1, 0) for p, q in powers])])
    Ai = np.linalg.inv(A); D = E*t**3/12/(1 - NU**2)*np.array([[1, NU, 0], [NU, 1, 0], [0, 0, (1 - NU)/2]])
    B = lambda x, y: np.array([[-d(p, q, x, y, 2, 0) for p, q in powers], [-d(p, q, x, y, 0, 2) for p, q in powers], [-2*d(p, q, x, y, 1, 1) for p, q in powers]]) @ Ai
    g, w = np.polynomial.legendre.leggauss(3); g, w = (g + 1)*h/2, w*h/2
    K = sum(wi*wj*B(x, y).T @ D @ B(x, y) for x, wi in zip(g, w) for y, wj in zip(g, w))
    return K, D @ B(h/2, h/2)


def main():
    t = float(rb.PARTS["BS-01"].ops[0].hi - rb.PARTS["BS-01"].ops[0].lo); n = int(round(2*276/H)); xs = (np.arange(n + 1) - n/2)*H; mid = (xs[:-1] + xs[1:])/2
    X, Y = np.meshgrid(mid, mid, indexing="ij"); keep = solid(np.column_stack([X.ravel(), Y.ravel()])).reshape(n, n)
    ij = np.argwhere(keep); node = lambda i, j: i*(n + 1) + j
    conn = np.array([[node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)] for i, j in ij]); dof = (conn[:, :, None]*3 + np.arange(3)).reshape(-1, 12)
    Ke, S = element(H, t); N = 3*(n + 1)**2
    K = coo_matrix((np.tile(Ke.ravel(), len(ij)), (np.repeat(dof, 12, 1).ravel(), np.tile(dof, 12).ravel())), shape=(N, N)).tolil()
    nx, ny = np.meshgrid(xs, xs, indexing="ij"); nx, ny = nx.ravel(), ny.ravel(); used = np.unique(conn)
    # each steer housing clamps a rigid disc of deck; its three motions are three extra unknowns
    free = np.zeros(N, bool); free[(used[:, None]*3 + np.arange(3)).ravel()] = True
    for k in used[np.hypot(nx[used], ny[used]) < 98]: free[3*k:3*k + 3] = False
    rows, cols, vals = [], [], []; m = 0
    own = np.full((n + 1)**2, -1)
    for c, (qx, qy) in enumerate(rb.Q): own[used[np.hypot(nx[used] - qx, ny[used] - qy) < 60]] = c
    for k in np.flatnonzero(free):
        p, a = divmod(k, 3)
        if own[p] < 0: rows.append(k); cols.append(12 + m); vals.append(1.); m += 1; continue
        c = own[p]; qx, qy = rb.Q[c]; dx, dy = nx[p] - qx, ny[p] - qy          # w = w0 + ry*dy - rx*dx, with r = (dw/dy, -dw/dx)
        for col, v in ([(3*c, 1.), (3*c + 1, dy), (3*c + 2, -dx)] if a == 0 else [(3*c + a, 1.)]):
            rows.append(k); cols.append(col); vals.append(v)
    T = coo_matrix((vals, (rows, cols)), shape=(N, 12 + m)).tocsc(); lu = splu((T.T @ K.tocsc() @ T).tocsc())
    def load(F): f = np.zeros(12 + m); f[:12] = np.ravel(F); return lu.solve(f)
    unit = np.array([load(np.eye(12)[3*c]) for c in range(4)]); C = unit[:, [0, 3, 6, 9]]; k1 = 1/C[0, 0]
    def stress(F):
        u = T @ load(F); M = np.einsum("ij,ej->ei", S, u[dof]); s = 6*M/t**2; return np.sqrt(s[:, 0]**2 - s[:, 0]*s[:, 1] + s[:, 1]**2 + 3*s[:, 2]**2)
    mass, com = 82.0, .60; W = mass*G/4; twist = np.array([1, -1, -1, 1.])
    # one wheel lifts by h: the four corners take a twist of h/4 each, and a wheel leaves the floor when that uses up its load
    a = rb.CASTER
    Kr = 1/((C @ np.array([1, 1, -1, -1.]))[0]/(4*a**2)); I = 40.0                      # N mm per rad; ASSUMED inertia of the upper robot about the deck, kg m2
    top = lambda s: float(np.percentile(s, 99.8))
    lat = lambda c, f: (-f*204*np.sign(rb.Q[c][1]), f*204*np.sign(rb.Q[c][0]))                                       # side force at the floor pushing outwards, as deck moments
    static = stress([(W, 0, 0)]*4); bump = np.zeros((4, 3)); bump[0] = (3*W, 0, 0); side = np.zeros((4, 3)); side[0] = (2*W, *np.array(lat(0, 2*W*.8))/math.sqrt(2))
    out = dict(corner_stiffness_N_per_mm=round(k1, 1), floor_step_followed_mm=round(4*W*float((C @ twist)[0]), 2), rocking_Hz=round(math.sqrt(Kr/1e3/I)/2/math.pi, 1),
               stress_standing_MPa=round(top(static), 1), stress_one_wheel_bump_3x_MPa=round(top(stress(bump)), 1), stress_tipping_on_one_wheel_with_side_grip_MPa=round(top(stress(side)), 1), yield_MPa=YIELD, wheel_load_N=round(W, 1))
    print(json.dumps(out, indent=1)); return out


if __name__ == "__main__": json.dump(main(), open("../analysis/base_plate.json", "w"), indent=1)
