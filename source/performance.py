"""Performance calculations from the modelled geometry. Everything here is COMPUTED, nothing is measured."""
import json, re, sys
import numpy as np
import build as b, robot as rb
import kinematics as k

G = 9.81
RPM = np.pi/30
# joint: actuator, transmission ratio (motor turns per joint turn), efficiency
DRIVE = dict(j1=("RS04", 1, 1), j2=("RS04", 1, 1), j3=("RS03", 1, 1), j4=("RS06", 2, .97), j5=("RS02", 1, 1), j6=("RS02", 1, .97), j7=("RS02", 1, 1))
MOTOR = dict(RS04=(35, 120, 200), RS03=(21, 60, 195), RS06=(11, 36, 480), RS02=(7, 17, 410), RS05=(1.8, 5.5, 480))   # rated, peak N m, no-load rpm
ROTOR = dict(RS04=.040, RS03=.020, RS06=.012, RS02=.0042, RS05=.0010)      # ASSUMED reflected inertia at the output, kg m2
# Joint torque caps set by the belts. "work" = recommended working tension, 712 N per 25.4 mm for 5M GT2/GT3 (SDP belt data 17611-T);
# "burst" = 1.5 x that at the elbow, about 1/9 of belt ultimate strength, for short swings only and to be proven on a rig.
WORK = 712/25.4
CAPS = dict(work=dict(j4=25*WORK*.0382, j6=15*WORK*.02546), burst=dict(j4=40.0))
J = list(DRIVE)
RATED = np.array([MOTOR[m][0]*r*e for m, r, e in DRIVE.values()])
PEAK = np.array([MOTOR[m][1]*r*e for m, r, e in DRIVE.values()])
W0 = np.array([MOTOR[m][2]*RPM/r for m, r, e in DRIVE.values()])
ARM = np.array([ROTOR[m]*r*r for m, r, e in DRIVE.values()])


def limit(mode): return np.array([min(.8*p, CAPS[mode].get(j, 1e9)) for j, p in zip(J, PEAK)])


LIM = limit("work" if re.search("work|moves", "".join(sys.argv[1:2])) else "burst")


def tau_max(w, scale=1.0):
    """Driving torque available at speed w: 80 % of motor peak or the belt cap, falling to zero at no-load speed."""
    return scale*np.clip(np.minimum(LIM, 1.5*PEAK*(1 - np.abs(w)/W0)), 0, None)


def links(mesh):
    """Mass (kg), centre (m) and inertia (kg m2, about the centre) of every moving frame, in frame axes."""
    acc = {}
    for p, f, R, t, mir in b.instances():
        m = mesh[p.id]; c, I = R @ m["com"] + t, R @ m["I"] @ R.T
        if mir: c, I = b.M @ c, b.M @ I @ b.M
        acc.setdefault(f, []).append((m["mass"], c/1e3, I/1e6))
    out = {}
    for f, a in acc.items():
        M = sum(x[0] for x in a); c = sum(x[0]*x[1] for x in a)/M
        I = sum(x[2] + x[0]*((x[1]-c)@(x[1]-c)*np.eye(3) - np.outer(x[1]-c, x[1]-c)) for x in a)
        out[f] = (M, c, I)
    return out


def rnea(L, q, qd, qdd, payload=0.0, grav=G, wrench=False):
    """Left-arm joint torques with the carriage still; optionally the shoulder force and moment."""
    fr = [f"arm{i}_L" for i in range(1, 8)]; Rs = b.euler(b.FR["shoulder_L"][2])
    R, o = Rs, np.zeros(3); w = np.zeros(3); a_w = np.zeros(3); v = np.array([0, 0, grav])
    st = []
    for i, f in enumerate(fr):
        org, ax = np.array(b.FR[f][1])/1e3, np.array(b.FR[f][4], float)
        d = R @ org; v = v + np.cross(a_w, d) + np.cross(w, np.cross(w, d)); o = o + d
        z = R @ ax; R = R @ b.axis_rot(ax, q[i])
        a_w = a_w + z*qdd[i] + np.cross(w, z*qd[i]); w = w + z*qd[i]
        bodies = [L[f]]
        if i == 6: bodies += [L["jawL_L"], L["jawR_L"], (payload, np.array([0, 0, -k.LT]), np.zeros((3, 3)))]
        F, N = np.zeros(3), np.zeros(3)
        for m, c, I in bodies:
            rc = R @ c; Iw = R @ I @ R.T
            f_ = m*(v + np.cross(a_w, rc) + np.cross(w, np.cross(w, rc)))
            F += f_; N += np.cross(rc, f_) + Iw @ a_w + np.cross(w, Iw @ w)
        st.append((z, o.copy(), F, N))
    tau = np.zeros(7)
    for i in range(7):
        z, oi = st[i][:2]
        tau[i] = z @ sum(N + np.cross(oj - oi, F) for _, oj, F, N in st[i:]) + ARM[i]*qdd[i]
    if wrench: return tau, sum(s[2] for s in st), sum(s[3] for s in st)
    return tau


def statics(L, rng, n=2000):
    """Worst gravity torque over the joint range with the arm at least 85 % extended or free, per payload."""
    Q = rng.uniform(k.LIMITS[:, 0], k.LIMITS[:, 1], (n, 7))
    for a in (90, 45):                                                   # known hard poses: arm forward, sideways
        Q = np.vstack([Q, np.radians([[a, 0, 0, 0, 0, 0, 0], [0, a, 0, 0, 0, 0, 0], [a, 0, 0, 90, 0, 0, 0], [0, 0, 0, 90, 0, 0, 0],
                                      [90, 0, 90, 90, 0, 0, 0], [0, 0, 0, 90, 90, 80, 0], [0, 0, 0, 90, 90, 0, 35]])])
    Z = np.zeros(7); T0 = np.array([rnea(L, q, Z, Z) for q in Q]); D = np.array([rnea(L, q, Z, Z, 1.0) for q in Q]) - T0   # gravity torque is linear in payload
    return {str(pl): np.abs(T0 + pl*D).max(0).tolist() for pl in (0.0, 3.0, 5.0)}


def planar(L):
    """Three-link sagittal model (J1, J4, J6) reduced from the link data."""
    def merge(parts):
        M = sum(m for m, _, _ in parts); c = sum(m*c for m, c, _ in parts)/M
        I = sum(I[1, 1] + m*((c0-c)[0]**2 + (c0-c)[2]**2) for m, c0, I in parts); return M, c, I
    A = merge([L["arm1_L"], L["arm2_L"], L["arm3_L"]]); B = merge([L["arm4_L"], L["arm5_L"]])
    C = merge([L["arm6_L"], L["arm7_L"], L["jawL_L"], L["jawR_L"]])
    return A, B, C


def body(L):
    """Mass and ground-frame centre of everything except the left arm, lift down, right arm in the ready pose."""
    W = b.pose({f"right_{j}": np.radians(v) for j, v in zip(J, rb.READY)})
    P = [(l[0], W[f][0] @ l[1] + W[f][1]/1e3) for f, l in L.items() if f not in LEFT]
    M = sum(m for m, _ in P); return M, sum(m*c for m, c in P)/M


SUPPORT = .165                     # m, half-side of the worst-case wheel contact square, less 10 mm
LEFT = {f"arm{i}_L" for i in range(1, 8)} | {"jawL_L", "jawR_L"}
SH = np.array([rb.S[0], rb.S[1], rb.Z_LOW])/1e3


def swing(mod, seed=0, scale=1.0, armature=1.0, N=360, iters=26, T=.55, dt=1e-3, record=False, rest=None):
    """Cross-entropy search for the fastest swing that also brakes to rest inside the joint limits."""
    rng = np.random.default_rng(seed); idx = [0, 3, 5]
    w0, ar, top, pk = W0[idx], ARM[idx]*armature, LIM[idx]*scale, PEAK[idx]*scale
    lo, hi = k.LIMITS[idx].T
    (mA, cA, IA), (mB, cB, IB), (mC, cC, IC) = mod
    # genes: 3 start angles, per joint: start time, switch-to-brake time, direction fixed positive
    mu = np.array([-.6, 1.7, -1.0, 0, .06, .12, .22, .24, .26]); sd = np.array([.5, .4, .4, .05, .06, .06, .08, .08, .08]); best = (-1,)
    glo = np.r_[lo + .05, np.zeros(6)]; ghi = np.r_[hi - .05, np.full(6, .45)]
    pos = lambda a, x, z: (x*np.cos(a) - z*np.sin(a), x*np.sin(a) + z*np.cos(a))       # absolute angle a: +a swings -z towards +x
    def run(g, rec=False):
        n = len(g); q = g[:, :3].copy(); w = np.zeros((n, 3)); vmax = np.zeros(n); amax = np.zeros(n); viol = np.zeros(n); lift = np.zeros(n); vp = np.zeros((n, 2)); H = []
        brk = np.zeros((n, 3), bool)
        for s in range(int(T/dt)):
            t = s*dt; a1, a2, a3 = q[:, 0], q[:, 0]+q[:, 1], q[:, 0]+q[:, 1]+q[:, 2]
            W1, W2, W3 = w[:, 0], w[:, 0]+w[:, 1], w.sum(1)
            e = lambda a, L_: np.stack([L_*np.sin(a), -L_*np.cos(a)], -1)
            p1, p2 = e(a1, k.L1), e(a2, k.L2)
            rA, rB, rC = (np.stack(pos(a, c[0], c[2]), -1) for a, c in ((a1, cA), (a2, cB), (a3, cC)))
            perp = lambda r: np.stack([-r[:, 1], r[:, 0]], -1); Z = np.zeros((n, 2))
            # columns: d(position)/d(absolute angle)
            JA = [perp(rA), Z, Z]; JB = [perp(p1), perp(rB), Z]; JC = [perp(p1), perp(p2), perp(rC)]
            D = np.zeros((n, 3, 3)); h = np.zeros((n, 3)); gv = np.zeros((n, 3))
            s1, s2, s3 = (w_[:, None]**2 for w_ in (W1, W2, W3))
            B3 = ((mA, IA, JA, rA, -rA*s1), (mB, IB, JB, p1 + rB, -p1*s1 - rB*s2), (mC, IC, JC, p1 + p2 + rC, -p1*s1 - p2*s2 - rC*s3))
            for m, _, Jm, _, cent in B3:
                for i in range(3):
                    h[:, i] += m*(Jm[i]*cent).sum(1); gv[:, i] += m*G*Jm[i][:, 1]
                    for j in range(3): D[:, i, j] += m*(Jm[i]*Jm[j]).sum(1)
            D[:, 0, 0] += IA; D[:, 1, 1] += IB; D[:, 2, 2] += IC
            S = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1.]])                      # absolute = S * relative
            Mq = S.T @ D @ S + np.diag(ar); bias = (h + gv) @ S
            avail = np.clip(np.minimum(top, 1.5*pk*(1 - np.abs(w)/w0)), 0, None)
            brk |= t > g[:, 6:9]
            on = t > g[:, 3:6]
            brake = -np.sign(w)*top*np.minimum(1, np.abs(w)/.8)                   # full braking above 0.8 rad/s, tapering to a hold
            hold = np.clip(bias, -top, top)
            u = np.where(brk, np.clip(brake + bias, -top, top), np.where(on, avail, hold))
            qdd = np.linalg.solve(Mq, (u - bias)[..., None])[..., 0]
            if rest:                                                          # zero-moment point of the whole robot
                al = qdd @ S.T; Fz, Mo = rest[0]*G, rest[0]*G*rest[1][0]
                for i, (m, I, Jm, r_, cent) in enumerate(B3):
                    ac = cent + sum(Jm[j]*al[:, j:j+1] for j in range(3))
                    fz = m*(ac[:, 1] + G); Fz = Fz + fz
                    Mo = Mo + (r_[:, 0] + SH[0])*fz - (r_[:, 1] + SH[2])*m*ac[:, 0] + I*al[:, i]
                lift += np.clip(np.abs(Mo/np.maximum(Fz, 50)) - SUPPORT, 0, None)*dt*100
            w = w + dt*qdd; q = q + dt*w
            p3 = e(q.sum(1), k.LT); v = perp(p1)*W1[:, None] + perp(p2)*W2[:, None] + perp(p3)*W3[:, None]
            sp = np.hypot(*v.T); vmax = np.maximum(vmax, sp)
            if s: amax = np.maximum(amax, np.hypot(*((v - vp)/dt).T))
            vp = v; viol += (np.clip(lo - q, 0, None) + np.clip(q - hi, 0, None)).sum(1)*dt*100
            if rec: H.append((t, *q[0], *w[0], *u[0], sp[0]))
        end = np.abs(w).sum(1)
        return vmax, amax, viol + lift, end, H
    for it in range(iters):
        g = np.clip(rng.normal(mu, sd, (N, 9)), glo, ghi); vm, am, vi, en, _ = run(g)
        s = vm - 30*vi - 1.5*np.clip(en - .4, 0, None); o = np.argsort(-s)[:N//10]
        if s[o[0]] > best[0]: best = (s[o[0]], vm[o[0]], am[o[0]], vi[o[0]], en[o[0]], g[o[0]])
        mu, sd = .3*mu + .7*g[o].mean(0), .3*sd + .7*g[o].std(0) + 1e-3
    r = dict(v_peak=float(best[1]), a_peak=float(best[2]), limit_violation=float(best[3]), residual_speed=float(best[4]), genes=best[5].tolist())
    if record: r["history"] = run(best[5][None], True)[4]
    return r


def zmp(rest, F, Mo):
    """Ground pressure point (x, y) from the shoulder wrench plus the still body."""
    m = rest[0]*np.cross(rest[1], [0, 0, G]) + Mo + np.cross(SH, F); fz = rest[0]*G + F[2]
    return np.array([-m[1], m[0]])/fz


def reach_time(L, qa, qb, payload, rest=None):
    """Shortest quintic joint move that respects speed and torque limits at every sample."""
    s = np.linspace(0, 1, 41); f = 10*s**3 - 15*s**4 + 6*s**5; f1 = 30*s**2 - 60*s**3 + 30*s**4; f2 = 60*s - 180*s**2 + 120*s**3
    def ok(T):
        for i in range(len(s)):
            q, qd, qdd = qa + (qb-qa)*f[i], (qb-qa)*f1[i]/T, (qb-qa)*f2[i]/T**2
            t, F, Mo = rnea(L, q, qd, qdd, payload, wrench=True)
            if np.any(np.abs(t) > tau_max(qd)): return False
            if rest and np.abs(zmp(rest, F, Mo)).max() > SUPPORT: return False
        return True
    a, c = .03, 2.0
    for _ in range(18):
        m = (a + c)/2
        a, c = (a, m) if ok(m) else (m, c)
    P = np.array([k.fk(qa + (qb-qa)*x, k.RS)[0] for x in f])
    path = np.linalg.norm(np.diff(P, axis=0), axis=1); v = path/(c/40)
    rms = np.sqrt(np.mean([rnea(L, qa + (qb-qa)*f[i], (qb-qa)*f1[i]/c, (qb-qa)*f2[i]/c**2, payload)**2 for i in range(len(s))], 0))
    return dict(duty=round(float(min(1, ((RATED/rms)**2).min())), 2), time_s=round(c, 3), path_m=round(float(path.sum()), 3), peak_mps=round(float(v.max()), 2))


def base_calc(L, W):
    """Mass (kg) and centre (mm) of the whole robot."""
    M = sum(l[0] for l in L.values()); c = sum(l[0]*(W[f][0] @ l[1]*1e3 + W[f][1]) for f, l in L.items())/M
    return M, c


if __name__ == "__main__":
    job = sys.argv[1]; mesh = b.build(); L = links(mesh); rng = np.random.default_rng(1)
    if job == "static":
        r = dict(links={f: [l[0], l[1].tolist(), l[2].tolist()] for f, l in L.items()}, rated=RATED.tolist(), peak=PEAK.tolist(), limit=LIM.tolist(), noload=W0.tolist(), statics=statics(L, rng))
        q0 = np.zeros(7); r["inertia_j1_extended"] = float((rnea(L, q0, q0, np.eye(7)[0], 0, 0))[0] - ARM[0])
        r["moving_mass_after_shoulder"] = float(sum(L[f][0] for f in ("arm3_L","arm4_L","arm5_L","arm6_L","arm7_L","jawL_L","jawR_L")))
        print("static torque 0/3/5 kg"); [print(p, np.round(v, 1)) for p, v in r["statics"].items()]
        print("rated", RATED, "peak", PEAK, "noload rad/s", np.round(W0, 1)); print("Ij1", r["inertia_j1_extended"], "moving", r["moving_mass_after_shoulder"])
        num = rnea(L, np.array([.3,0,0,.8,0,.4,0]), np.zeros(7), np.zeros(7)); print("gravity check", np.round(num, 3))
    if job.startswith("swing"):
        r = {}; cases = {"nominal": (1, 1), "torque_-20%": (.8, 1), "torque_-40%": (.6, 1), "rotor_x1.5": (1, 1.5), "work": (1, 1), "work_-20%": (.8, 1), "both_bad": (.8, 1.5)}
        for n in [job.replace("ground_", "")[6:]]:
            r[n] = swing(planar(L), 0, *cases[n], record=n == "nominal", rest=body(L) if "ground" in job else None); print(n, {x: np.round(y, 3) for x, y in r[n].items() if x != "history"})
    if job.startswith("moves"):
        d = lambda *a: np.radians(np.array(a, float))
        ready = d(*rb.READY)
        moves = {"reach forward": (ready, d(62, 10, 0, 40, 0, -12, 0)), "table to shelf": (d(5, 10, 0, 90, 0, 0, 0), d(95, 10, 0, 70, 0, -40, 0)),
                 "side to side": (d(35, 0, -35, 90, 0, -25, 0), d(35, 15, 45, 90, 0, -25, 0))}
        rest = body(L) if "ground" in job else None
        r = {f"{n} | {pl} kg": reach_time(L, *m, pl, rest) for n, m in moves.items() for pl in (0, 1, 3)}
        [print(a, c) for a, c in r.items()]
    if job == "load":
        # Largest horizontal reach at which each payload can be held with every joint inside its continuous rating.
        Q = np.array([[a, 5, 0, e, 0, w, 0] for a in range(-40, 125, 5) for e in range(0, 121, 5) for w in (-60, -30, 0, 30, 60)])*np.pi/180
        r = {}; P = k.fk(Q, k.RS)[0] - k.SHOULDER; rad = np.hypot(P[:, 0], P[:, 1])
        T0 = np.array([rnea(L, q, 0*q, 0*q) for q in Q]); D = np.array([rnea(L, q, 0*q, 0*q, 1.0) for q in Q]) - T0
        for pl in (0, .5, 1, 1.5, 2, 3, 4, 5):
            use = (np.abs(T0 + pl*D)/RATED).max(1); bins = np.arange(.2, .761, .02)
            best = [min([u for u, x in zip(use, rad) if abs(x - c) < .012], default=9) for c in bins]
            r[pl] = dict(reach=float(max([c for c, u in zip(bins, best) if u <= 1], default=0)), use=list(zip(bins.tolist(), map(float, best)))); print(pl, "kg to", round(r[pl]["reach"], 2), "m")
    if job == "check":
        # Independent check: feed the fastest swing back through the full 3-D dynamics and compare torques.
        h = np.array(json.load(open("../analysis/perf_swing_nominal.json"))["nominal"]["history"]); e = []
        for i in range(2, len(h) - 2, 6):
            q, w = np.zeros(7), np.zeros(7); a = np.zeros(7); ix = [0, 3, 5]
            q[ix], w[ix], a[ix] = h[i, 1:4], h[i, 4:7], (h[i, 4:7] - h[i-1, 4:7])/1e-3
            e.append(np.abs(rnea(L, h[i-1, 1:4] @ np.eye(7)[ix], h[i-1, 4:7] @ np.eye(7)[ix], a)[ix] - h[i, 7:10]).max())
        r = dict(max_torque_error=float(max(e)), median=float(np.median(e))); print(r)
    if job == "base":
        r = {}
        rad = {f"{s}_{j}": np.radians(v) for s in ("left", "right") for j, v in zip(J, rb.READY)}
        for z in (0, 260, 520):
            W = b.pose({**rad, "lift": z}); M, c = base_calc(L, W); worst = (rb.CASTER - rb.TRAIL - np.abs(c[:2]).max())
            r[z] = dict(mass=M, com=c.tolist(), tip_accel=float(G*worst/c[2])); print(z, round(M, 2), np.round(c, 1), "tip limit m/s2", round(r[z]["tip_accel"], 2))
    if job == "system":
        W = b.pose({}); up = [f for f in L if f in ("carriage", "pan", "tilt") or f[:-2] in ("shoulder", "jawL", "jawR") or f.startswith("arm")]
        m = sum(L[f][0] for f in up); rp = 24*.005/(2*np.pi); wl = MOTOR["RS06"][2]*RPM
        F = lambda pl, a: (m + pl)*(G + a) - 200
        lift = dict(carried_kg=m, hold_Nm=F(0, 0)*rp, hold_6kg_Nm=F(6, 0)*rp, noload_mps=wl*rp, accel_at_belt_420N_6kg=(420 + 200)/(m + 6) - G)
        jaw = dict(cont_N=MOTOR["RS05"][0]/.02, peak_N=MOTOR["RS05"][1]/.02, cap_N=140, cap_Nm=2.8, noload_mps=MOTOR["RS05"][2]*RPM*.01)
        # Jaw close: 45 mm bang-bang, 0.11 kg per jaw plus rotor, 2.8 N m cap, 0.4 m/s ceiling
        me = L["jawL_L"][0] + ROTOR["RS05"]/.01**2/2; a = 140/me; v = min(.4, np.sqrt(a*.045)); jaw.update(jaw_kg=L["jawL_L"][0], close_s=.045/v + v/a)
        M = sum(l[0] for l in L.values()); v = 3.0; w = v/.075; t = min(.8*36, 1.5*36*(1 - w/wl))
        base = dict(noload_mps=wl*.075, force_N_at_3mps=4*t/.075, accel_at_3mps=4*t/.075/M)
        def caster(a, th, v0):                                            # caster angle to the velocity, base reversing or turning
            v, pk, dt = v0, 0, 1e-4
            for _ in range(int(3/dt)):
                v += a*dt; r = -v*np.sin(th)/.030; th += r*dt; pk = max(pk, abs(r))
            return pk
        base.update(steer_noload=MOTOR["RS02"][2]*RPM, steer_peak_start_sideways=caster(2.1, np.pi/2, 0), steer_peak_reverse=caster(2.1, np.pi - .02, 0), perp_step_mps=.8*MOTOR["RS02"][2]*RPM*.030)
        h = np.array(json.load(open("../analysis/perf_swing_ground_nominal.json"))["nominal"]["history"]); p = (h[:, 4:7]*h[:, 7:10]).sum(1)
        use = 48*30*.85
        r = dict(mass=M, lift=lift, jaw=jaw, base=base, swing_peak_mech_W=float(p.max()), can_load=8*500*150e-6, usable_Wh=use, runtime_h={f"{w} W": round(use/w, 1) for w in (200, 350, 600)})
        print(json.dumps(r, indent=0, default=float))
    json.dump(r, open(f"../analysis/perf_{job.replace('%','')}.json", "w"), indent=1, default=float)
