# -*- coding: utf-8 -*-
"""
BPDC  --  Layer-1 (2-D, algorithm level) simulation.

Hierarchical planner:
  * global : time-dependent Dijkstra, edge cost weighted by the risk predicted at
             the estimated arrival time  ->  "risk-predictive routing"
  * local  : sampling-based MPC (MPPI-style) tracking with a trajectory-level
             cumulative dose constraint   sum_k R(x_k,t_k) dt <= Dmax

Methods
  FR : risk-unaware (frontier/DWA-like engineering baseline)
  SR : static risk map (radiation field of the MAP estimate, no transport)
  IR : instantaneous risk (believed source + currently measured smoke, no forecast)
  BP : ours, belief-propagated predictive risk field + dose budget
  BW : BP with the p_d-weighted / miss-conditioned (corrected) seat filter
"""
import numpy as np, json, os, time, sys, heapq
from collections import deque
from scipy import ndimage

RES = 0.5
NX, NY = 80, 60
WM, HM = NX * RES, NY * RES

NB = [(-1, 0, 1.0), (-1, 1, 1.4142), (0, 1, 1.0), (1, 1, 1.4142),
      (1, 0, 1.0), (1, -1, 1.4142), (0, -1, 1.0), (-1, -1, 1.4142)]


# --------------------------------------------------------------------------- world
def make_world():
    occ = np.zeros((NY, NX), bool)
    occ[0, :] = occ[NY - 1, :] = occ[:, 0] = occ[:, NX - 1] = True
    occ[25, 1:NX - 1] = True
    occ[36, 1:NX - 1] = True
    for c in (20, 40, 60):
        occ[1:25, c] = True
    for c in (27, 52):
        occ[37:NY - 1, c] = True
    for c in (10, 30, 50, 70):
        occ[25, c - 2:c + 2] = False
    for c in (12, 40, 62):
        occ[36, c - 2:c + 2] = False
    for c in (20, 40, 60):
        occ[12:15, c] = False
    for c in (27, 52):
        occ[46:49, c] = False
    return occ


WAYPOINTS = [(2.5, 15.0), (5.0, 6.5), (15.0, 6.5), (25.0, 6.5), (35.0, 6.5),
             (37.5, 15.0), (33.0, 24.0), (20.0, 24.0), (7.0, 24.0), (2.5, 15.0)]
ROOMS = [(5.0, 6.5), (15.0, 6.5), (25.0, 6.5), (35.0, 6.5),
         (7.0, 24.0), (20.0, 24.0), (33.0, 24.0)]


def bfs_geo(occ, cell):
    d = np.full(occ.shape, -1, np.int32)
    if occ[cell]:
        return np.full(occ.shape, 200.0, np.float32)
    d[cell] = 0
    q = deque([cell])
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < NY and 0 <= nc < NX and (not occ[nr, nc]) and d[nr, nc] < 0:
                d[nr, nc] = d[r, c] + 1
                q.append((nr, nc))
    out = d.astype(np.float32) * RES
    out[d < 0] = 200.0
    return out


def _nb(c, occ, dc, dr):
    """neighbour value with zero-gradient (mirror) treatment at walls"""
    v = np.roll(c, (-dr, -dc), (0, 1))
    w = np.roll(occ, (-dr, -dc), (0, 1))
    return np.where(w, c, v)


def adv_diffuse(c, u, D, dt, h, occ, k=0.0):
    cxp = _nb(c, occ, 1, 0); cxm = _nb(c, occ, -1, 0)
    cyp = _nb(c, occ, 0, 1); cym = _nb(c, occ, 0, -1)
    fx = (u[0] * (c - cxm) / h) if u[0] >= 0 else (u[0] * (cxp - c) / h)
    fy = (u[1] * (c - cym) / h) if u[1] >= 0 else (u[1] * (cyp - c) / h)
    lap = (cxp + cxm + cyp + cym - 4.0 * c) / (h * h)
    c = c + dt * (-fx - fy + D * lap)
    if k > 0:
        c = c * (1.0 - k * dt)
    c[occ] = 0.0
    np.maximum(c, 0.0, out=c)
    return c


def los_mask(pose, yaw, occ, fov, rmax, nray=100):
    ang = yaw + np.linspace(-fov / 2, fov / 2, nray)
    ds = np.arange(0.3, rmax, 0.25)
    X = pose[0] + np.cos(ang)[:, None] * ds[None, :]
    Y = pose[1] + np.sin(ang)[:, None] * ds[None, :]
    ix = np.clip((X / RES).astype(int), 0, NX - 1)
    iy = np.clip((Y / RES).astype(int), 0, NY - 1)
    hit = occ[iy, ix]
    anyhit = hit.any(1)
    first = np.where(anyhit, hit.argmax(1), ds.size)
    valid = np.arange(ds.size)[None, :] <= first[:, None]
    m = np.zeros((NY, NX), bool)
    m[iy[valid], ix[valid]] = True
    return m


def visible_point(pose, p, occ, rmax, step=0.10):
    d = np.hypot(p[0] - pose[0], p[1] - pose[1])
    if d > rmax:
        return False
    n = max(int(d / step), 2)
    ts = np.linspace(0, 1, n + 1)[1:-1]
    ix = np.clip(((pose[0] + ts * (p[0] - pose[0])) / RES).astype(int), 0, NX - 1)
    iy = np.clip(((pose[1] + ts * (p[1] - pose[1])) / RES).astype(int), 0, NY - 1)
    return not occ[iy, ix].any()


# --------------------------------------------------------------------------- scene
class Scene:
    def __init__(self, seed, D=0.14, q=1.00, k=0.005, t_ign=25.0, loc='room',
                 fov=np.deg2rad(87), rmax=8.0):
        rng = np.random.default_rng(seed)
        self.occ = make_world()
        cand = np.array([5.0, 30.0])
        for _ in range(400):
            if loc == 'corridor':
                # seat placed in the corridor, 2.5-6 m from a randomly chosen
                # survey pose -> the danger barrier forms somewhere along the route
                w = WAYPOINTS[rng.integers(len(WAYPOINTS))]
                cand = np.array([np.clip(w[0] + rng.uniform(-6.0, 6.0), 10.0, 36.0),
                                 rng.uniform(13.8, 17.2)])
            else:
                r = ROOMS[rng.integers(len(ROOMS))]
                cand = np.array([r[0] + rng.uniform(-3.2, 3.2), r[1] + rng.uniform(-3.2, 3.2)])
            if self.occ[int(cand[1] / RES), int(cand[0] / RES)]:
                continue
            dmin = min(np.hypot(cand[0] - wx, cand[1] - wy) for wx, wy in WAYPOINTS)
            if dmin > (1.6 if loc == 'corridor' else 2.8) and self._los_ok(cand, 7.0):
                break
        self.fire = cand
        self.fire_cell = (int(self.fire[1] / RES), int(self.fire[0] / RES))
        sp = rng.uniform(0.18, 0.40); th = rng.uniform(0, 2 * np.pi)
        self.u = np.array([sp * np.cos(th), sp * np.sin(th)])
        self.t_ign = t_ign + rng.uniform(-5, 5)
        self.D, self.q, self.k = D, q, k
        self.tau = 70.0
        self.tau = 70.0
        self.fov, self.rmax = fov, rmax
        self.geo = bfs_geo(self.occ, self.fire_cell)
        self.Tn = 1.0 / (1.0 + 0.15 * self.geo ** 2)
        self.cref = max(9.0 * q, 0.5)
        self.c = np.zeros((NY, NX), np.float32)
        self.t = 0.0
        self.rng = rng

    def flame_radius(self):
        return float(np.clip(0.10 * max(0.0, self.t - self.t_ign), 0.0, 1.3))

    def q_t(self, t=None):
        """t-squared (NFPA fast-growth) heat release, saturating after tau"""
        t = self.t if t is None else t
        g = max(0.0, t - self.t_ign)
        return self.q * (0.15 + 0.85 * (1.0 - np.exp(-(g / self.tau) ** 2)))

    def step(self, dt=0.2):
        if self.t >= self.t_ign:
            rf = max(self.flame_radius(), 0.3)
            y0 = max(0, int((self.fire[1] - rf) / RES)); y1 = min(NY, int((self.fire[1] + rf) / RES) + 1)
            x0 = max(0, int((self.fire[0] - rf) / RES)); x1 = min(NX, int((self.fire[0] + rf) / RES) + 1)
            self.c[y0:y1, x0:x1] += self.q_t() * dt
        self.c = adv_diffuse(self.c, self.u, self.D, dt, RES, self.occ, self.k)
        self.t += dt

    def risk(self):
        R = np.clip(0.50 * self.Tn + 0.55 * np.clip(self.c / self.cref, 0.0, 1.2), 0.0, 1.0)
        if self.t >= self.t_ign:
            rf = max(self.flame_radius(), 0.4)
            yy, xx = np.mgrid[0:NY, 0:NX]
            R[np.hypot(xx * RES - self.fire[0], yy * RES - self.fire[1]) < rf] = 1.0
        return R

    def _los_ok(self, cand, rng_m):
        """true if some inspection waypoint sees the candidate within rng_m
        (scenario admissibility: the survey route must be able to observe the seat)"""
        for wx, wy in WAYPOINTS:
            d = float(np.hypot(cand[0] - wx, cand[1] - wy))
            if d > rng_m or d < 1.0:
                continue
            n = max(int(d / 0.10), 2)
            ts = np.linspace(0, 1, n + 1)[1:-1]
            P = np.array([wx, wy])[None, :] + ts[:, None] * (cand - np.array([wx, wy]))[None, :]
            ii = np.clip((P[:, 1] / RES).astype(int), 0, NY - 1)
            jj = np.clip((P[:, 0] / RES).astype(int), 0, NX - 1)
            if not self.occ[ii, jj].any():
                return True
        return False

    def c_at(self, p):
        return float(self.c[int(p[1] / RES), int(p[0] / RES)])


# --------------------------------------------------------------------------- planner
BASE = dict(w_path=3.0, w_info=0.15, w_col=600.0, w_smooth=0.05, w_risk_l=2.6,
            w_dose=30.0, Dmax=4.0, N=320, K=10, dt=1.5, lam=0.30,
            vmax=0.75, wmax=1.30, w_glob=4.2, d_safe=0.62, R_thr=0.45, d_stand=3.2,
            # detection model (Sec. 4.1): p_d = clip(a*exp(-b*min(c,2))*(1-c*d/rmax), lo, hi)
            pd_a=0.95, pd_b=0.45, pd_c=0.50, pd_lo=0.03, pd_hi=0.97, pd_cap=2.0,
            sig0=0.28, sigk=0.075, decim=0.45,
            # tail-risk variant (CVaR-surrogate of the learned-forecast planner)
            cvar=0.0, cvar_beta=0.8, soft=0.0)
METHODS = {'FR': dict(mode='none'), 'SR': dict(mode='static'),
           'IR': dict(mode='instant'), 'BP': dict(mode='pred'),
           'BW': dict(mode='pred', wfil=1.0),
           'CV': dict(mode='pred', cvar=0.8, soft=1)}


def dijkstra(occ, start, goal, cextra, dobs, d_safe):
    INF = 1e18
    D = np.full(occ.shape, INF)
    if occ[goal] or occ[start]:
        return None
    D[start] = 0.0
    prev = {}
    pq = [(0.0, start)]
    gd = dobs
    while pq:
        d, u = heapq.heappop(pq)
        if d > D[u] + 1e-12:
            continue
        if u == goal:
            break
        r, c = u
        for dr, dc, w in NB:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < NY and 0 <= nc < NX) or occ[nr, nc]:
                continue
            pen = w + cextra[nr, nc] + 8.0 * max(0.0, d_safe - gd[nr, nc])
            nd = d + pen
            if nd < D[nr, nc]:
                D[nr, nc] = nd; prev[(nr, nc)] = u
                heapq.heappush(pq, (nd, (nr, nc)))
    if D[goal] >= INF:
        return None
    path = [goal]; u = goal
    while u != start:
        u = prev[u]; path.append(u)
    return path[::-1], D


def seg_clear(p, q, occ, step=0.12):
    d = np.hypot(q[0] - p[0], q[1] - p[1])
    n = max(int(d / step), 2)
    ts = np.linspace(0, 1, n + 1)
    ix = np.clip(((p[0] + ts * (q[0] - p[0])) / RES).astype(int), 0, NX - 1)
    iy = np.clip(((p[1] + ts * (q[1] - p[1])) / RES).astype(int), 0, NY - 1)
    return not occ[iy, ix].any()


def local_mpc(rig, path, Rlist, uncert, dobs, occ, P, rng, vmax, wmax):
    N, K, dt = P['N'], P['K'], P['dt']
    pts = np.array([[c * RES + RES / 2, r * RES + RES / 2] for (r, c) in path])
    d = np.hypot(pts[:, 0] - rig[0], pts[:, 1] - rig[1])
    i0 = int(np.argmin(d))
    arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])))])
    # line-of-sight look-ahead: furthest path point reachable without crossing a wall
    tgt_i = min(i0 + 1, len(pts) - 1)
    for j in range(i0 + 1, len(pts)):
        if arc[j] - arc[i0] > 1.8:
            break
        if seg_clear(rig[:2], pts[j], occ):
            tgt_i = j
        else:
            break
    tgt = pts[tgt_i]

    bear = np.arctan2(tgt[1] - rig[1], tgt[0] - rig[0])
    dv = (bear - rig[2] + np.pi) % (2 * np.pi) - np.pi
    v_nom = float(np.clip(P['vmax'] * (1.0 - 0.75 * min(1.0, abs(dv) / 1.2)), 0.0, vmax))
    clr = float(dobs[int(rig[1] / RES), int(rig[0] / RES)])
    v_nom *= float(np.clip(clr / 0.75, 0.15, 1.0))
    w_nom = float(np.clip(2.2 * dv, -wmax, wmax))

    ev = ndimage.uniform_filter1d(rng.normal(0, 1, (N, K)), 5, axis=1)
    ew = ndimage.uniform_filter1d(rng.normal(0, 1, (N, K)), 5, axis=1)
    v = np.clip(v_nom + 0.30 * ev, -0.28, vmax)
    w = np.clip(w_nom + 0.55 * ew, -wmax, wmax)

    x = np.full(N, rig[0]); y = np.full(N, rig[1]); th = np.full(N, rig[2])
    xs = np.empty((N, K)); ys = np.empty((N, K))
    for k in range(K):
        th = th + w[:, k] * dt
        x = x + v[:, k] * np.cos(th) * dt
        y = y + v[:, k] * np.sin(th) * dt
        xs[:, k] = x; ys[:, k] = y

    J = np.zeros(N)
    # tracking: stay close to the reference points ahead
    idx = np.clip(i0 + 1 + np.arange(K), 0, len(pts) - 1)
    J += P['w_path'] * np.mean(np.hypot(xs - pts[idx, 0], ys - pts[idx, 1]), axis=1)
    J += 0.9 * np.hypot(xs[:, -1] - pts[min(i0 + K, len(pts) - 1), 0],
                        ys[:, -1] - pts[min(i0 + K, len(pts) - 1), 1])
    dose = np.zeros(N)
    nocc = np.zeros(N)
    rk = np.empty((N, K))
    for k in range(K):
        ix = np.clip((xs[:, k] / RES).astype(int), 0, NX - 1)
        iy = np.clip((ys[:, k] / RES).astype(int), 0, NY - 1)
        r = Rlist[k][iy, ix]
        rk[:, k] = r
        J += P['w_risk_l'] * r * dt
        J -= P['w_info'] * uncert[iy, ix] * dt
        J += P['w_col'] * np.maximum(0.0, P['d_safe'] - dobs[iy, ix])
        nocc += occ[iy, ix]
        J += 0.4 * np.maximum(0.0, -v[:, k])
        dose += r * dt
    if P.get('cvar', 0.0) > 0.0:
        # tail-risk variant: replace the integral over the horizon by the CVaR of the
        # per-step predicted risk (mean of the worst (1-beta) fraction of the K steps),
        # scaled to the same magnitude as the integral so that only the *form* changes
        J -= P['w_risk_l'] * rk.sum(1) * dt
        q = np.sort(rk, axis=1)[:, ::-1]
        kk = max(1, int(round((1.0 - P['cvar_beta']) * K)))
        J += P['w_risk_l'] * q[:, :kk].mean(1) * K * dt
    # mid-point check (avoid tunnelling through 0.5 m walls)
    xm = 0.5 * (xs[:, 1:] + xs[:, :-1]); ym = 0.5 * (ys[:, 1:] + ys[:, :-1])
    ixm = np.clip((xm / RES).astype(int), 0, NX - 1)
    iym = np.clip((ym / RES).astype(int), 0, NY - 1)
    nocc += occ[iym, ixm].sum(1)
    J += 900.0 * nocc
    if P.get('soft', 0.0) > 0.0:
        # soft tail-risk cost: no hard rejection of the window dose (CMU-style CVaR),
        # the excess is penalised weakly instead of excluded
        J += 0.6 * np.maximum(0.0, dose - P['Dmax'])
    else:
        J += P['w_dose'] * np.maximum(0.0, dose - P['Dmax']) ** 2
    J += P['w_smooth'] * np.abs(np.diff(w, axis=1)).sum(1) * dt

    if not np.isfinite(J).all():
        J = np.where(np.isfinite(J), J, 1e6)
    span = float(J.max() - J.min())
    wgt = np.exp(-(J - J.min()) / (P['lam'] * span + 1e-9))
    wgt /= wgt.sum()
    return float((wgt * v[:, 0]).sum()), float((wgt * w[:, 0]).sum())


# --------------------------------------------------------------------------- mission
DBG = bool(__import__('os').environ.get('S2DBG'))


def run(seed, method, T=420.0, record=False, P_extra=None, loc='room'):
    """mission: visit waypoints in order, 5-s panoramic dwell at each one"""
    P = dict(BASE); P.update(P_extra or {})
    mode = METHODS[method]['mode']
    P.update({k: v for k, v in METHODS[method].items() if k != 'mode'})
    sc = Scene(seed, loc=loc)
    occ = sc.occ
    dobs = ndimage.distance_transform_edt(~occ).astype(np.float32) * RES
    known = np.zeros_like(occ)
    rng_pl = np.random.default_rng(seed + 7717)
    rng_sn = np.random.default_rng(seed + 3313)

    rig = np.array([WAYPOINTS[0][0], WAYPOINTS[0][1], 0.0])
    wpi = 1
    state = 'go'
    dwell = 0
    bel = (~occ).astype(np.float32); bel /= bel.sum()
    logb = np.zeros_like(occ, np.float32)
    cest = np.zeros_like(occ, np.float32)
    cobs = np.zeros_like(occ, np.float32)
    Rg, Cg = np.mgrid[0:NY, 0:NX]          # Rg[i,j]=i (row -> y), Cg[i,j]=j (col -> x)
    PX = Cg * RES + RES / 2; PY = Rg * RES + RES / 2

    kr = 22
    ky, kx = np.mgrid[-kr:kr + 1, -kr:kr + 1]
    kern = (1.0 / (1.0 + 0.15 * ((kx * RES) ** 2 + (ky * RES) ** 2))).astype(np.float32)

    hist = {'t': [], 'rmse': [], 'dose': [], 'R': [], 'path': [], 'ent': [], 'viol': []}
    snaps = {'risk': [], 'bel': [], 'Rpred': [], 't': [], 'path': []}
    dose_tot = float(0.0); peak = 0.0
    t_det = None; t_loc = None; obs_n = 0
    plan_time = 0.0; plan_n = 0
    est = np.zeros(2); path = None; last_snap = -99
    stall = 0; anchor = rig[:2].copy(); esc = 0
    last_obs = rig[:2].copy() - 10.0; dbg_last = -1
    hitm = np.zeros_like(occ, bool); A = 0.0; Bv = np.zeros(2)
    n_stand = 0; dose_patrol = 0.0; skip_arr = False
    fc_h = (2, 6, 9); fc_err = {j: [] for j in fc_h}; fc_acc = {j: [] for j in fc_h}; pend = []
    # p_d-weighted / miss-conditioned filter (P['wfil']>0): log weight of the retained
    # detection factors and missed-look factors on the seat grid (nats, <=0)
    WFIL = P.get('wfil', 0.0) > 0.0
    REC = P.get('rec', 0.0) > 0.0
    logW = np.zeros((NY, NX), np.float64); n_miss = 0; evs = []

    def belief_thermal():
        Rb = ndimage.gaussian_filter(bel, 1.5)
        s = Rb.sum()
        if s <= 0:
            return np.zeros_like(occ, np.float32)
        Rb = Rb / s
        T = ndimage.convolve(Rb, kern, mode='constant')
        return np.clip(T / (T.max() + 1e-9) * min(1.0, bel.max() * NX * NY * 0.02), 0, 1).astype(np.float32)

    while sc.t < T:
        for _ in range(5):
            sc.step(0.2)
        Rgt = sc.risk()

        # ---------------- perception -------------------------------------
        vis = los_mask(rig[:2], rig[2], occ, sc.fov, sc.rmax)
        known |= vis
        csmp = max(0.0, sc.c_at(rig[:2]) * (1 + rng_sn.normal(0, .10)) + rng_sn.normal(0, .02))
        cobs[int(rig[1] / RES), int(rig[0] / RES)] = csmp
        cest = 0.85 * cest + 0.15 * ndimage.uniform_filter(cobs, 5)
        cest[occ] = 0

        dca = float(np.hypot(*(sc.fire - rig[:2])))
        ang = np.arctan2(sc.fire[1] - rig[1], sc.fire[0] - rig[0])
        in_fov = abs((ang - rig[2] + np.pi) % (2 * np.pi) - np.pi) < sc.fov / 2
        # during a dwell the pan-tilt head sweeps a full 0-360 deg panorama, so the
        # azimuth window is relaxed to the whole circle (bearing is no longer a gate)
        seen = (in_fov or state == 'dwell') and dca < sc.rmax \
            and visible_point(rig[:2], sc.fire, occ, sc.rmax) and sc.t >= sc.t_ign

        # ---- Bayesian fusion of (correlated) detections --------------------
        #      one effective observation per 0.45 m of travel / per dwell second
        if np.hypot(*(rig[:2] - last_obs)) > P['decim'] or state == 'dwell':
            last_obs = rig[:2].copy()
            fc = (int(np.clip(sc.fire[1] / RES, 0, NY - 1)), int(np.clip(sc.fire[0] / RES, 0, NX - 1)))
            pf = float(np.clip(P['pd_a'] * np.exp(-P['pd_b'] * min(sc.c_at(rig[:2]), P['pd_cap']))
                               * (1 - P['pd_c'] * dca / sc.rmax), P['pd_lo'], P['pd_hi'])) \
                if seen else 0.0
            fired = rng_sn.random() < pf
            if fired:
                sig = P['sig0'] + P['sigk'] * dca
                z = sc.fire + rng_sn.normal(0, sig, 2)
                A += 1.0 / sig ** 2
                Bv += z / sig ** 2
                hitm |= ((PX - z[0]) ** 2 + (PY - z[1]) ** 2) < (2.2 * sig) ** 2
                obs_n += 1
                if t_det is None:
                    t_det = sc.t
            # likelihood weighting for the corrected filter: the same look either retains
            # a detection (factor p_d) or is a missed look (factor 1 - p_d), for every
            # candidate seat inside the swept view V; seats outside V are unaffected
            if WFIL and sc.t >= sc.t_ign:
                if state == 'dwell':
                    V = los_mask(rig[:2], 0.0, occ, 2 * np.pi, sc.rmax, nray=180)
                else:
                    V = vis
                rr = np.hypot(PX - rig[0], PY - rig[1])
                base = P['pd_a'] * np.exp(-P['pd_b'] * min(max(csmp, 0.0), P['pd_cap']))
                pdx = np.clip(base * (1 - P['pd_c'] * rr / sc.rmax), P['pd_lo'], P['pd_hi'])
                if fired:
                    logW[V] += np.log(pdx[V])
                else:
                    logW[V] += np.log1p(-pdx[V]); n_miss += 1
            if REC and sc.t >= sc.t_ign:
                evs.append((float(sc.t), state == 'dwell', float(rig[0]), float(rig[1]),
                            float(rig[2]), float(csmp), bool(fired),
                            float(z[0]) if fired else 0.0, float(z[1]) if fired else 0.0,
                            float(P['sig0'] + P['sigk'] * dca) if fired else 0.0))

        if A > 0:
            q = A * (PX ** 2 + PY ** 2) - 2.0 * (Bv[0] * PX + Bv[1] * PY)
            lp = -0.5 * q + (logW if WFIL else 0.0)
            bel = np.exp(lp - lp.max()).astype(np.float32)
        elif WFIL:
            # no retained detection yet: the prior over observed free space, reweighted
            # by the missed-look factors only
            bel = np.exp(logW - logW.max()).astype(np.float32)
        else:
            bel = ((~occ) & known).astype(np.float32)
        bel[occ] = 0.0
        bel[~known] = 0.0
        s = bel.sum()
        bel = bel / s if s > 0 else ((~occ) & known).astype(np.float32)
        ent = float(-(bel[bel > 0] * np.log(bel[bel > 0])).sum())
        mask_est = hitm if hitm.any() else (~occ)
        kk = np.unravel_index(np.argmax(np.where(mask_est, bel, -1.0)), bel.shape)
        est = np.array([kk[1] * RES + RES / 2, kk[0] * RES + RES / 2])
        if A == 0:
            # no detection yet: the posterior is the uniform prior over observed free
            # space, reported at its centroid (the prior mean of Sec. 4.1)
            w = ((~occ) & known)
            if w.any():
                yy, xx = np.nonzero(w)
                est = np.array([xx.mean() * RES + RES / 2, yy.mean() * RES + RES / 2])
        rmse = float(np.hypot(*(est - sc.fire)))
        if rmse < 1.0 and sc.t >= sc.t_ign and t_loc is None:
            t_loc = sc.t

        # ---------------- risk field -------------------------------------
        Tbel = belief_thermal()
        if mode == 'none':
            Rfield = np.zeros_like(occ, np.float32)
            Rlist = [Rfield] * P['K']
        elif mode == 'static':
            Rfield = Tbel
            Rlist = [Rfield] * P['K']
        elif mode == 'instant':
            Rfield = np.clip(0.6 * Tbel + 0.4 * np.clip(cest / sc.cref, 0, 1.2), 0, 1).astype(np.float32)
            Rlist = [Rfield] * P['K']
        else:
            Rb = bel / bel.sum()
            # sensor-in-the-loop gain calibration of the physics forecast:
            # the measured smoke at the robot's own pose anchors the model scale
            g_meas = float(csmp)
            g_mod = float(cest[int(rig[1] / RES), int(rig[0] / RES)])
            gain = float(np.clip(g_meas / max(g_mod, 1e-3), 0.25, 6.0)) if (A > 0 and g_meas > 0.05) else 1.0
            cc = cest.copy(); lst = []
            nsub = max(1, int(round(P['dt'] / 0.5)))
            dts = P['dt'] / nsub
            for j in range(P['K']):
                Sj = Rb * (sc.q_t(sc.t + (j + 1) * P['dt']) * 1.0)
                for _ in range(nsub):
                    cc = adv_diffuse(cc, sc.u, sc.D, dts, RES, occ, sc.k)
                    cc = cc + Sj * dts
                lst.append(np.clip(0.5 * Tbel + 0.55 * np.clip(gain * cc / sc.cref, 0, 1.2), 0, 1).astype(np.float32))
            Rlist = lst
            Rfield = lst[0]

        # ---------------- forecast-skill logging -------------------------
        kstep = int(round(sc.t))
        if plan_n % 4 == 0 and mode != 'none':
            for j in fc_h:
                pend.append((kstep + int(round(j * P['dt'])), j, Rlist[min(j, len(Rlist) - 1)].copy()))
        keep = []
        for (tk, j, Rf) in pend:
            if tk <= kstep:
                mz = (~occ) & (Rgt > 0.10)
                if mz.sum() < 25:
                    mz = ~occ
                fc_err[j].append(float(np.abs(Rf - Rgt)[mz].mean()))
                a1 = Rf[mz] - Rf[mz].mean(); a2 = Rgt[mz] - Rgt[mz].mean()
                den = float(np.sqrt((a1 ** 2).sum() * (a2 ** 2).sum()))
                if den > 1e-9:
                    fc_acc[j].append(float((a1 * a2).sum() / den))
            else:
                keep.append((tk, j, Rf))
        pend = keep

        # ---------------- motion -----------------------------------------
        wp = np.array(WAYPOINTS[wpi], float)
        cwp = (int(np.clip(wp[1] / RES, 0, NY - 1)), int(np.clip(wp[0] / RES, 0, NX - 1)))
        # hazard-aware stand-off policy: if the target room is (or will be) too hot,
        # inspect it from a doorway stand-off pose instead of entering
        if float(Rfield[cwp]) > P['R_thr']:
            dd = rig[:2] - wp
            dd = dd / max(float(np.linalg.norm(dd)), 1e-6)
            goal = wp + P['d_stand'] * dd
            stand = True
        else:
            goal = wp
            stand = False
        t0 = time.perf_counter()
        if state == 'dwell':
            v, w = 0.0, 0.95
            dwell += 1
            if dwell >= 8:
                dwell = 0; state = 'go'
                if wpi < len(WAYPOINTS) - 1:
                    wpi += 1; skip_arr = True
                path = None
        else:
            if path is None or int(sc.t) % 4 == 0:
                gi = (int(np.clip(goal[1] / RES, 0, NY - 1)), int(np.clip(goal[0] / RES, 0, NX - 1)))
                if mode == 'pred':
                    d0 = dijkstra(occ, (int(rig[1] / RES), int(rig[0] / RES)), gi,
                                  np.zeros_like(occ), dobs, P['d_safe'])
                    if d0 is not None:
                        _, Dfield = d0
                        tarr = np.clip(Dfield / max(P['vmax'] * 0.55, 0.1), 0, P['K'] - 1).astype(int)
                        Rtime = np.zeros_like(occ, np.float32)
                        for j in range(P['K']):
                            m = (tarr == j)
                            if m.any():
                                Rtime[m] = Rlist[j][m]
                        cex = P['w_glob'] * Rtime
                    else:
                        cex = P['w_glob'] * Rlist[0]
                else:
                    cex = P['w_glob'] * Rfield
                gp = dijkstra(occ, (int(rig[1] / RES), int(rig[0] / RES)), gi,
                              cex, dobs, P['d_safe'])
                if gp is not None:
                    path = gp[0]
            uncert = ndimage.uniform_filter((~known & ~occ).astype(np.float32), 9)
            if path is not None:
                v, w = local_mpc(rig, path, Rlist, uncert, dobs, occ, P, rng_pl, P['vmax'], P['wmax'])
            else:
                v, w = 0.0, 0.95
        plan_time += time.perf_counter() - t0
        plan_n += 1

        nsub2 = 5
        for _ in range(nsub2):
            rig[2] = (rig[2] + w * 0.1 + np.pi) % (2 * np.pi) - np.pi
            nxp = rig[0] + v * 0.1 * np.cos(rig[2])
            nyp = rig[1] + v * 0.1 * np.sin(rig[2])
            if occ[int(np.clip(nyp / RES, 0, NY - 1)), int(np.clip(nxp / RES, 0, NX - 1))]:
                break
            rig[0], rig[1] = nxp, nyp

        if DBG and abs(sc.t-215)<0.6:
            ci=int(rig[1]/RES); cj=int(rig[0]/RES)
            print("DBG t=%.1f state=%s pos=(%.2f,%.2f) yaw=%.2f v=%.2f path=%s"%(sc.t,state,rig[0],rig[1],rig[2],v,path is not None))
            print("  occ block:\n", occ[ci-1:ci+2, cj-1:cj+2].astype(int))
            print("  dobs block:\n", np.round(dobs[ci-1:ci+2, cj-1:cj+2],2))
            print("  esc",esc,"stall",stall)
        if DBG and int(sc.t) % 40 == 0 and int(sc.t) != dbg_last:
            dbg_last = int(sc.t)
            print('  [%3d] A=%.2f est=(%.2f,%.2f) rmse=%.2f obs=%d' % (
                dbg_last, A, est[0], est[1], rmse, obs_n))
        # stall recovery: back off and re-plan
        if state == 'go':
            if np.hypot(*(rig[:2] - anchor)) > 0.4:
                anchor = rig[:2].copy(); stall = 0
            else:
                stall += 1
                if stall > 8:
                    esc = 3
                    stall = 0; anchor = rig[:2].copy(); path = None
                    rig[2] += rng_pl.uniform(-1.5, 1.5)
        if esc > 0:
            for _ in range(10):
                bx = rig[0] - 0.05 * np.cos(rig[2]); by = rig[1] - 0.05 * np.sin(rig[2])
                if occ[int(np.clip(by / RES, 0, NY - 1)), int(np.clip(bx / RES, 0, NX - 1))]:
                    break
                rig[0], rig[1] = bx, by
            esc -= 1

        Rnow = float(Rgt[int(rig[1] / RES), int(rig[0] / RES)])
        dose_tot += Rnow; peak = max(peak, Rnow)

        hist['t'].append(sc.t); hist['rmse'].append(rmse); hist['dose'].append(dose_tot)
        hist['R'].append(Rnow); hist['ent'].append(ent)
        hist['path'].append([rig[0], rig[1], Rnow, v, rig[2]])
        hist['viol'].append(1.0 if Rnow > 0.6 else 0.0)

        if record and int(sc.t) % 20 == 0 and int(sc.t) != last_snap:
            last_snap = int(sc.t)
            snaps['risk'].append(Rgt.astype(np.float32))
            snaps['bel'].append(bel.astype(np.float32))
            snaps['Rpred'].append(np.array(Rlist[-1] if mode == 'pred' else Rlist[0], np.float32))
            snaps['t'].append(float(sc.t)); snaps['path'].append(list(rig))

        if (not skip_arr) and state == 'go' and np.hypot(*(goal - rig[:2])) < 1.3:
            state = 'dwell'; dwell = 0
            if stand:
                n_stand += 1
            if wpi == len(WAYPOINTS) - 1:
                break
        skip_arr = False

    p = np.array(hist['path'])
    res = dict(seed=seed, method=method, loc=loc, t_end=float(sc.t), t_detect=t_det, t_loc=t_loc,
               rmse_final=float(hist['rmse'][-1]), rmse_min=float(np.min(hist['rmse'])),
               dose=dose_tot, dose_peak=peak,
               viol=float(np.mean(hist['viol'])) if hist['viol'] else 0.0,
               path_len=float(np.sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1])))),
               plan_ms=1000 * plan_time / max(plan_n, 1), obs_n=int(obs_n),
               ent_final=float(hist['ent'][-1]), wpi=wpi,
               n_stand=int(n_stand), filt=('w' if WFIL else 'g'), n_miss=int(n_miss))
    res['fc_err'] = {int(k): (float(np.mean(v)) if len(v) >= 3 else None) for k, v in fc_err.items()}
    res['fc_acc'] = {int(k): (float(np.mean(v)) if len(v) >= 3 else None) for k, v in fc_acc.items()}
    kf = known & (~occ)
    res['wspan'] = float(logW[kf].max() - logW[kf].min()) if (WFIL and kf.any()) else 0.0
    res['_hist'] = hist; res['_snaps'] = snaps; res['_known'] = known.copy(); res['_A'] = A; res['_B'] = Bv.copy()
    res['_events'] = evs
    res['_scene'] = dict(fire=sc.fire.tolist(), u=sc.u.tolist(), occ=occ.astype(np.uint8),
                         Rgt=sc.risk().astype(np.float32), t_ign=sc.t_ign, geo=sc.geo)
    return res


# --------------------------------------------------------------------------- cli
if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'quick'
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rd = os.path.join(root, 'results'); os.makedirs(rd, exist_ok=True)
    if mode == 'quick':
        for m in ('FR', 'BP'):
            t0 = time.time()
            r = run(1, m, T=420.0)
            print('%-3s t_end=%.0f wpi=%d rmse=%.2f dose=%.2f peak=%.2f viol=%.2f tloc=%s obs=%d '
                  'len=%.0f plan=%.1fms (%.1fs)'
                  % (m, r['t_end'], r['wpi'], r['rmse_final'], r['dose'], r['dose_peak'],
                     r['viol'], ('%.0f' % r['t_loc']) if r['t_loc'] else 'NA', r['obs_n'],
                     r['path_len'], r['plan_ms'], time.time() - t0), flush=True)
    elif mode == 'mc':
        seeds = [int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else list(range(101, 113))
        out = []
        fn = sys.argv[3] if len(sys.argv) > 3 else 'mc2d.json'
        methods = sys.argv[4].split(',') if len(sys.argv) > 4 else ['FR', 'SR', 'IR', 'BP']
        locs = sys.argv[5].split(',') if len(sys.argv) > 5 else ['room']
        # optional parameter override, e.g.  S2P="pd_b=0.25,decim=0.90"  (sensitivity runs)
        PE = {}
        if os.environ.get('S2P'):
            for tok in os.environ['S2P'].split(','):
                k, v = tok.split('=')
                PE[k.strip()] = float(v)
        for lc in locs:
            for m in methods:
                for s in seeds:
                    t0 = time.time()
                    r = run(s, m, T=560.0, loc=lc, P_extra=PE)
                    for kk in [k for k in list(r) if k.startswith('_')]:
                        r.pop(kk)
                    out.append(r)
                    print('%-8s %-3s s=%-4d rmse=%.2f dose=%.1f pk=%.2f viol=%.3f stand=%d tloc=%s len=%.0f (%.1fs)'
                          % (lc, m, s, r['rmse_final'], r['dose'], r['dose_peak'], r['viol'],
                             r['n_stand'], ('%.0f' % r['t_loc']) if r['t_loc'] else 'NA',
                             r['path_len'], time.time() - t0), flush=True)
                    with open(os.path.join(rd, fn), 'w') as f:
                        json.dump(out, f, indent=1)
