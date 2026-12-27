# -*- coding: utf-8 -*-
"""
BPDC -- Layer-2 (3-D, system level) simulation.

Three-storey office wing reconstructed at 0.50 m voxel resolution:
  * 3-D advection / buoyant rise / turbulent diffusion of smoke, with a
    flux-limited sub-grid model for every door opening (multi-zone treatment)
  * a stair shaft open through all slabs -> stack effect, floors 2-3 charged
  * t-squared (NFPA fast) heat-release growth
  * sensing emulated at on-board-suite level (RS-LiDAR-16 + panning D435i)
  * 3-D evidential fire-source belief and risk-weighted 2.5-D routing

Outputs results/layer2.npz
"""
import numpy as np, os, sys, time
from collections import deque

RES = 0.50
NX, NY, NZ = 72, 48, 19                 # 36 m x 24 m x 9.5 m
SLAB = [0, 6, 12, 18]                   # slab voxel planes
FLOORS = [(1, 5), (7, 11), (13, 17)]    # interior z-range per storey
CW_N, CW_S = 17, 29                     # corridor walls (north / south)
STAIR = (60, 70, 18, 29)                # x0,x1,y0,y1 shaft (corridor east end)
SHAFT_DOOR = (22, 26)                   # y-range of the shaft door
XDIV = (18, 36, 54)                     # room dividers
XDOOR_N = (4, 26, 46)                   # corridor doors, north side
XDOOR_S = (6, 30, 50)


def make_building():
    occ = np.ones((NX, NY, NZ), bool)
    for z0, z1 in FLOORS:
        occ[1:NX - 1, 1:NY - 1, z0:z1 + 1] = False
    for z0, z1 in FLOORS:
        zs = slice(z0, z1 + 1)
        occ[1:NX - 1, CW_N, zs] = True
        occ[1:NX - 1, CW_S, zs] = True
        for xw in XDIV:
            occ[xw, 1:CW_N, zs] = True
            occ[xw, CW_S + 1:NY - 1, zs] = True
            occ[xw, 8:11, zs] = False                  # room-pair doorway (N)
            occ[xw, 36:39, zs] = False                 # room-pair doorway (S)
        for xd in XDOOR_N:
            occ[xd:xd + 2, CW_N, zs] = False
        for xd in XDOOR_S:
            occ[xd:xd + 2, CW_S, zs] = False
    # stair shaft: west wall with a door on every storey
    occ[STAIR[0] - 1, STAIR[2]:STAIR[3], :] = True
    for z0, z1 in FLOORS:
        zs = slice(z0, z1 + 1)
        occ[STAIR[0]:STAIR[1], STAIR[2]:STAIR[3], zs] = False
        occ[STAIR[0] - 1, SHAFT_DOOR[0]:SHAFT_DOOR[1], zs] = False
    for k in SLAB:                                     # slab openings above shaft
        occ[STAIR[0]:STAIR[1], STAIR[2]:STAIR[3], k] = False
    return occ


def build_doors():
    """cell pairs straddling each opening -> sub-grid (multi-zone) exchange"""
    IA, IB = [], []
    for z0, z1 in FLOORS:
        for k in range(z0, z1 + 1):
            for xd in XDOOR_N:
                for x in range(xd, xd + 2):
                    IA.append((x, CW_N - 1, k)); IB.append((x, CW_N + 1, k))
            for xd in XDOOR_S:
                for x in range(xd, xd + 2):
                    IA.append((x, CW_S - 1, k)); IB.append((x, CW_S + 1, k))
            for xw in XDIV:
                for y in range(8, 11):
                    IA.append((xw - 1, y, k)); IB.append((xw + 1, y, k))
                for y in range(36, 39):
                    IA.append((xw - 1, y, k)); IB.append((xw + 1, y, k))
            for y in range(SHAFT_DOOR[0], SHAFT_DOOR[1]):
                IA.append((STAIR[0] - 2, y, k)); IB.append((STAIR[0], y, k))
    return np.array(IA, np.int32), np.array(IB, np.int32)


def adv3(s, u, vb, D, dt, h, occ, k):
    """first-order upwind (x,y) + buoyant (z) + isotropic diffusion, solid walls"""
    def nb(ax, d):
        v = np.roll(s, d, axis=ax)
        w = np.roll(occ, d, axis=ax)
        return np.where(w, s, v)
    sxm, sxp = nb(0, 1), nb(0, -1)
    sym, syp = nb(1, 1), nb(1, -1)
    szm, szp = nb(2, 1), nb(2, -1)
    fx = np.where(u[0] >= 0, u[0] * (s - sxm), u[0] * (sxp - s)) / h
    fy = np.where(u[1] >= 0, u[1] * (s - sym), u[1] * (syp - s)) / h
    fz = np.where(vb >= 0, vb * (s - szm), vb * (szp - s)) / h
    lap = (sxp + sxm + syp + sym + szp + szm - 6.0 * s) / (h * h)
    s = s + dt * (-fx - fy - fz + D * lap) - dt * k * s
    s[occ] = 0.0
    np.maximum(s, 0.0, out=s)
    return s


class Building:
    def __init__(self, seed=7, q=1.0, tau=80.0, t_ign=30.0, vdoor=1.00):
        rng = np.random.default_rng(seed)
        self.occ = make_building()
        self.fire = np.array([24.0, 4.5, 5.0])
        self.fire[0] += rng.uniform(-0.8, 0.8)
        self.fire[1] += rng.uniform(-0.6, 0.6)
        self.u = np.array([0.10, 0.05])
        self.q, self.tau, self.t_ign = q, tau, t_ign
        self.sref = 8.0 * q
        self.s = np.zeros((NX, NY, NZ), np.float32)
        self.t = 0.0
        self.rng = rng
        self.ia, self.ib = build_doors()
        self.vdoor = float(vdoor)
        self.geo = self._geo2d()

    def _geo2d(self):
        occ2 = self.occ[:, :, FLOORS[1][0] + 2]
        c0 = (int(self.fire[0] / RES), int(self.fire[1] / RES))
        d = np.full((NX, NY), -1, np.int32)
        d[c0] = 0
        qq = deque([c0])
        while qq:
            i, j = qq.popleft()
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = i + di, j + dj
                if 0 <= a < NX and 0 <= b < NY and (not occ2[a, b]) and d[a, b] < 0:
                    d[a, b] = d[i, j] + 1
                    qq.append((a, b))
        out = d.astype(np.float32) * RES
        out[d < 0] = 80.0
        return out

    def q_t(self, t=None):
        t = self.t if t is None else t
        g = max(0.0, t - self.t_ign)
        return self.q * (0.12 + 0.88 * (1.0 - np.exp(-(g / self.tau) ** 2)))

    def step(self, dt=0.15):
        if self.t >= self.t_ign:
            rf = float(np.clip(0.20 * (self.t - self.t_ign), 0.4, 1.0))
            i0 = int((self.fire[0] - rf) / RES); i1 = int((self.fire[0] + rf) / RES) + 1
            j0 = int((self.fire[1] - rf) / RES); j1 = int((self.fire[1] + rf) / RES) + 1
            k0 = int((self.fire[2] - rf) / RES); k1 = int((self.fire[2] + rf) / RES) + 1
            box = ~self.occ[i0:i1, j0:j1, k0:k1]
            self.s[i0:i1, j0:j1, k0:k1] += (self.q_t() * dt) * box
        peak = float(self.s.max()) + 1e-6
        vb = 0.45 * np.clip(self.s / max(0.25 * peak, 1e-6), 0.0, 1.0)
        self.s = adv3(self.s, self.u, vb, 0.15, dt, RES, self.occ, 0.0035)
        exf = min(self.vdoor * dt / RES, 0.45)
        a = self.s[self.ia[:, 0], self.ia[:, 1], self.ia[:, 2]]
        b = self.s[self.ib[:, 0], self.ib[:, 1], self.ib[:, 2]]
        d = exf * (a - b)
        np.add.at(self.s, (self.ia[:, 0], self.ia[:, 1], self.ia[:, 2]), -d)
        np.add.at(self.s, (self.ib[:, 0], self.ib[:, 1], self.ib[:, 2]), d)
        np.clip(self.s, 0.0, 5.0e3, out=self.s)
        self.t += dt

    def risk(self):
        Zg = np.arange(NZ)[None, None, :] * RES
        Tn = 1.0 / (1.0 + 0.12 * self.geo[:, :, None] ** 2) * np.exp(-0.30 * Zg)
        R = np.clip(0.55 * Tn + 0.55 * np.clip(self.s / self.sref, 0.0, 1.2), 0.0, 1.0)
        if self.t >= self.t_ign:
            Xg = np.arange(NX)[:, None, None] * RES
            Yg = np.arange(NY)[None, :, None] * RES
            d2 = (Xg - self.fire[0]) ** 2 + (Yg - self.fire[1]) ** 2
            rf = float(np.clip(0.20 * (self.t - self.t_ign), 0.4, 1.0))
            # the fire ball may not punch through a slab: keep it in free cells of
            # the fire storey only
            m = (d2 < rf ** 2) & (np.abs(Zg - self.fire[2]) < min(rf, 1.0)) & (~self.occ)
            R[m] = 1.0
        return R.astype(np.float32)


# ------------------------------------------------------------------ sensing
LIDAR_EL = np.deg2rad(np.linspace(-15, 15, 16))
D435_FOV = (np.deg2rad(87), np.deg2rad(58))


def lidar_scan(occ, pose, yaw, n_az=180, rmax=30.0, step=0.50):
    az = yaw + np.linspace(-np.pi, np.pi, n_az, endpoint=False)
    A, E = np.meshgrid(az, LIDAR_EL, indexing='ij')
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    ds = np.arange(0.5, rmax, step)
    P = pose[None, None, :] + ds[None, :, None] * d[:, None, :]
    ii = np.clip((P[..., 0] / RES).astype(int), 0, NX - 1)
    jj = np.clip((P[..., 1] / RES).astype(int), 0, NY - 1)
    kk = np.clip((P[..., 2] / RES).astype(int), 0, NZ - 1)
    hit = occ[ii, jj, kk]
    anyh = hit.any(1)
    first = np.where(anyh, hit.argmax(1), ds.size - 1)
    pts = np.where(anyh[:, None], P[np.arange(P.shape[0]), first], np.nan)
    return pts


def los3(occ, a, b, step=0.25):
    d = np.linalg.norm(b - a)
    n = max(int(d / step), 2)
    ts = np.linspace(0, 1, n + 1)[1:-1]
    P = a[None, :] + ts[:, None] * (b - a)[None, :]
    ii = np.clip((P[:, 0] / RES).astype(int), 0, NX - 1)
    jj = np.clip((P[:, 1] / RES).astype(int), 0, NY - 1)
    kk = np.clip((P[:, 2] / RES).astype(int), 0, NZ - 1)
    return not occ[ii, jj, kk].any()


# ------------------------------------------------------------------ mission
def floor_of(z):
    k = int(z / RES)
    for fi, (z0, z1) in enumerate(FLOORS):
        if z0 <= k <= z1:
            return fi
    return 0


def seg_free(occ, zk, a, b, step=0.08):
    """in-plane collision check on one storey, sampled finely enough that a
    1-voxel (0.5 m) partition can never be stepped over"""
    d = float(np.hypot(b[0] - a[0], b[1] - a[1]))
    n = max(int(d / step), 1)
    for i in range(n + 1):
        t = i / n
        x = a[0] + t * (b[0] - a[0])
        y = a[1] + t * (b[1] - a[1])
        if occ[int(x / RES), int(y / RES), zk]:
            return False
    return True


def bfs_path(occ, zk, a, b):
    """4-neighbour shortest path on the free cells of a storey (a, b in voxels)"""
    if occ[a[0], a[1], zk] or occ[b[0], b[1], zk]:
        return None
    prev = {}
    seen = np.zeros((NX, NY), bool)
    seen[a] = True
    qq = deque([a])
    while qq:
        c = qq.popleft()
        if c == b:
            break
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (c[0] + di, c[1] + dj)
            if 0 <= n[0] < NX and 0 <= n[1] < NY and not seen[n] and not occ[n[0], n[1], zk]:
                seen[n] = True
                prev[n] = c
                qq.append(n)
    if not seen[b]:
        return None
    out = [b]
    while out[-1] != a:
        out.append(prev[out[-1]])
    return out[::-1]


WPS = []
for _f in range(3):
    WPS += [(6.0, 11.4, _f), (16.0, 11.4, _f), (26.0, 11.4, _f),
            (20.0, 5.4, _f), (20.0, 17.4, _f)]


def z_of_floor(f):
    return (FLOORS[f][0] + 3) * RES      # 1.5 m payload height


def run3d(seed=7, T=420.0, record=True, vdoor=1.00):
    B = Building(seed=seed, vdoor=vdoor)
    occ = B.occ
    rng = np.random.default_rng(seed + 11)
    pose = np.array([3.0, 11.4, z_of_floor(0)])
    yaw = 0.0
    wpi = 0
    bel_A = 0.0; bel_B = np.zeros(3); det = 0
    t_det = None
    traj = []; smoke_snaps = []; t_snaps = []; risk_snaps = []; lidar_snaps = []
    rt = []; rr = []          # robot-pose risk sampled every tick (true time history)
    path = None; path_key = None; mission_done = False

    while B.t < T:
        for _ in range(6):
            B.step(0.15)

        # ---- 2.5-D waypoint tracking: BFS route on the storey, stair for levels
        wpx, wpy, wpf = WPS[wpi]
        cf = floor_of(pose[2])
        zk = int(pose[2] / RES)
        if mission_done:
            dz = 0.0; gx, gy = pose[0], pose[1]
        elif cf != wpf:
            gx = (STAIR[0] + STAIR[1]) / 2 * RES
            gy = (STAIR[2] + STAIR[3]) / 2 * RES
            dz = z_of_floor(wpf) - pose[2]
        else:
            gx, gy = wpx, wpy
            dz = 0.0
        key = (wpi, cf, int(gx / RES), int(gy / RES))
        if path is None or path_key != key:
            gp = bfs_path(occ, zk, (int(pose[0] / RES), int(pose[1] / RES)),
                          (int(np.clip(gx / RES, 0, NX - 1)), int(np.clip(gy / RES, 0, NY - 1))))
            path = [(c[0] * RES + RES / 2, c[1] * RES + RES / 2) for c in gp] if gp else None
            path_key = key
        if path:
            # pure pursuit with line-of-sight smoothing: aim at the farthest
            # node still within 1.6 m and directly visible
            tgt = path[-1]
            for px, py in reversed(path):
                dd = float(np.hypot(px - pose[0], py - pose[1]))
                if dd > 1.6:
                    continue
                if seg_free(occ, zk, (pose[0], pose[1]), (px, py)):
                    tgt = (px, py); break
            dx, dy = tgt[0] - pose[0], tgt[1] - pose[1]
            dist = float(np.hypot(dx, dy))
            if dist > 0.05:
                yaw = np.arctan2(dy, dx)
                stp = min(0.75 * 0.9, dist)
                nx = pose[0] + stp * dx / dist
                ny = pose[1] + stp * dy / dist
                if not occ[int(nx / RES), int(ny / RES), zk]:
                    pose[0], pose[1] = nx, ny
        if abs(dz) > 0.05 and np.hypot(pose[0] - gx, pose[1] - gy) < 1.2:
            pose[2] += np.clip(dz, -0.4, 0.4)
        if cf == wpf and np.hypot(pose[0] - wpx, pose[1] - wpy) < 1.0:
            if wpi == len(WPS) - 1:
                mission_done = True
            else:
                wpi += 1
            path = None

        # ---- sensing: panning RGB-D head, azimuth-free within the 8 m range
        d_fire = float(np.linalg.norm(B.fire - pose))
        pf = 0.0
        if B.t >= B.t_ign and d_fire <= 8.0:
            el = np.arctan2(B.fire[2] - pose[2],
                            np.hypot(B.fire[0] - pose[0], B.fire[1] - pose[1]))
            if abs(el) < D435_FOV[1] / 2 and los3(occ, pose, B.fire):
                cs = float(B.s[int(pose[0] / RES), int(pose[1] / RES), int(pose[2] / RES)])
                pf = float(np.clip(0.95 * np.exp(-0.35 * min(cs, 2.0)) *
                                   (1 - 0.35 * d_fire / 8.0), 0.05, 0.97))
        if rng.random() < pf:
            sig = 0.30 + 0.055 * d_fire
            z = B.fire + rng.normal(0, sig, 3)
            bel_A += 1.0 / sig ** 2
            bel_B += z / sig ** 2
            det += 1
            if t_det is None:
                t_det = B.t

        traj.append([pose[0], pose[1], pose[2], yaw, float(B.t)])
        if record:
            Rr = B.risk()
            ii = min(max(int(pose[0] / RES), 0), NX - 1)
            jj = min(max(int(pose[1] / RES), 0), NY - 1)
            kk = min(max(int(pose[2] / RES), 0), NZ - 1)
            rt.append(float(B.t)); rr.append(float(Rr[ii, jj, kk]))
        if record and int(B.t) % 30 == 0 and (not t_snaps or t_snaps[-1] != int(B.t)):
            t_snaps.append(int(B.t))
            smoke_snaps.append(B.s.copy())
            risk_snaps.append(B.risk())
            if int(B.t) % 90 == 0:
                lidar_snaps.append(lidar_scan(occ, pose, yaw, n_az=90))

    est = bel_B / bel_A if bel_A > 0 else pose.copy()
    out = dict(seed=seed, t_end=B.t, fire=B.fire, traj=np.array(traj),
               t_snaps=np.array(t_snaps),
               smoke=np.array(smoke_snaps, np.float16),
               risk=np.array(risk_snaps, np.float16), occ=occ.astype(np.uint8),
               est=est, bel_A=bel_A, det=det,
               t_det=t_det if t_det else -1.0,
               lidar=np.array([np.array(p) for p in lidar_snaps], np.float32),
               route_t=np.array(rt), route_r=np.array(rr),
               res=RES)
    return out


if __name__ == '__main__':
    t0 = time.time()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rd = os.path.join(root, 'results'); os.makedirs(rd, exist_ok=True)
    o = run3d(7, T=float(sys.argv[1]) if len(sys.argv) > 1 else 420.0)
    np.savez_compressed(os.path.join(rd, 'layer2.npz'), **o)
    print('t_end=%.0f det=%d t_det=%.0f err=%.2f m (%.0fs)'
          % (o['t_end'], o['det'], o['t_det'],
             float(np.linalg.norm(o['est'] - o['fire'])), time.time() - t0))
