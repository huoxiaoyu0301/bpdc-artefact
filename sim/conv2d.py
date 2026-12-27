"""Grid- and time-refinement study of the 2-D transport operator (paper Sec. 4.4).

Isolated test problem, not a mission: a 12 x 8 m free domain, a t^2 fire at (3,4),
uniform wind u=(0.30,0), D=0.14 m^2/s, k=0.005 1/s, T=120 s.  The operator is exactly the
one of sim2d.adv_diffuse (first-order upwind advection + 5-point Laplacian + source), with
the source written as a *volumetric* rate so that the injected mass is h-independent.

Output: results/conv2d.json + printed table
    h, dt, |c_h - c_ref|_2 / |c_ref|_2 (block-averaged), observed order,
    peak concentration, and the value at three probe points.
"""
import json
import os

import numpy as np
from skimage.measure import block_reduce

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LX, LY = 12.0, 8.0
UX, UY = 0.30, 0.0
D, K = 0.14, 0.005
SEAT = (3.0, 4.0)
Q0, TAU = 1.0, 70.0
RF = 1.0
PROBES = [(3.0, 4.0), (6.0, 4.0), (9.0, 2.0)]


def q_t(t):
    return Q0 * (0.12 + 0.88 * (1.0 - np.exp(-((t / TAU) ** 2))))


def source_rate(t):
    """volumetric injection rate [1/s] inside the flame ball"""
    return q_t(t) / (np.pi * RF ** 2)


def adv(c, dt, h):
    cf = abs(UX) * dt / h
    cx = np.zeros_like(c)
    # upwind in x (u>0): backward difference
    cx[:, 1:] = c[:, 1:] - c[:, :-1]
    cx[:, 0] = c[:, 0]
    c = c - cf * cx
    # mirror (zero-flux) walls
    c[:, 0] = c[:, 1]
    c[:, -1] = c[:, -2]
    c[0, :] = c[1, :]
    c[-1, :] = c[-2, :]
    lap = np.zeros_like(c)
    lap[1:-1, 1:-1] = (c[1:-1, 2:] + c[1:-1, :-2] + c[2:, 1:-1] + c[:-2, 1:-1]
                       - 4 * c[1:-1, 1:-1])
    c = c + D * dt / h ** 2 * lap
    c = c / (1.0 + K * dt)
    return c


def stable_dt(h, margin=0.15):
    """dt limited by both the CFL number and the diffusion number"""
    return margin * min(h / abs(UX), h ** 2 / D)


def run(h, dt, T=120.0):
    nx, ny = int(round(LX / h)), int(round(LY / h))
    xs = (np.arange(nx) + 0.5) * h
    ys = (np.arange(ny) + 0.5) * h
    X, Y = np.meshgrid(xs, ys)                       # X[i,j]=x of column j
    inside = ((X - SEAT[0]) ** 2 + (Y - SEAT[1]) ** 2) <= RF ** 2
    c = np.zeros((ny, nx))
    n = int(round(T / dt))
    for i in range(n):
        t = i * dt
        # inject an h-independent total mass q_t*dt, spread over the discretised flame ball
        c += inside * (q_t(t) * dt / (inside.sum() * h * h))
        c = adv(c, dt, h)
        c = np.maximum(c, 0.0)
    return c, xs, ys


def interp(c, xs, ys, px, py):
    i = int(np.clip(py / (ys[1] - ys[0]), 0, len(ys) - 1))
    j = int(np.clip(px / (xs[1] - xs[0]), 0, len(xs) - 1))
    return float(c[i, j])


def coarse(c, f):
    """area-average a fine field by an integer factor f"""
    return block_reduce(c, (f, f), np.mean)


table = []
HREF = 0.0625
c_ref, xs_ref, ys_ref = run(HREF, stable_dt(HREF))
ref_norm = float(np.linalg.norm(c_ref))
for h in (0.5, 0.25, 0.125):
    dt = stable_dt(h)
    c, xs, ys = run(h, dt)
    f = int(round(h / HREF))
    cc = coarse(c_ref, f) if f > 1 else c_ref
    err = float(np.linalg.norm(c - cc) / ref_norm)
    table.append(dict(h=h, dt=dt, err=err, cmax=float(c.max()),
                      probes=[interp(c, xs, ys, *p) for p in PROBES]))
    print('h=%.4f dt=%.4f  relL2=%.4f  cmax=%.4f  probes=%s'
          % (h, dt, err, c.max(), ['%.3f' % v for v in table[-1]['probes']]))

# temporal refinement at fixed h (shows the CFL margin is not the error source)
time_tab = []
for mult in (1.0, 0.5, 0.25):
    h = 0.25
    c, _, _ = run(h, mult * stable_dt(h))
    time_tab.append(dict(mult=mult, cmax=float(c.max()), mass=float(c.sum() * h * h)))
    print('temporal  dt x %.2f  cmax=%.4f  mass=%.4f' % (mult, c.max(), c.sum() * h * h))

# observed order
orders = []
for a, b in zip(table[:-1], table[1:]):
    orders.append(float(np.log2(a['err'] / b['err'])))
print('observed order p =', ['%.2f' % p for p in orders])
print('probe values at reference:',
      ['%.3f' % interp(c_ref, xs_ref, ys_ref, *p) for p in PROBES])

json.dump(dict(table=table, time=time_tab, orders=orders, href=HREF,
               probes=[list(p) for p in PROBES],
               ref_probes=[interp(c_ref, xs_ref, ys_ref, *p) for p in PROBES]),
          open(os.path.join(ROOT, 'results', 'conv2d.json'), 'w'), indent=1)
print('written results/conv2d.json')
