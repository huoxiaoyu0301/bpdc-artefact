# -*- coding: utf-8 -*-
"""calibrate source strength q (reflective walls + ventilation k)"""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim2d import adv_diffuse, make_world, RES, NX, NY

occ = make_world()
CELL = (10, 30)


def sim(q, k, T=180.0, dt=0.2, wind=0.30):
    c = np.zeros((NY, NX), np.float32)
    u = np.array([0.0, wind])
    t = 0.0
    while t < T:
        c[CELL[0] - 1:CELL[0] + 1, CELL[1] - 1:CELL[1] + 1] += q * dt
        c = adv_diffuse(c, u, 0.09, dt, RES, occ, k)
        t += dt
    prof = [round(float(c[CELL[0], CELL[1] + int(d / RES)]), 3) for d in (1, 2, 4, 6, 8, 12)]
    down = [round(float(c[CELL[0] + int(d / RES), CELL[1]]), 3) for d in (2, 4, 6, 8, 12)]
    return c.max(), prof, down


if __name__ == '__main__':
    for q in (0.2, 0.45, 1.0):
        for k in (0.006, 0.010, 0.020):
            m, prof, down = sim(q, k)
            print('q=%.2f k=%.3f max=%.2f perp=%s downwind=%s' % (q, k, m, prof, down))
