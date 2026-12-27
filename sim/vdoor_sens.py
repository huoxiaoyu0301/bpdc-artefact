# -*- coding: utf-8 -*-
"""Sensitivity of the 3-D layer to the sub-grid door-exchange velocity v_d.

Five seeds (the Layer-2 campaign) x v_d in {0.5, 1.0, 2.0} m/s.  Only the
exchange closure changes; every other constant is that of sim3d.py.  The
v_d = 1.0 rows must reproduce results/layer2_mc.json to numerical precision.
"""
import json
import os
import time

import numpy as np

import sim3d as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
SEEDS = [7, 11, 13, 17, 19]
VDOORS = [0.5, 1.0, 2.0]

rows = []
for vd in VDOORS:
    for sd in SEEDS:
        t0 = time.time()
        o = S.run3d(sd, T=420.0, record=True, vdoor=vd)
        rt, rr = o['route_t'], o['route_r']
        dose = float(np.trapezoid(rr, rt)) if hasattr(np, 'trapezoid') else float(np.trapz(rr, rt))
        sm = o['smoke'].astype(np.float32)[-1]
        row = dict(vdoor=vd, seed=sd,
                   err=float(np.linalg.norm(o['est'] - o['fire'])),
                   det=int(o['det']),
                   t_end=float(o['t_end']),
                   route_rmax=float(rr.max()),
                   route_rmean=dose / float(o['t_end']),
                   dose=dose,
                   shaft_top=float(sm[60:70, 18:29, 13:18].max()),
                   shaft_bot=float(sm[60:70, 18:29, 1:6].max()),
                   room_other=float(max(sm[:60, :18, 1:6].max(),
                                        sm[:60, :18, 13:18].max())),
                   src_max=float(sm[:60, :18, 7:12].max()),
                   secs=time.time() - t0)
        rows.append(row)
        print('vdoor=%.1f seed=%2d shaft_bot=%.3f top=%.3f other=%.1e routeRmax=%.2f (%.0fs)'
              % (vd, sd, row['shaft_bot'], row['shaft_top'], row['room_other'],
                 row['route_rmax'], row['secs']), flush=True)

json.dump(rows, open(os.path.join(RES, 'vdoor_sens.json'), 'w'), indent=1)
print('done')
