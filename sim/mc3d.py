# -*- coding: utf-8 -*-
"""Multi-seed Layer-2 campaign: repeat the three-storey run over several seeds and
aggregate the system-level indicators reported in the paper."""
import os, json, time
import numpy as np
import sim3d as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')

SEEDS = [7, 11, 13, 17, 19]
rows = []
for sd in SEEDS:
    t0 = time.time()
    o = S.run3d(sd, T=420.0, record=True)
    traj = o['traj']; fire = o['fire']; est = o['est']
    rt = o['route_t']; rr = o['route_r']          # risk at the robot pose over time
    dose = float(np.trapezoid(rr, rt)) if hasattr(np, 'trapezoid') else float(np.trapz(rr, rt))
    sm = o['smoke'].astype(np.float32)[-1]
    row = dict(seed=sd,
               err=float(np.linalg.norm(est - fire)),
               det=int(o['det']), t_det=float(o['t_det']),
               t_end=float(o['t_end']),
               route_rmax=float(rr.max()), route_rmean=dose / float(o['t_end']), dose=dose,
               shaft_top=float(sm[60:70, 18:29, 13:18].max()),
               shaft_bot=float(sm[60:70, 18:29, 1:6].max()),
               room_other=float(max(sm[:60, :18, 1:6].max(), sm[:60, :18, 13:18].max())),
               src_max=float(sm[:60, :18, 7:12].max()),
               wpi=int(o.get('wpi', -1)) if 'wpi' in o else -1,
               secs=time.time() - t0)
    rows.append(row)
    print('seed=%2d err=%.2f det=%2d t_det=%3.0f routeRmax=%.2f shaft %.3f/%.3f other(room)=%.1e (%.0fs)'
          % (sd, row['err'], row['det'], row['t_det'], row['route_rmax'],
             row['shaft_bot'], row['shaft_top'], row['room_other'], row['secs']), flush=True)

json.dump(rows, open(os.path.join(RES, 'layer2_mc.json'), 'w'), indent=1)
for k in ['err', 't_det', 'route_rmax', 'route_rmean', 'shaft_top', 'shaft_bot']:
    v = np.array([r[k] for r in rows])
    print('%-12s mean=%.3f sd=%.3f' % (k, v.mean(), v.std(ddof=1)))
