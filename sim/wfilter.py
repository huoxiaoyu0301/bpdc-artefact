# -*- coding: utf-8 -*-
"""p_d-weighted / miss-conditioned seat filter check (paper Sec. 3.1, Table 3).

The paper's estimator (Eq. 4) is the Gaussian information filter q, which drops the
retained-detection factor p_d(x_f) and the miss factor 1 - p_d(x_f) of the detection
model (Eq. 5).  This script measures what keeping them does, in two ways on the same
seeds (room family, reference constants):

  replay  : the look record of one BP run (every decimated look with the swept view, the
            measured smoke and whether it fired) is filtered twice, once with q and once
            with the weighted posterior p ~ q * prod p_d * prod (1 - p_d) on the swept
            view.  Same detections, same path: the difference is the filter alone.
  closed  : a full BW run, BPDC planner with p in place of q everywhere the belief is
            used (transport source, entropy, estimate).

  python sim/wfilter.py pilot 101-106   # quick look
  python sim/wfilter.py full            # seeds 101-120, room family (~7 min on 4 cores)
  python sim/wfilter.py table           # rebuild paper/tables/filter_check.tex from JSON
"""
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim2d as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P_REF = dict(S.BASE)
P_REF.update(rmax=8.0, fov=np.deg2rad(87.0))
KEEP = ('seed', 'method', 'loc', 't_end', 't_detect', 't_loc', 'rmse_final', 'rmse_min',
        'dose', 'dose_peak', 'viol', 'path_len', 'obs_n', 'n_miss', 'wspan')


def replay(evs, known, occ, fire, P=P_REF):
    """Re-filter one stored look record with q (Gaussian fusion) and p (weighted)."""
    RES, NX, NY = S.RES, S.NX, S.NY
    Rg, Cg = np.mgrid[0:NY, 0:NX]
    PX = Cg * RES + RES / 2
    PY = Rg * RES + RES / 2
    kf = known & (~occ)
    A = 0.0
    Bx = 0.0
    By = 0.0
    logW = np.zeros((NY, NX))
    hitm = np.zeros((NY, NX), bool)
    ndet = 0
    nmiss = 0
    for (t, dwell, x, y, yaw, c, fired, zx, zy, sig) in evs:
        if fired:
            A += 1.0 / sig ** 2
            Bx += zx / sig ** 2
            By += zy / sig ** 2
            hitm |= ((PX - zx) ** 2 + (PY - zy) ** 2) < (2.2 * sig) ** 2
            ndet += 1
        V = S.los_mask((x, y), 0.0 if dwell else yaw, occ,
                       2 * np.pi if dwell else P['fov'], P['rmax'], nray=180)
        rr = np.hypot(PX - x, PY - y)
        base = P['pd_a'] * np.exp(-P['pd_b'] * min(max(c, 0.0), P['pd_cap']))
        pdx = np.clip(base * (1 - P['pd_c'] * rr / P['rmax']), P['pd_lo'], P['pd_hi'])
        if fired:
            logW[V] += np.log(pdx[V])
        else:
            logW[V] += np.log1p(-pdx[V])
            nmiss += 1

    def est(bel):
        bel = bel.copy()
        bel[~kf] = 0.0
        me = hitm if hitm.any() else (~occ)
        kk = np.unravel_index(np.argmax(np.where(me, bel, -1.0)), bel.shape)
        return np.array([kk[1] * RES + RES / 2, kk[0] * RES + RES / 2])

    out = dict(ndet=ndet, nmiss=nmiss)
    if A > 0:
        q = A * (PX ** 2 + PY ** 2) - 2.0 * (Bx * PX + By * PY)
        bg = np.exp(-0.5 * (q - q.min()))
        lp = -0.5 * q + logW
        lp = lp - lp[kf].max()
        bw = np.exp(lp)
        eg, ew = est(bg), est(bw)
        out['rmse_q'] = float(np.hypot(*(eg - fire)))
        out['rmse_p'] = float(np.hypot(*(ew - fire)))
        out['wspan'] = float(np.ptp(logW[kf]))
        out['shift'] = float(np.hypot(*(eg - ew)))
    else:
        yy, xx = np.nonzero(kf)
        c0 = np.array([xx.mean() * RES + RES / 2, yy.mean() * RES + RES / 2]) if len(yy) else np.zeros(2)
        out['rmse_q'] = out['rmse_p'] = float(np.hypot(*(c0 - fire)))
        out['wspan'] = float(np.ptp(logW[kf])) if kf.any() else 0.0
        out['shift'] = 0.0
    return out


def one_seed(args):
    seed, loc, T = args
    occ = S.make_world()
    rb = S.run(seed, 'BP', T=T, loc=loc, P_extra={'rec': 1.0})
    rep = replay(rb['_events'], rb['_known'], occ, np.array(rb['_scene']['fire']))
    rw = S.run(seed, 'BW', T=T, loc=loc)
    out = dict(seed=seed, loc=loc,
               bp={k: rb[k] for k in KEEP}, bw={k: rw[k] for k in KEEP},
               replay=rep)
    print('seed %d %-8s | replay q=%.2f p=%.2f shift=%.2f det=%d miss=%d wspan=%.0f | '
          'closed BP=%.2f BW=%.2f tloc %s/%s det %d/%d'
          % (seed, loc, rep['rmse_q'], rep['rmse_p'], rep['shift'], rep['ndet'], rep['nmiss'],
             rep['wspan'], rb['rmse_final'], rw['rmse_final'],
             ('%.0f' % rb['t_loc']) if rb['t_loc'] else 'NA',
             ('%.0f' % rw['t_loc']) if rw['t_loc'] else 'NA', rb['obs_n'], rw['obs_n']),
          flush=True)
    return out


def _stat(v):
    v = np.asarray(v, float)
    return (float(np.median(v)), float(np.subtract(*np.percentile(v, [75, 25]))),
            float(np.mean(v)), int((v > 2.0).sum()))


def summarize(rows):
    """Table rows and the numbers quoted in Section 3.1."""
    bq = np.array([r['bp']['rmse_final'] for r in rows])
    rq = np.array([r['replay']['rmse_q'] for r in rows])
    rp = np.array([r['replay']['rmse_p'] for r in rows])
    bz = np.array([r['bw']['rmse_final'] for r in rows])
    assert np.allclose(rq, bq), 'replay q must reproduce the BP run'
    sh = np.array([r['replay']['shift'] for r in rows])
    nd_r = np.array([r['replay']['ndet'] for r in rows], float)
    nd_b = np.array([r['bw']['obs_n'] for r in rows], float)
    ws_r = np.array([r['replay']['wspan'] for r in rows])
    ws_b = np.array([r['bw']['wspan'] for r in rows])
    nm = np.array([r['replay']['nmiss'] for r in rows])
    tab = [('$q$, Eq.~\\eqref{eq:belief}', 'BP, closed', _stat(bq), None),
           ('$p$, weighted', 'same record', _stat(rp), float(np.median(ws_r))),
           ('$p$, weighted', 'BW, closed', _stat(bz), float(np.median(ws_b)))]
    ndets = [float(np.median(nd_r)), float(np.median(nd_r)), float(np.median(nd_b))]
    info = dict(
        med_q=_stat(bq)[0], iqr_q=_stat(bq)[1], med_p=_stat(rp)[0], iqr_p=_stat(rp)[1],
        med_bw=_stat(bz)[0], iqr_bw=_stat(bz)[1], mean_q=_stat(bq)[2], mean_p=_stat(rp)[2],
        mean_bw=_stat(bz)[2], better=int((rp < rq - 1e-9).sum()), worse=int((rp > rq + 1e-9).sum()),
        same=int((np.abs(rp - rq) < 1e-9).sum()), bw_better=int((bz < bq - 1e-9).sum()),
        bw_worse=int((bz > bq + 1e-9).sum()), bw_same=int((np.abs(bz - bq) < 1e-9).sum()),
        shift_med=float(np.median(sh)), shift_max=float(np.max(sh)),
        n_shifted=int((sh > 0).sum()), nmiss=float(np.median(nm)),
        wspan=float(np.median(ws_r)), wlo=float(np.min(ws_r)), whi=float(np.max(ws_r)),
        p_replay=float(stats.wilcoxon(rp, rq).pvalue),
        p_closed=float(stats.wilcoxon(bz, bq).pvalue))
    return tab, ndets, info


def write_table(tab, ndets, out):
    L = [r'\begin{tabular}{llccccc}', r'\hline',
         r'filter & run & $\tilde\varepsilon$ [m] & mean [m] & fails & $n_{\rm det}$ & span [nats]\\',
         r'\hline']
    for (name, run, st, span), nd in zip(tab, ndets):
        tag = '--' if span is None else '%.0f' % span
        L.append(r'%s & %s & %.2f [%.2f] & %.2f & %d & %.1f & %s\\'
                 % (name, run, st[0], st[1], st[2], st[3], nd, tag))
    L += [r'\hline', r'\end{tabular}']
    open(out, 'w', encoding='utf-8').write('\n'.join(L) + '\n')


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'full'
    tout = os.path.join(ROOT, 'paper', 'tables', 'filter_check.tex')
    if mode == 'table':
        rows = json.load(open(os.path.join(ROOT, 'results', 'filter_check.json')))
        tab, nd, info = summarize(rows)
        write_table(tab, nd, tout)
        print(json.dumps(info, indent=1))
        print('written paper/tables/filter_check.tex')
        return
    if mode == 'pilot':
        a, b = (sys.argv[2].split('-') + [None])[:2] if len(sys.argv) > 2 else ('101', '106')
        seeds = list(range(int(a), int(b) + 1))
        fn = 'filter_check_pilot.json'
    else:
        seeds = list(range(101, 121))
        fn = 'filter_check.json'
    from multiprocessing import Pool
    with Pool(4) as pool:
        rows = pool.map(one_seed, [(s, 'room', 560.0) for s in seeds], chunksize=1)
    rows.sort(key=lambda d: d['seed'])
    json.dump(rows, open(os.path.join(ROOT, 'results', fn), 'w'), indent=1)
    print('written results/' + fn)
    if fn == 'filter_check.json':
        tab, nd, info = summarize(rows)
        write_table(tab, nd, tout)
        print(json.dumps(info, indent=1))
        print('written paper/tables/filter_check.tex')


if __name__ == '__main__':
    main()
