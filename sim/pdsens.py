"""One-factor-at-a-time sensitivity of the detection model (paper Sec. 4.1 / Table 3).

Runs the BPDC planner only, room scenario, 6 seeds, and perturbs one detector parameter
at a time through the S2P environment variable of sim2d.py.  Outputs
results/pdsens.json and paper/tables/pdsens.tex.

    python sim/pdsens.py            # sequential
    python sim/pdsens.py 0 3        # slice [0,3) of the variant list (for parallel runs)
"""
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = '101,102,103,104,105,106'
VARIANTS = [
    ('base', '', 'reference detector, b=0.45, floor 0.03, thinning 0.45 m'),
    ('b=0.25', 'pd_b=0.25', 'smoke attenuation half as strong'),
    ('b=0.70', 'pd_b=0.70', 'smoke attenuation 1.5x stronger'),
    ('floor=0.15', 'pd_lo=0.15', 'detector never below 15% in dense smoke'),
    ('cap=2.5', 'pd_cap=2.5', 'smoke attenuation capped at c=2.5 instead of 2.0'),
    ('thin=0.90 m', 'decim=0.90', 'detections thinned twice as hard'),
    ('thin=0.25 m', 'decim=0.25', 'detections thinned half as hard'),
    ('range=6 m', 'pd_c=0.67', 'range penalty taken at 6 m instead of 8 m'),
]


def main():
    lo = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    hi = int(sys.argv[2]) if len(sys.argv) > 2 else len(VARIANTS)
    rows = []
    for i, (name, env, note) in enumerate(VARIANTS):
        if not (lo <= i < hi):
            continue
        fn = 'pdsens_%d.json' % i
        e = dict(os.environ)
        e['S2P'] = env
        e['OMP_NUM_THREADS'] = '1'
        subprocess.run([sys.executable, os.path.join(ROOT, 'sim', 'sim2d.py'), 'mc',
                        SEEDS, fn, 'BP', 'room'], env=e, check=True,
                       stdout=subprocess.DEVNULL)
        D = json.load(open(os.path.join(ROOT, 'results', fn)))
        rmse = np.array([d['rmse_final'] for d in D])
        det = np.array([d['obs_n'] for d in D])
        tl = np.array([d['t_loc'] for d in D if d['t_loc']], float)
        rows.append(dict(name=name, note=note, rmse=float(np.median(rmse)),
                         rmse_iqr=float(np.percentile(rmse, 75) - np.percentile(rmse, 25)),
                         fails=int((rmse > 2).sum()), det=float(np.median(det)),
                         tloc=float(np.median(tl)) if len(tl) else float('nan')))
        print('%-12s medRMSE=%.2f  IQR=%.2f  fails=%d  ndet=%.0f  tloc=%.0f'
              % (rows[-1]['name'], rows[-1]['rmse'], rows[-1]['rmse_iqr'],
                 rows[-1]['fails'], rows[-1]['det'], rows[-1]['tloc']), flush=True)

    p = os.path.join(ROOT, 'results', 'pdsens.json')
    old = json.load(open(p)) if os.path.exists(p) else []
    merged = {r['name']: r for r in old}
    for r in rows:
        merged[r['name']] = r
    out = [merged[n] for n, _, _ in VARIANTS if n in merged]
    json.dump(out, open(p, 'w'), indent=1)

    L = [r'\begin{tabular}{lcccc}', r'\hline',
         r'variant & $\tilde\varepsilon$ [m] & fails & $n_{\rm det}$ & $t_{\rm loc}$ [s]\\',
         r'\hline']
    for r in out:
        nm = r['name'].replace('=', '{$=$}')
        L.append(r'%s & %.2f [%.2f] & %d & %.0f & %.0f\\'
                 % (nm, r['rmse'], r['rmse_iqr'], r['fails'], r['det'], r['tloc']))
    L.append(r'\end{tabular}')
    open(os.path.join(ROOT, 'paper', 'tables', 'pdsens.tex'), 'w', encoding='utf-8')\
        .write('\n'.join(L) + '\n')
    print('written results/pdsens.json + paper/tables/pdsens.tex')


if __name__ == '__main__':
    main()
