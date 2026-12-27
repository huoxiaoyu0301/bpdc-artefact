# -*- coding: utf-8 -*-
"""Paired bootstrap confidence intervals and seed-count stability for the 2-D campaign."""
import json
import os

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = json.load(open(os.path.join(ROOT, 'results', 'mc2d20.json')))


def vals(loc, m, k):
    return dict((d['seed'], float(d[k])) for d in D if d['loc'] == loc and d['method'] == m)


def pairs(loc, a, b, k):
    x, y = vals(loc, a, k), vals(loc, b, k)
    s = sorted(set(x) & set(y))
    return np.array([x[i] for i in s]), np.array([y[i] for i in s]), s


def pct(a, b):
    return 100.0 * (a.mean() - b.mean()) / b.mean()


def boot_ci(a, b, B=20000, seed=20261227):
    rng = np.random.default_rng(seed)
    n = len(a)
    out = np.empty(B)
    idx = rng.integers(0, n, size=(B, n))
    am = a[idx].mean(1)
    bm = b[idx].mean(1)
    out = 100.0 * (am - bm) / bm
    return np.percentile(out, [2.5, 97.5])


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    out = np.empty_like(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def raw_p(loc, a, b, k):
    x, y, _ = pairs(loc, a, b, k)
    if np.allclose(x, y):
        return float('nan')
    try:
        return float(wilcoxon(x, y).pvalue)
    except Exception:
        return float('nan')


# Holm p values, reproducing the eight-test families of sim/stats2.py
tests = [(loc, m) for loc in ('room', 'corridor') for m in ('FR', 'SR', 'IR', 'CV')]
pD, pP = [], []
for loc, m in tests:
    pD.append(raw_p(loc, 'BP', m, 'dose'))
    pP.append(raw_p(loc, 'BP', m, 'dose_peak'))
pD = holm([1.0 if np.isnan(p) else p for p in pD])
pP = holm([1.0 if np.isnan(p) else p for p in pP])
pidx = {t: i for i, t in enumerate(tests)}

rows = [
    ('room', 'FR', 'dose_peak', 'peak'),
    ('room', 'FR', 'dose', 'dose'),
    ('room', 'SR', 'dose', 'dose'),
    ('corridor', 'FR', 'dose', 'dose'),
    ('corridor', 'SR', 'dose', 'dose'),
    ('corridor', 'SR', 'dose_peak', 'peak'),
    ('corridor', 'IR', 'dose', 'dose'),
]
out_rows = []
for loc, m, k, label in rows:
    a, b, _ = pairs(loc, 'BP', m, k)
    d = pct(a, b)
    lo, hi = boot_ci(a, b)
    p = (pP if k == 'dose_peak' else pD)[pidx[(loc, m)]]
    out_rows.append(dict(scene=loc, comp=m, outcome=k, n=len(a), delta=d,
                         lo=float(lo), hi=float(hi), p_holm=float(p)))

# Seed-count stability of the two headline comparisons
stab = []
for loc, m, k in [('room', 'FR', 'dose_peak'), ('corridor', 'SR', 'dose')]:
    a0, b0, s = pairs(loc, 'BP', m, k)
    for n in (8, 10, 12, 15, 20):
        a, b = a0[:n], b0[:n]
        p = float(wilcoxon(a, b).pvalue) if not np.allclose(a, b) else float('nan')
        stab.append(dict(scene=loc, comp=m, outcome=k, n=n,
                         delta=pct(a, b), p_raw=p))

json.dump(dict(ci=out_rows, stability=stab),
          open(os.path.join(ROOT, 'results', 'bootstrap_ci.json'), 'w'), indent=1)

with open(os.path.join(ROOT, 'paper', 'tables', 'ci_stats.tex'), 'w', encoding='utf-8') as fh:
    fh.write(r'\begin{tabular}{llccc}' + '\n' + r'\hline' + '\n')
    fh.write(r'Comparison & Outcome & $\Delta$ mean [95\% CI] & $n$ & $p_{\rm Holm}$\\' + '\n')
    fh.write(r'\hline' + '\n')
    prev = None
    for r in out_rows:
        if prev is not None and r['scene'] != prev:
            fh.write(r'\hline' + '\n')
        prev = r['scene']
        fh.write('%s & BP vs %s, %s & $%+.1f$\\%% [$%+.1f$, $%+.1f$] & %d & %.3f\\\\\n' % (
            r['scene'].capitalize(), r['comp'],
            r'$D_{\rm mis}$' if r['outcome'] == 'dose' else r'$R_{\max}$',
            r['delta'], r['lo'], r['hi'], r['n'], r['p_holm']))
    fh.write(r'\end{tabular}' + '\n')

for r in out_rows:
    print('%-8s BP vs %-2s %-4s %+6.1f%% [%+6.1f, %+6.1f] n=%d p=%.3f' % (
        r['scene'], r['comp'], r['outcome'], r['delta'], r['lo'], r['hi'], r['n'], r['p_holm']))
print('--- stability ---')
for s in stab:
    print('%-8s %s-%s n=%2d delta=%+6.1f%% p=%.3f' % (
        s['scene'], s['comp'], s['outcome'], s['n'], s['delta'], s['p_raw']))
