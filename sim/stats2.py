"""Generate paper tables + text macros from the 2-D Monte-Carlo campaign.

Usage:  python sim\\stats2.py [result_file]      (default results/mc2d20.json)
Robust to partially finished campaigns: per cell it uses whatever seeds exist,
and paired tests use the intersection of seeds of the two methods.
"""
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = sys.argv[1] if len(sys.argv) > 1 else 'mc2d20.json'
D = json.load(open(os.path.join(ROOT, 'results', SRC)))
TDIR = os.path.join(ROOT, 'paper', 'tables')
os.makedirs(TDIR, exist_ok=True)
MS = ['FR', 'SR', 'IR', 'BP', 'CV']
LOCS = ['room', 'corridor']


def cell(loc, m, k):
    xs = sorted([(d['seed'], float(d[k])) for d in D
                 if d['loc'] == loc and d['method'] == m], key=lambda t: t[0])
    return xs


def arr(loc, m, k):
    return np.array([v for _, v in cell(loc, m, k)], float)


def paired(loc, m, k):
    a = dict(cell(loc, 'BP', k))
    b = dict(cell(loc, m, k))
    common = sorted(set(a) & set(b))
    return np.array([a[s] for s in common]), np.array([b[s] for s in common])


def med(v):
    if len(v) == 0:
        return (float('nan'), float('nan'))
    q1, q2, q3 = np.percentile(v, [25, 50, 75])
    return q2, q3 - q1


def wp(a, b):
    if len(a) < 2 or np.allclose(a, b):
        return float('nan')
    try:
        return float(wilcoxon(a, b).pvalue)
    except Exception:
        return float('nan')


def holm(ps):
    idx = np.argsort(ps)
    n = len(ps)
    out = np.array(ps, float)
    run = 0.0
    for rank, i in enumerate(idx):
        val = min(1.0, (n - rank) * ps[i])
        run = max(run, val)
        out[i] = run
    return out


# ---------------------------------------------------------------- robust table
rows = []
for loc in LOCS:
    for m in MS:
        d, p = arr(loc, m, 'dose'), arr(loc, m, 'dose_peak')
        r, f = arr(loc, m, 'rmse_final'), arr(loc, m, 'viol')
        L = arr(loc, m, 'path_len')
        nf = int((r > 2).sum())
        ns_ = arr(loc, m, 'n_stand')
        rows.append(
            r'%s & %s & %.1f [%.1f] & %.2f [%.2f] & %.3f & %.2f [%.2f] & %d & %.0f & %.0f\\'
            % (loc.capitalize() if m == 'FR' else '', m, *med(d), *med(p),
               np.median(f), *med(r), nf, np.median(L), np.median(ns_)))

with open(os.path.join(TDIR, 'mc_robust.tex'), 'w', encoding='utf-8') as fh:
    fh.write(r'\begin{tabular}{llccccccC}' + '\n' + r'\hline' + '\n')
    fh.write(r'Scene & Method & $D_{\rm mis}$ & $R_{\max}$ & $\phi_{0.6}$ & '
             r'RMSE [m] & fails & $L$ [m] & stand\\' + '\n' + r'\hline' + '\n')
    for i, r in enumerate(rows):
        fh.write(r + '\n')
        if i in (4, 9):
            fh.write(r'\hline' + '\n')
    fh.write(r'\end{tabular}' + '\n')

# ---------------------------------------------------------------- paired stats
tests, meta = [], []
for loc in LOCS:
    for m in ['FR', 'SR', 'IR', 'CV']:
        tests.append((loc, m))
raw = {'D': [], 'P': [], 'F': []}
for loc, m in tests:
    a, b = paired(loc, m, 'dose')
    raw['D'].append(100 * (a.mean() - b.mean()) / b.mean())
    a, b = paired(loc, m, 'dose_peak')
    raw['P'].append(100 * (a.mean() - b.mean()) / b.mean())
    a, b = paired(loc, m, 'viol')
    raw['F'].append(100 * (a.mean() - b.mean()))

pv = {'D': [], 'P': [], 'F': []}
for loc, m in tests:
    pv['D'].append(wp(*paired(loc, m, 'dose')))
    pv['P'].append(wp(*paired(loc, m, 'dose_peak')))
    pv['F'].append(wp(*paired(loc, m, 'viol')))
adj = {k: holm([1.0 if np.isnan(p) else p for p in v]) for k, v in pv.items()}


def star(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''


def fmtp(p):
    return 'p={:.3f}{}'.format(p, star(p))


with open(os.path.join(TDIR, 'mc_stats.tex'), 'w', encoding='utf-8') as fh:
    fh.write(r'\begin{tabular}{llccccc}' + '\n' + r'\hline' + '\n')
    fh.write(r'Scene & Pair & $\Delta D_{\rm mis}$ & $\Delta R_{\max}$ & '
             r'$\Delta\phi_{0.6}$ [pp] & $p_D$ & $p_{R}$\\' + '\n' + r'\hline' + '\n')
    for i, (loc, m) in enumerate(tests):
        fh.write(r'%s & BP vs %s & %+.1f\%% & %+.1f\%% & %+.1f & %s & %s\\' % (
            loc.capitalize() if m == 'FR' else '', m,
            raw['D'][i], raw['P'][i], raw['F'][i],
            fmtp(adj['D'][i]), fmtp(adj['P'][i])) + '\n')
        if i in (3, 7):
            fh.write(r'\hline' + '\n')
    fh.write(r'\end{tabular}' + '\n')
    fh.write('\n% p-values are Holm-corrected within each column over the eight tests\n')

# ---------------------------------------------------------------- text macros
ns = {loc: len(set(d['seed'] for d in D if d['loc'] == loc)) for loc in LOCS}
planms = float(np.median([d['plan_ms'] for d in D]))
mac = []
mac.append((r'\nseed', str(ns['room'])))
mac.append((r'\planms', '%.0f' % planms))
for m in MS:
    mac.append((r'\pk' + m, '%.2f' % med(arr('room', m, 'dose_peak'))[0]))
    mac.append((r'\dose' + m, '%.1f' % med(arr('room', m, 'dose'))[0]))
    mac.append((r'\fail' + m + 'R', str(int((arr('room', m, 'rmse_final') > 2).sum()))))
    mac.append((r'\fail' + m + 'C', str(int((arr('corridor', m, 'rmse_final') > 2).sum()))))
rm = [med(arr('room', m, 'rmse_final'))[0] for m in MS]
mac.append((r'\medRMSElo', '%.2f' % min(rm)))
mac.append((r'\medRMSEhi', '%.2f' % max(rm)))
pkf, pkb = med(arr('room', 'FR', 'dose_peak'))[0], med(arr('room', 'BP', 'dose_peak'))[0]
mac.append((r'\dPkRoomMed', '%.0f' % (100 * (pkf - pkb) / pkf)))
mac.append((r'\pkFRmed', '%.2f' % pkf))
mac.append((r'\pkBPmed', '%.2f' % pkb))

iD = tests.index(('room', 'FR'))
iP = tests.index(('room', 'FR'))
iDc = tests.index(('corridor', 'FR'))
iPc = tests.index(('corridor', 'FR'))
iDs = tests.index(('corridor', 'SR'))
iPs = tests.index(('corridor', 'SR'))
mac += [(r'\pDoseRoom', '%.3f' % adj['D'][iD]),
        (r'\pPkRoom', '%.3f' % adj['P'][iP]),
        (r'\pDoseCorr', '%.3f' % adj['D'][iDc]),
        (r'\pPkCorr', '%.3f' % adj['P'][iPc]),
        (r'\pDoseCorrSR', '%.3f' % adj['D'][iDs]),
        (r'\pPkCorrSR', '%.3f' % adj['P'][iPs]),
        (r'\dPkRoom', '%.0f' % abs(raw['P'][iP])),
        (r'\dDoseRoom', '%.1f' % raw['D'][iD]),
        (r'\dDoseCorrSR', '%+.0f' % raw['D'][iDs]),
        (r'\dPkCorrSR', '%+.0f' % raw['P'][iPs]),
        (r'\dDoseCorr', '%+.0f' % raw['D'][iDc]),
        (r'\dPkCorr', '%+.0f' % raw['P'][iPc]),
        (r'\pkStat', '%.2f' % adj['P'][iP]),
        (r'\pDoseCVc', '%.3f' % adj['D'][tests.index(('corridor', 'CV'))]),
        (r'\pPkCVc', '%.3f' % adj['P'][tests.index(('corridor', 'CV'))]),
        (r'\dDoseCVc', '%+.0f' % raw['D'][tests.index(('corridor', 'CV'))]),
        (r'\dPkCVc', '%+.0f' % raw['P'][tests.index(('corridor', 'CV'))]),
        (r'\pPkCV', '%.3f' % adj['P'][tests.index(('room', 'CV'))]),
        (r'\dDoseCV', '%+.1f' % raw['D'][tests.index(('room', 'CV'))]),
        (r'\phiBPc', '%.3f' % np.median(arr('corridor', 'BP', 'viol'))),
        (r'\phiCVc', '%.3f' % np.median(arr('corridor', 'CV', 'viol'))),
        (r'\phiFRc', '%.3f' % np.median(arr('corridor', 'FR', 'viol')))]
with open(os.path.join(TDIR, 'keynums.tex'), 'w', encoding='utf-8') as fh:
    fh.write('% generated by sim/stats2.py from results/' + SRC + '\n')
    for k, v in mac:
        fh.write(r'\newcommand{%s}{%s}' % (k, v) + '\n')

print('n per cell:', ns)
print('plan ms median %.1f' % planms)
for (loc, m), a, b, c in zip(tests, adj['D'], adj['P'], adj['F']):
    print('%-9s %-3s dD=%+6.1f%% (p=%.3f)  dPk=%+6.1f%% (p=%.3f)  dPhi=%+6.1f%% (p=%.3f)'
          % (loc, m, raw['D'][tests.index((loc, m))], a,
             raw['P'][tests.index((loc, m))], b,
             raw['F'][tests.index((loc, m))], c))
