"""Regenerate paper/tables/pdsens.tex and paper/tables/pdmac.tex from results/pdsens.json."""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = json.load(open(os.path.join(ROOT, 'results', 'pdsens.json')))
L = [r'\begin{tabular}{lcccc}', r'\hline',
     r'variant & $\tilde\varepsilon$ [m] & fails & $n_{\rm det}$ & $t_{\rm loc}$ [s]\\',
     r'\hline']
for r in D:
    L.append(r'%s & %.2f [%.2f] & %d & %.1f & %.0f\\'
             % (r['name'].replace('=', '{$=$}'), r['rmse'], r['rmse_iqr'], r['fails'],
                r['det'], r['tloc']))
L.append(r'\hline')
L.append(r'\end{tabular}')
open(os.path.join(ROOT, 'paper', 'tables', 'pdsens.tex'), 'w', encoding='utf-8')\
    .write('\n'.join(L) + '\n')

rm = np.array([r['rmse'] for r in D])
det = np.array([r['det'] for r in D])
mac = [(r'\pdLo', '%.2f' % rm.min()), (r'\pdHi', '%.2f' % rm.max()),
       (r'\pdWorst', '%.2f' % (1.25 * rm.max())),
       (r'\pdDetLo', '%.1f' % det.min()), (r'\pdDetHi', '%.1f' % det.max()),
       (r'\pdSpread', '%.0f' % (100 * (rm.max() - rm.min()) / rm.min()))]
with open(os.path.join(ROOT, 'paper', 'tables', 'pdmac.tex'), 'w', encoding='utf-8') as fh:
    for k, v in mac:
        fh.write(r'\newcommand{%s}{%s}' % (k, v) + '\n')
print(open(os.path.join(ROOT, 'paper', 'tables', 'pdsens.tex')).read())
print('spread %.0f%%' % (100 * (rm.max() - rm.min()) / rm.min()))
