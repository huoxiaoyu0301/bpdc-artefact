"""Build paper/tables/l2_mc.tex from results/layer2_mc.json."""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = json.load(open(os.path.join(ROOT, 'results', 'layer2_mc.json')))


def col(k):
    return np.array([d[k] for d in D], float)


L = [r'\begin{tabular}{ccccccccc}', r'\hline',
     r'seed & $\varepsilon$ [m] & $n_{\rm det}$ & $t_{\rm det}$ [s] & '
     r'$R^{\rm route}_{\max}$ & $D_{\rm mis}$ & shaft bot & shaft top & other rooms\\',
     r'\hline']
for d in D:
    L.append(r'%d & %.2f & %d & %.0f & %.2f & %.1f & %.3f & %.3f & $%.1f\times10^{-4}$\\'
             % (d['seed'], d['err'], d['det'], d['t_det'], d['route_rmax'],
                d['route_rmean'] * d['t_end'], d['shaft_bot'], d['shaft_top'],
                d['room_other'] * 1e4))
L.append(r'\hline')
L.append(r'mean & $%.2f\pm%.2f$ & $%.1f\pm%.1f$ & $%.0f\pm%.0f$ & %.2f & %.1f & %.3f & %.3f & ---\\'
         % (col('err').mean(), col('err').std(ddof=1), col('det').mean(), col('det').std(ddof=1),
            col('t_det').mean(), col('t_det').std(ddof=1), col('route_rmax').mean(),
            (col('route_rmean') * col('t_end')).mean(), col('shaft_bot').mean(),
            col('shaft_top').mean()))
L.append(r'\hline')
L.append(r'\end{tabular}')

out = os.path.join(ROOT, 'paper', 'tables', 'l2_mc.tex')
open(out, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('\n'.join(L))
