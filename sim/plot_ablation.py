"""Publication-quality ablation figure (IEEE/SAGE double-column width).

Uses research-viz's research_theme for fixed figure size, typography and Okabe-Ito palette.
Reads results/ablation_summary.json and writes paper/figs/fig_ablation.pdf/.png.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RV = r'C:\Users\Administrator\.workbuddy\skills\research-viz\scripts'
sys.path.insert(0, RV)
import research_theme as rt
import numpy as np

rt.apply_all(journal='ieee', lang='en', palette='okabe-ito')
S = json.load(open(os.path.join(ROOT, 'results', 'ablation_summary.json'), encoding='utf-8'))

fig, axes = rt.make_figure('double', height_mm=66, nrows=1, ncols=3, wspace=0.34)
colors = rt.palette_colors('okabe-ito', 4)

# Panel a: source ablation, paired change in peak exposure relative to BP
ax = axes[0]
src_names = ['BP', 'ORACLE', 'PRIOR', 'W400']
src_labels = ['BP', 'Oracle', 'Prior', r'$4\Sigma$']
xs = np.arange(len(src_names))
for j, (loc, mk) in enumerate([('room', 'o'), ('corridor', 's')]):
    vals = [S['source'][v][loc]['pct_peak'] if v != 'BP' else 0.0 for v in src_names]
    ax.plot(xs, vals, marker=mk, linestyle='-', linewidth=0.9, markersize=4.0,
            color=colors[j], label=loc)
ax.axhline(0, color='0.45', linewidth=0.7, linestyle='--')
ax.set_xticks(xs, src_labels)
ax.set_ylabel(r'$\Delta R_{\max}$ vs BP [%]')
ax.set_xlabel('Forecast source')
ax.legend(frameon=False, fontsize=8, loc='best')
rt.panel_labels(ax, 'a')

# Panel b: dose barrier / parameter scan, median mission dose
ax = axes[1]
b_names = ['BP', 'WD05', 'WD15', 'WD60', 'N160']
b_labels = ['BP', r'$w_D{=}5$', r'$w_D{=}15$', r'$w_D{=}60$', r'$N{=}160$']
xs = np.arange(len(b_names))
vals = [S['barrier'][v]['dose'] for v in b_names]
ax.plot(xs, vals, marker='o', linestyle='-', linewidth=0.9, markersize=4.0, color=colors[0])
ax.axhline(S['barrier']['BP']['dose'], color='0.45', linewidth=0.7, linestyle='--')
ax.set_ylim(0, 18)
ax.set_xticks(xs, b_labels, rotation=20, ha='right')
ax.set_ylabel(r'Median $D_{\rm mis}$ [a.u.]')
ax.set_xlabel('Loop setting')
rt.panel_labels(ax, 'b')

# Panel c: how often the barrier actually changes the command
ax = axes[2]
vals = [S['barrier'][v]['pct_cmd'] for v in b_names]
ax.bar(xs, vals, width=0.62, color=colors[1], edgecolor='none')
ax.set_xticks(xs, b_labels, rotation=20, ha='right')
ax.set_ylabel('Ticks with barrier effect [%]')
ax.set_xlabel('Loop setting')
rt.panel_labels(ax, 'c')

out = os.path.join(ROOT, 'paper', 'figs', 'fig_ablation')
rt.save(fig, out, formats=('pdf', 'png'))
print('wrote', out)
