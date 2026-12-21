# -*- coding: utf-8 -*-
"""Graphical abstract for the BPDC paper (MDPI Applied Sciences submission).

Panels: (A) seat belief from RGB-D detections, (B) forecast risk field with the
executed route, (C) measured outcome on peak exposure. Panels A and B are drawn
from the recorded seed-103 Layer-1 run (planner BP, room family); the bars in
panel C are the twenty-seed room medians/means reported in Table 5.
"""
import os
import sys
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'sim'))
FIG = os.path.join(ROOT, 'paper', 'figs')
os.makedirs(FIG, exist_ok=True)

import sim2d as S

RES = 0.5
NX, NY = 80, 60
EXT = [0, NX * RES, 0, NY * RES]

FIREC = LinearSegmentedColormap.from_list('fire', [
    (0.00, '#ffffff'), (0.18, '#fff3c4'), (0.38, '#f9c74f'),
    (0.58, '#f9844a'), (0.78, '#d64545'), (1.00, '#6a040f')])
WALL = '#343a40'
NAVY = '#1d3557'
TEAL = '#0f7b7c'
CORAL = '#c9483b'
GREY = '#8d99ae'

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 10,
    'axes.linewidth': 0.6,
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'savefig.dpi': 300,
})


def credible_levels(b, masses=(0.68, 0.95)):
    b = np.asarray(b, float)
    order = np.sort(b.ravel())[::-1]
    cs = np.cumsum(order) / order.sum()
    lv = []
    for m in masses:
        lv.append(order[np.searchsorted(cs, m)])
    lv = sorted(set(lv))
    return lv


def draw_map(ax):
    ax.imshow(np.ma.masked_where(occ == 0, np.ones_like(occ, float)), origin='lower',
              extent=EXT, cmap=LinearSegmentedColormap.from_list('w', [WALL, WALL]),
              vmin=0, vmax=1, interpolation='nearest', zorder=2)
    ax.set_xlim(0, 40); ax.set_ylim(0, 30)
    ax.set_aspect('equal')
    ax.set_xticks([0, 10, 20, 30, 40]); ax.set_yticks([0, 10, 20, 30])
    ax.tick_params(length=2.2, pad=1.5)


r = S.run(103, 'BP', loc='room', T=560.0, record=True)
sc = r['_scene']
occ = np.array(sc['occ']); fire = np.array(sc['fire'])
ts = np.asarray(r['_snaps']['t'])
P = np.array(r['_hist']['path']); T = np.array(r['_hist']['t'])
i_bel = int(np.argmin(np.abs(ts - 120.0)))
i_fc = int(np.argmin(np.abs(ts - 140.0)))
bel = r['_snaps']['bel'][i_bel].astype(float)
Rpred = np.array(r['_snaps']['Rpred'][i_fc], float)
bel = gaussian_filter(bel, 0.8)

fig = plt.figure(figsize=(11.0, 5.15), facecolor='white')
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.84], wspace=0.28,
                      left=0.035, right=0.985, top=0.865, bottom=0.035)

# ----------------------------------------------------------------- panel A
axA = fig.add_subplot(gs[0, 0])
draw_map(axA)
belmap = LinearSegmentedColormap.from_list('bel', ['#ffffff', '#9fd8d6', TEAL])
axA.imshow(np.ma.masked_where(occ == 1, bel), origin='lower', extent=EXT,
           cmap=belmap, vmin=0, vmax=bel.max(), interpolation='bilinear', zorder=1)
lv = credible_levels(bel, (0.68, 0.95))
axA.contour(bel, levels=lv, extent=EXT, origin='lower', colors=[TEAL, '#7cc6c4'],
            linewidths=[1.0, 0.7], zorder=4)
m = T <= ts[i_bel]
axA.plot(P[m, 0], P[m, 1], color=NAVY, lw=1.6, solid_capstyle='round', zorder=5)
axA.plot(P[m, 0][-1], P[m, 1][-1], marker='o', ms=4.5, mfc=NAVY, mec='white', mew=0.8, zorder=6)
axA.plot(fire[0], fire[1], marker='*', ms=15, mfc='#ffd166', mec='k', mew=0.7, zorder=7)
hh = 2.2
axA.add_patch(Rectangle((fire[0] - hh, fire[1] - hh), 2 * hh, 2 * hh, fill=False,
                        ec=TEAL, lw=0.9, ls=(0, (3, 2)), zorder=8))
axA.annotate('', xy=(fire[0], fire[1]), xytext=(P[m, 0][-1], P[m, 1][-1]),
             arrowprops=dict(arrowstyle='-', color=NAVY, lw=0.8, ls=(0, (1.5, 1.8))), zorder=4)
axA.set_xlabel('$x$ [m]', labelpad=1.5); axA.set_ylabel('$y$ [m]', labelpad=1.5)

ins = axA.inset_axes([0.035, 0.585, 0.34, 0.38])
ins.set_facecolor('#f4f7f7')
ins.imshow(np.ma.masked_where(occ == 1, bel), origin='lower', extent=EXT,
           cmap=belmap, vmin=0, vmax=bel.max(), interpolation='bilinear')
ins.contour(bel, levels=lv, extent=EXT, origin='lower', colors=[TEAL, '#7cc6c4'],
            linewidths=[1.1, 0.8])
ins.plot(fire[0], fire[1], marker='*', ms=12, mfc='#ffd166', mec='k', mew=0.7)
ins.set_xlim(fire[0] - hh, fire[0] + hh); ins.set_ylim(fire[1] - hh, fire[1] + hh)
ins.set_xticks([]); ins.set_yticks([])
for sp in ins.spines.values():
    sp.set_edgecolor(TEAL); sp.set_linewidth(0.9)
ins.text(0.5, 0.04, '$t$ = %d s' % round(ts[i_bel]), transform=ins.transAxes,
         ha='center', va='bottom', fontsize=6.6, color='#0b4f50',
         bbox=dict(fc='white', ec='none', alpha=0.8, pad=1.0))

# ----------------------------------------------------------------- panel B
axB = fig.add_subplot(gs[0, 1])
draw_map(axB)
Rp = np.ma.masked_where(occ == 1, gaussian_filter(np.nan_to_num(Rpred, nan=0.0), 0.6))
im2 = axB.imshow(Rp, origin='lower', extent=EXT, cmap=FIREC, vmin=0, vmax=0.85,
                 interpolation='bilinear', zorder=1)
m2 = T >= ts[i_fc]
axB.plot(P[m2, 0], P[m2, 1], color=NAVY, lw=1.7, solid_capstyle='round', zorder=5)
axB.plot(P[m2, 0][0], P[m2, 1][0], marker='o', ms=4.5, mfc='white', mec=NAVY, mew=1.0, zorder=6)
axB.plot(fire[0], fire[1], marker='*', ms=15, mfc='#ffd166', mec='k', mew=0.7, zorder=7)
axB.set_xlabel('$x$ [m]', labelpad=1.5)
cb = fig.colorbar(im2, ax=axB, location='bottom', fraction=0.055, pad=0.16, aspect=38)
cb.set_label('forecast risk  $\\hat{R}(\\mathbf{x},t+\\tau)$', fontsize=8, labelpad=2)
cb.ax.tick_params(labelsize=6.5, length=1.5)
cb.outline.set_linewidth(0.5)

# ----------------------------------------------------------------- panel C
axC = fig.add_subplot(gs[0, 2])
axC.set_xlim(0, 1); axC.set_ylim(0, 1)
axC.axis('off')
TR = axC.transAxes

vals = [0.51, 0.30]
lab = ['uninformed\nbaseline', 'BPDC']
col = [GREY, TEAL]
base, topy, scale = 0.345, 0.805, 0.60
for x, v, l, c in [(0.22, 0.51, lab[0], GREY), (0.58, 0.30, lab[1], TEAL)]:
    h = (topy - base) * v / scale
    axC.add_patch(Rectangle((x - 0.105, base), 0.21, h, fc=c, ec='none', transform=TR, zorder=2))
    axC.text(x, base + h + 0.015, '%.2f' % v, ha='center', va='bottom', fontsize=11.5,
             fontweight='bold', color='#1b1f24', transform=TR)
    axC.text(x, base - 0.045, l, ha='center', va='top', fontsize=8.6, color='#1b1f24',
             transform=TR, linespacing=1.05)
axC.plot([0.02, 0.98], [base, base], color='#2b2f36', lw=0.8, transform=TR)

axC.text(0.50, 0.975, '$-$28% median  $\\cdot$  $-$40% mean', ha='center', va='top',
         fontsize=9.6, fontweight='bold', color=CORAL, transform=TR)
axC.text(0.50, 0.928, 'Holm-corrected  $p$ = 0.016', ha='center', va='top',
         fontsize=8.8, color='#1b1f24', transform=TR)

axC.plot([0.0, 1.0], [0.185, 0.185], color='#cbd5e1', lw=0.6, transform=TR)
axC.text(0.0, 0.160, 'Blocked corridor: peak $+$53%', fontsize=9.0, color=CORAL,
         transform=TR, va='top')
axC.text(0.0, 0.100, 'vs the stand-off planner; no re-routing authority', fontsize=7.6,
         color='#4a5568', transform=TR, va='top')
axC.text(0.0, 0.030, '20 seeds; seat error 0.29$-$0.35 m', fontsize=7.9, color='#4a5568',
         transform=TR, va='top')

# ----------------------------------------------------------------- headings + arrows
fig.text(0.035, 0.972, 'Seat belief from RGB-D fire evidence', fontsize=12.2,
         fontweight='bold', color=NAVY, va='top')
fig.text(0.035, 0.922, '68/95% posterior contours; star: true seat', fontsize=9.0,
         color='#4a5568', va='top')
fig.text(0.383, 0.972, 'Forecast risk field and executed route', fontsize=12.2,
         fontweight='bold', color=NAVY, va='top')
fig.text(0.383, 0.922, 'belief propagated by advection$-$diffusion; route: BPDC plan', fontsize=9.0,
         color='#4a5568', va='top')
fig.text(0.725, 0.972, 'Peak exposure', fontsize=12.2, fontweight='bold', color=NAVY, va='top')
fig.text(0.725, 0.922, 'mean over 20 seeds, room family', fontsize=9.0,
         color='#4a5568', va='top')

# pipeline chevrons between panels
for x0, x1, y in [(0.330, 0.368, 0.875), (0.690, 0.722, 0.875)]:
    fig.add_artist(FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure,
                                   arrowstyle='-|>,head_width=0.18,head_length=0.34',
                                   color=NAVY, lw=1.4))

png_path = os.path.join(FIG, 'graphical_abstract.png')
fig.savefig(png_path, dpi=300, facecolor='white')
fig.savefig(os.path.join(FIG, 'graphical_abstract.pdf'), facecolor='white')
plt.close(fig)
from PIL import Image
Image.open(png_path).convert('RGB').save(png_path, dpi=(300, 300))
print('GA written: 3300x1545 px (RGB)')
