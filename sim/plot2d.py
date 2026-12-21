# -*- coding: utf-8 -*-
"""Figure generation for the BPDC paper - Layer 1 (2-D) panels."""
import os, sys, json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'sim'))
import sim2d as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, 'paper', 'figs'); os.makedirs(FIG, exist_ok=True)
RES = 0.5
NX, NY = 80, 60

mpl.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 8.5, 'axes.linewidth': 0.7,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'figure.dpi': 300,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})

FIREC = LinearSegmentedColormap.from_list('fire', [
    (0.00, '#ffffff'), (0.18, '#fff3c4'), (0.38, '#f9c74f'),
    (0.58, '#f9844a'), (0.78, '#d64545'), (1.00, '#6a040f')])
SMOKE = LinearSegmentedColormap.from_list('smoke', [
    (0.00, '#ffffff'), (0.25, '#cfd8dc'), (0.5, '#8fa3ad'),
    (0.75, '#4e5b62'), (1.00, '#1c1f21')])


def panels_scene(seed=103, loc='room', methods=('FR', 'IR', 'BP'), T=560.0):
    out = {}
    for m in methods:
        out[m] = S.run(seed, m, loc=loc, T=T, record=True)
    sc = out[methods[0]]['_scene']
    occ = np.array(sc['occ']); R = np.array(sc['Rgt']); fire = np.array(sc['fire'])
    ext = [0, NX * RES, 0, NY * RES]

    n = len(methods)
    fig, axes = plt.subplots(2, n, figsize=(2.62 * n, 4.5), sharex=True, sharey=True)
    for j, m in enumerate(methods):
        r = out[m]; h = r['_hist']; P = np.array(h['path'])
        ax = axes[0, j]
        im = ax.imshow(np.ma.masked_where(occ == 1, R), origin='lower', extent=ext,
                       cmap=FIREC, vmin=0, vmax=1, interpolation='nearest')
        ax.imshow(np.ma.masked_where(occ == 0, np.ones_like(R, float)), origin='lower',
                  extent=ext, cmap=LinearSegmentedColormap.from_list('w', ['#3a3a3a', '#3a3a3a']),
                  vmin=0, vmax=1, interpolation='nearest')
        sc_ = ax.scatter(P[:, 0], P[:, 1], c=P[:, 2], s=2.2, cmap='coolwarm',
                         vmin=0, vmax=1, linewidths=0, zorder=3)
        ax.plot(fire[0], fire[1], marker='*', ms=11, mfc='#ffd166', mec='k', mew=.6, zorder=5)
        ax.plot(P[0, 0], P[0, 1], 's', ms=4.2, mfc='w', mec='k', mew=.7, zorder=5)
        est = (np.array(r['_B']) / r['_A']) if float(r['_A']) > 0 else P[-1, :2]
        ax.plot(est[0], est[1], 'x', ms=6, c='#1d3557', mew=1.2, zorder=5)
        ax.set_xlim(0, 40); ax.set_ylim(0, 30)
        ax.set_title('%s   $D$=%.1f, $\\bar R$=%.2f' % (m, r['dose'], r['viol']), fontsize=8)
        if j == 0:
            ax.set_ylabel('$y$ [m]')
        ax.text(0.03, 0.955, '(%s)' % 'abc'[j], transform=ax.transAxes, va='top',
                fontsize=9, fontweight='bold')

        ax2 = axes[1, j]
        Rp = np.array(r['_snaps']['Rpred'][-1])
        bel = np.array(r['_snaps']['bel'][-1])
        from scipy.ndimage import gaussian_filter
        Rps = gaussian_filter(np.nan_to_num(Rp, nan=0.0), 0.9)
        Rps = np.where(np.isfinite(Rp), Rps, 0.0)
        im2 = ax2.imshow(np.ma.masked_where(occ == 1, Rps), origin='lower', extent=ext,
                         cmap=FIREC, vmin=0, vmax=0.6, interpolation='bilinear')
        ax2.imshow(np.ma.masked_where(occ == 0, np.ones_like(Rp, float)), origin='lower',
                   extent=ext, cmap=LinearSegmentedColormap.from_list('w2', ['#3a3a3a', '#3a3a3a']),
                   vmin=0, vmax=1, interpolation='nearest')
        pass
        ax2.plot(fire[0], fire[1], marker='*', ms=11, mfc='#ffd166', mec='k', mew=.6)
        ax2.set_xlim(0, 40); ax2.set_ylim(0, 30); ax2.set_xlabel('$x$ [m]')
        if j == 0:
            ax2.set_ylabel('$y$ [m]')
        ax2.text(0.03, 0.955, '(%s)' % 'def'[j], transform=ax2.transAxes, va='top',
                 fontsize=9, fontweight='bold')
        ax2.text(0.97, 0.06, 'RMSE %.2f m' % r['rmse_final'], transform=ax2.transAxes,
                 ha='right', fontsize=7.5,
                 bbox=dict(fc='w', ec='none', alpha=.75, pad=1.5))

    cb = fig.colorbar(im, ax=axes[0, :], orientation='horizontal', fraction=0.045, pad=0.10,
                      aspect=45)
    cb.set_label('instantaneous risk field $R(\\mathbf{x},t)$')
    cb2 = fig.colorbar(im2, ax=axes[1, :], orientation='horizontal', fraction=0.045, pad=0.20,
                       aspect=45)
    cb2.set_label('look-ahead risk field $R(\\mathbf{x},t+\\tau)$')
    fig.savefig(os.path.join(FIG, 'fig_l1_panels.pdf'))
    fig.savefig(os.path.join(FIG, 'fig_l1_panels.png'))
    plt.close(fig)
    return out


def panels_time(seed=103, loc='room', T=560.0):
    ms = ['FR', 'SR', 'IR', 'BP']
    sty = {'FR': ('#6c757d', '-'), 'SR': ('#2a9d8f', '--'),
           'IR': ('#e76f51', '-.'), 'BP': ('#1d3557', '-')}
    R = {m: S.run(seed, m, loc=loc, T=T, record=True) for m in ms}
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.05))
    for m in ms:
        h = R[m]['_hist']; t = np.array(h['t'])
        c, ls = sty[m]
        ax[0].plot(t, h['rmse'], ls, color=c, lw=1.15, label=m)
        ax[1].plot(t, h['dose'], ls, color=c, lw=1.15, label=m)
        ax[2].plot(t, h['R'], ls, color=c, lw=.75, alpha=.85, label=m)
    ax[0].set_yscale('log'); ax[0].set_ylim(0.1, 60)
    ax[0].set_ylabel('localisation RMSE [m]')
    ax[1].set_ylabel('cumulative exposure dose $D(t)$')
    ax[2].set_ylabel('instantaneous $R(\\mathbf{x}_r,t)$')
    ax[2].axhline(0.6, color='k', lw=.6, ls=':')
    for a, lab in zip(ax, 'abc'):
        a.set_xlabel('time [s]'); a.text(0.035, 0.94, '(%s)' % lab, transform=a.transAxes,
                                         va='top', fontsize=9, fontweight='bold')
    ax[0].legend(frameon=False, fontsize=7, loc='upper right')
    fig.tight_layout(w_pad=1.4)
    fig.savefig(os.path.join(FIG, 'fig_l1_time.pdf'))
    fig.savefig(os.path.join(FIG, 'fig_l1_time.png'))
    plt.close(fig)


def panels_mc(fn='mc2d20.json'):
    """Two two-panel figures instead of one four-panel strip, so that the axis
    labels stay legible at print width."""
    p = os.path.join(ROOT, 'results', fn)
    if not os.path.exists(p):
        print('no mc file'); return
    D = json.load(open(p))
    ms = ['FR', 'SR', 'IR', 'BP']
    sty = {'FR': '#6c757d', 'SR': '#2a9d8f', 'IR': '#e76f51', 'BP': '#1d3557'}
    groups = [('a', [('dose', 'mission dose $D$ [a.u.]', False),
                     ('dose_peak', 'peak risk $R_{\\max}$', False)]),
              ('b', [('viol', 'fraction $\\phi_{0.6}$', False),
                     ('rmse_final', 'final RMSE [m] (log)', True)])]
    for tag, specs in groups:
        fig, ax = plt.subplots(1, 2, figsize=(4.9, 2.25))
        for k, (key, lab, logy) in enumerate(specs):
            for i, m in enumerate(ms):
                v = [d[key] for d in D if d['method'] == m and d[key] is not None]
                v2 = [d[key] for d in D if d['method'] == m and d['loc'] == 'corridor'
                      and d[key] is not None]
                pos = i + 1
                bp = ax[k].boxplot([v], positions=[pos - 0.17], widths=.30, patch_artist=True,
                                   showfliers=logy, medianprops=dict(color='k', lw=.9),
                                   flierprops=dict(marker='o', ms=2.4, mfc='none', mec='k', mew=.4))
                bp['boxes'][0].set(facecolor=sty[m], alpha=.55, lw=.5)
                bp2 = ax[k].boxplot([v2], positions=[pos + 0.17], widths=.30, patch_artist=True,
                                    showfliers=logy, medianprops=dict(color='k', lw=.9, ls='--'),
                                    flierprops=dict(marker='o', ms=2.4, mfc='none', mec='k', mew=.4))
                bp2['boxes'][0].set(facecolor=sty[m], alpha=.95, lw=.5)
            ax[k].set_xticks(range(1, len(ms) + 1))
            ax[k].set_xticklabels(ms, fontsize=9.5)
            ax[k].set_ylabel(lab, fontsize=9)
            ax[k].tick_params(labelsize=8.5)
            ax[k].text(0.01, 1.02, '(%s)' % 'abcd'[2 * (tag == 'b') + k],
                       transform=ax[k].transAxes, va='bottom', ha='left',
                       fontsize=10.5, fontweight='bold')
            if logy:
                ax[k].set_yscale('log')
                ax[k].axhline(1.0, color='k', lw=.5, ls=':')
        if tag == 'a':
            lo, hi = ax[0].get_ylim()
            ax[0].set_ylim(lo, hi + 0.22 * (hi - lo))
            ax[0].plot([], [], 's', mfc='#888', alpha=.55, mec='k', label='room')
            ax[0].plot([], [], 's', mfc='#888', alpha=.95, mec='k', label='corridor')
            ax[0].legend(frameon=False, fontsize=8, loc='upper right')
        fig.tight_layout(w_pad=1.2)
        fig.savefig(os.path.join(FIG, 'fig_l1_mc_%s.pdf' % tag))
        fig.savefig(os.path.join(FIG, 'fig_l1_mc_%s.png' % tag))
        plt.close(fig)


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if which in ('all', 'panels'):
        panels_scene(103, 'room')
    if which in ('all', 'time'):
        panels_time(103, 'room')
    if which in ('all', 'mc'):
        panels_mc()
    print('done')
