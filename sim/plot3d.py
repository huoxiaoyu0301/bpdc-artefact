# -*- coding: utf-8 -*-
"""Layer-2 (3-D) figures: smoke isosurfaces, shaft slice, risk volume."""
import os
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage import measure

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, 'paper', 'figs'); os.makedirs(FIG, exist_ok=True)
RES = 0.5

mpl.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 8.5, 'figure.dpi': 300,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})

D = np.load(os.path.join(ROOT, 'results', 'layer2.npz'), allow_pickle=True)
occ = D['occ'].astype(bool)
smoke = D['smoke'].astype(np.float32)
risk = D['risk'].astype(np.float32)
traj = D['traj']; t_snaps = D['t_snaps']
fire = D['fire']; est = D['est']
NX, NY, NZ = occ.shape
LX, LY, LZ = NX * RES, NY * RES, NZ * RES
FLOORS = [(1, 5), (7, 11), (13, 17)]
SLAB = [0, 6, 12, 18]
STAIR = (60, 70, 18, 29)
SMOKE_CM = mpl.colormaps['bone_r']


def slab_faces(k):
    z = k * RES
    x0, x1, y0, y1 = 0, LX, 0, LY
    ax, bx = STAIR[0] * RES, STAIR[1] * RES
    ay, by = STAIR[2] * RES, STAIR[3] * RES
    return [
        [(x0, y0, z), (ax, y0, z), (ax, y1, z), (x0, y1, z)],
        [(bx, y0, z), (x1, y0, z), (x1, y1, z), (bx, y1, z)],
        [(ax, y0, z), (bx, y0, z), (bx, ay, z), (ax, ay, z)],
        [(ax, by, z), (bx, by, z), (bx, y1, z), (ax, y1, z)],
    ]


def draw_shell(ax, alpha=0.22):
    F = []
    for k in SLAB:
        F += slab_faces(k)
    ax.add_collection3d(Poly3DCollection(F, facecolor='#e9eef1', edgecolor='#5f747c',
                                         linewidths=0.5, alpha=0.50))


def iso(ax, field, level, color, alpha, rel=False):
    f = field / field.max() if rel else field
    if f.max() <= level:
        return
    v, fc, _, _ = measure.marching_cubes(f, level=level)
    v = v * np.array([RES, RES, RES])
    ax.add_collection3d(Poly3DCollection(v[fc], facecolor=color, edgecolor='none', alpha=alpha))


def set_ax(ax, elev=17, azim=-58, zoom=1.55):
    ax.set_xlim(0, LX); ax.set_ylim(0, LY); ax.set_zlim(0, LZ)
    ax.set_box_aspect((LX, LY, LZ * 1.15), zoom=zoom)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off(); ax.set_facecolor('w')


def fig_scene():
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35), sharey=True)
    X = np.arange(NX) * RES; Z = np.arange(NZ) * RES
    band = slice(18, 29)          # corridor width, where the ceiling jet travels
    vmax = 1.6
    for ax2, t, tag in zip(axes, (150, 280, 420), 'abc'):
        i = int(np.argmin(np.abs(t_snaps - t)))
        sl = smoke[i][:, band, :].max(axis=1).T
        im = ax2.pcolormesh(X, Z, sl, cmap='bone_r', vmin=0, vmax=vmax,
                            shading='nearest', rasterized=True)
        ax2.contour(X, Z, sl, levels=[0.05, 0.2, 0.6, 1.2], colors='#e07a5f',
                    linewidths=0.45)
        ax2.contour(X, Z, occ[:, 23, :].T.astype(float), levels=[0.5], colors='k',
                    linewidths=0.6)
        m = traj[:, 4] <= t_snaps[i]
        ax2.plot(traj[m, 0], traj[m, 2], color='#e63946', lw=1.0, alpha=.95)
        ax2.set_xlim(0, LX); ax2.set_ylim(0, LZ); ax2.set_aspect(1.55)
        ax2.set_xlabel('$x$ [m]')
        if ax2 is axes[0]:
            ax2.set_ylabel('$z$ [m]')
            for f_, (z0, z1) in enumerate(FLOORS):
                ax2.text(1.2, (z0 + 2.3) * RES, ['L1', 'L2', 'L3'][f_], fontsize=7,
                         bbox=dict(fc='w', ec='none', alpha=.7, pad=1))
        ax2.text(0.03, 0.94, '(%s)  $t=%d$ s' % (tag, t_snaps[i]), transform=ax2.transAxes,
                 va='top', fontsize=8, fontweight='bold',
                 bbox=dict(fc='w', ec='none', alpha=.65, pad=1.2))
    axes[2].annotate('shaft', xy=(32.5, 6.5), xytext=(22.0, 8.4), fontsize=7,
                     arrowprops=dict(arrowstyle='->', lw=.6),
                     bbox=dict(fc='w', ec='none', alpha=.65, pad=1))
    cb = fig.colorbar(im, ax=axes, fraction=0.030, pad=0.012)
    cb.set_label('smoke concentration $s$ [a.u.]', fontsize=7.5)
    cb.ax.tick_params(labelsize=6.5)
    fig.savefig(os.path.join(FIG, 'fig_l2_scene.pdf'))
    fig.savefig(os.path.join(FIG, 'fig_l2_scene.png'))
    plt.close(fig)


def fig_risk():
    fig = plt.figure(figsize=(7.0, 4.1))
    ax = fig.add_subplot(111, projection='3d')
    ax.computed_zorder = False
    R = risk[-1]
    X, Y = np.meshgrid(np.arange(NX) * RES, np.arange(NY) * RES, indexing='ij')
    norm = mpl.colors.Normalize(vmin=0.0, vmax=0.45)
    for f_, (z0, z1) in enumerate(FLOORS):     # opaque plates first
        zk = z0 + 2
        base = np.zeros((NX, NY, 4))
        base[..., :3] = mpl.colors.to_rgb('#eef1f2')
        base[..., 3] = 0.42
        ax.plot_surface(X, Y, np.full_like(X, zk * RES), facecolors=base,
                        rstride=1, cstride=1, shade=False, linewidth=0,
                        antialiased=False)
    for f_, (z0, z1) in enumerate(FLOORS):     # risk on top of them
        zk = z0 + 2
        C = R[:, :, zk]
        cols = mpl.cm.YlOrRd(norm(C))
        cols[..., 3] = np.where(C > 0.015, 0.95, 0.0)
        ax.plot_surface(X, Y, np.full_like(X, (zk * RES) + 0.02), facecolors=cols,
                        rstride=1, cstride=1, shade=False, linewidth=0,
                        antialiased=False)
        ax.plot([0, LX, LX, 0, 0], [0, 0, LY, LY, 0], [(zk * RES)] * 5,
                color='#5f747c', lw=.5, alpha=.9)
        ax.text(4.2, 2.2, zk * RES + 0.10, 'L%d' % (f_ + 1), fontsize=8,
                color='#153a45', fontweight='bold', zorder=30)
    ax.plot(traj[:, 0], traj[:, 1], traj[:, 2] + 0.45, color='#1f6feb', lw=1.6,
            solid_capstyle='round', alpha=.95)
    ax.scatter(traj[::40, 0], traj[::40, 1], traj[::40, 2] + 0.45, s=5,
               c='w', edgecolors='#1f6feb', linewidths=.5, depthshade=False)
    ax.scatter([fire[0]], [fire[1]], [fire[2] + 0.70], marker='*', s=300, c='#ff9f1c',
               edgecolors='k', linewidths=.7, depthshade=False, zorder=20)
    ax.scatter([est[0]], [est[1]], [est[2] + 0.70], marker='x', s=65, c='k',
               linewidths=1.6, depthshade=False, zorder=21)
    set_ax(ax, elev=21, azim=-72, zoom=1.20)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap='YlOrRd')
    cb = fig.colorbar(sm, ax=ax, fraction=0.020, pad=0.005, aspect=26)
    cb.set_label('risk $R(\\mathbf{x},t)$', fontsize=7.5)
    cb.ax.tick_params(labelsize=6.5)
    fig.savefig(os.path.join(FIG, 'fig_l2_risk.pdf'))
    fig.savefig(os.path.join(FIG, 'fig_l2_risk.png'))
    plt.close(fig)


def fig_plans():
    """Per-storey plan view of the 3-D field at t=420 s, on a logarithmic scale:
    the shaft coupling is invisible in a linear plan view."""
    S = smoke[-1]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.95), sharey=True)
    norm = mpl.colors.LogNorm(vmin=0.01, vmax=1.5)
    X = np.arange(NX) * RES; Y = np.arange(NY) * RES
    for f_, (z0, z1) in enumerate(FLOORS):
        ax2 = axes[f_]
        P = S[:, :, z0:z1 + 1].max(axis=2).T
        im = ax2.pcolormesh(X, Y, np.maximum(P, 1e-3), cmap='pink_r', norm=norm,
                            shading='nearest', rasterized=True)
        ax2.contour(X, Y, occ[:, :, z0 + 2].T.astype(float), levels=[0.5],
                    colors='k', linewidths=0.55)
        m = (traj[:, 2] > z0 * RES - 0.6) & (traj[:, 2] < (z1 + 1) * RES) & (traj[:, 4] <= t_snaps[-1])
        ax2.plot(traj[m, 0], traj[m, 1], color='#1f6feb', lw=1.0, alpha=.95)
        ax2.set_xlim(0, LX); ax2.set_ylim(0, LY); ax2.set_aspect('equal')
        ax2.set_xlabel('$x$ [m]')
        ax2.text(0.03, 0.94, '(%s) L%d' % ('abc'[f_], f_ + 1), transform=ax2.transAxes,
                 va='top', fontsize=8, fontweight='bold',
                 bbox=dict(fc='w', ec='none', alpha=.7, pad=1.2))
        if f_ == 0:
            ax2.set_ylabel('$y$ [m]')
        if f_ == 1:
            ax2.scatter([fire[0]], [fire[1]], marker='*', s=90, c='#ff9f1c',
                        edgecolors='k', linewidths=.5, zorder=5)
        ax2.add_patch(plt.Rectangle((STAIR[0] * RES, STAIR[2] * RES),
                                    (STAIR[1] - STAIR[0]) * RES, (STAIR[3] - STAIR[2]) * RES,
                                    fill=False, ec='#0b3d91', lw=.8, ls='--'))
    axes[0].text(STAIR[0] * RES + 0.6, STAIR[2] * RES - 1.6, 'shaft', fontsize=6.5,
                 color='#0b3d91')
    cb = fig.colorbar(im, ax=axes, fraction=0.028, pad=0.012)
    cb.set_label('$\\max_z\\, s$ [a.u.]', fontsize=7.5)
    cb.ax.tick_params(labelsize=6.5)
    fig.savefig(os.path.join(FIG, 'fig_l2_plans.pdf'))
    fig.savefig(os.path.join(FIG, 'fig_l2_plans.png'))
    plt.close(fig)


if __name__ == '__main__':
    fig_scene(); fig_risk(); fig_plans(); print('done')
