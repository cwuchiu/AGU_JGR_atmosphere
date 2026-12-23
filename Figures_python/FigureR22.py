#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Figure R22 of the response letter (same picture as Figure 11)
# copied from AGU_revision/final_figures_pvalue/FigureN10_ridge_genesis_MT.py; picture: ../Figures/FigureR22.png
"""
Figure R22: WNPSH ridge, genesis latitude and monsoon trough axis
  (a) yearly values (detrended): genesis latitude vs ridge latitude
  (b) same: MT axis latitude vs ridge latitude
Input: compare/Revision_ridge_MT_mechanism.npz, compare/Revision_ridge_MT_original_leadlag.npz
Output: ../Figures/FigureR22.png
(2026-12-13) daily panels (c) and (d) removed
(2026-12-13) MT axis from the tracking algorithm of Figure 9, every hour (was the simplified axis)
"""
import os

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
REV = '/Dellwork4/cwuchiu/AGU_revision/'
CMP = REV + 'compare/'
FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
MAIN = 'adj1979bic'
YEARS = np.arange(1979, 2025)
TITLE_SIZE, LABEL_SIZE, TICK_SIZE, LEGEND_SIZE = 20, 18, 16, 15
C_LON, C_LAT, C_TREND = 'navy', 'darkgreen', 'crimson'


def style_axis(ax, title=None, xlabel=None, ylabel=None, legend=None, grid=True):
    """fonts and grid"""
    if title is not None:
        ax.set_title(title, fontsize=TITLE_SIZE, fontweight='bold')
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=LABEL_SIZE)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
    if grid:
        ax.grid(True, linestyle='--', alpha=0.7)
    ax.tick_params(axis='both', labelsize=TICK_SIZE)
    if legend is not None:
        ax.legend(fontsize=LEGEND_SIZE, loc=legend)


def save(fig, name, tight=True):
    if tight:
        fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(FIG_DIR + name, dpi=600, bbox_inches='tight')
    plt.close(fig)
    print('saved', FIG_DIR + name, flush=True)

z = np.load(CMP + 'Revision_ridge_MT_mechanism.npz', allow_pickle=True)
T = YEARS.astype(float)
TT = T - T.mean()
rng = np.random.default_rng(2026)
RM = f'GPH_ridge_[{MAIN}]'
ridge = z['ridge_' + RM]
mt = np.load(CMP + 'Revision_ridge_MT_original_leadlag.npz')['yearly__MT_axis']


def detr(x):
    x = np.asarray(x, float)
    return x - np.polyval(np.polyfit(TT, x, 1), TT)


def reg(y, x, nboot=5000):
    yd, xd = detr(y), detr(x)
    b = np.sum(xd * yd) / np.sum(xd * xd)
    r = np.corrcoef(xd, yd)[0, 1]
    dof = len(x) - 3
    p = 2 * stats.t.sf(abs(r) * np.sqrt(dof / (1 - r * r)), dof)
    idx = rng.integers(0, len(x), (nboot, len(x)))
    bb = np.sum(xd[idx] * yd[idx], axis=1) / np.sum(xd[idx] ** 2, axis=1)
    return b, r, p, np.percentile(bb, [2.5, 97.5]), xd, yd


fig, axs = plt.subplots(1, 2, figsize=(18, 6.2))
for ax, (y, col, title, ylabel) in zip(axs, ((z['gen_lat'], C_LAT, '(a) Genesis latitude vs ridge latitude', 'Genesis latitude anomaly (°)'),
                                             (mt, C_LON, '(b) Monsoon-trough axis vs ridge latitude',
                                              'MT axis latitude anomaly (°)'))):
    b, r, p, ci, xd, yd = reg(y, ridge)
    ax.plot(xd, yd, 'o', color=col, markersize=9)
    xx = np.array([xd.min() - 0.15, xd.max() + 0.15])
    ax.plot(xx, b * xx, '--', color=C_TREND, linewidth=2,
            label=f'{b:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]° per 1° of ridge shift\n(r = {r:+.2f}, p = {p:.1e})')
    ax.axhline(0, color='k', linewidth=0.8)
    ax.axvline(0, color='k', linewidth=0.8)
    style_axis(ax, title, 'Ridge latitude anomaly (°)', ylabel, 'upper left')
    ax.set_ylim(yd.min() - 0.35, yd.max() + 1.5)             # room for the legend
    print(f'{title}: b = {b:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}], r = {r:+.3f}, p = {p:.2g}')
save(fig, 'FigureR22.png')
