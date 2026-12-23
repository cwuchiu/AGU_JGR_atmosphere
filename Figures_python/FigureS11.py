# -*- coding: utf-8 -*-
# Figure S11 of the supporting information (same picture as Figure R21)
# copied from AGU_revision/final_figures_pvalue/FigureN48_FigureS6_TC_time_C_at.py; picture: ../Figures/FigureS11.png
"""
Figure S11: long-term changes in ln(DGPI + 1) and its four factors at the TC-present time steps (panels a-t)
  columns: observed, WNPSH-related, WPG-related, and the sum of the two parts
Input : compare/Revision_type_freq_TC_time_maps.npz (check_type_freq_TC_time_maps.py)
Output: ../Figures/FigureS11.png
"""

import os

import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures


def save(fig, name, dpi=600, tight=True, **kw):
    if tight:
        fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(FIG + name, dpi=dpi, **({'bbox_inches': 'tight'} | kw))
    plt.close(fig)
    print('saved', FIG + name, flush=True)


# ==================== figure ====================


COLUMNS = ['Observed', 'WNPSH (type frequency)', 'WPG', 'WNPSH + WPG']
ROWS = (('DG_lnDGPI', 'ln(DGPI + 1)', '10$^{-2}$', 100), ('DG_VWS', 'VWS', 'm s$^{-1}$', 1),
        ('DG_eta850', r'$\eta_{850}$', '10$^{-6}$ s$^{-1}$', 10), ('DG_omega500', r'$\omega_{500}$', '10$^{-3}$ Pa s$^{-1}$', 1e3),
        ('DG_dudy500', r'$\partial u_{500}/\partial y$', '10$^{-6}$ s$^{-1}$', 10))
STEPS = (.01, .02, .025, .05, .1, .15, .2, .25, .3, .4, .5, .8, 1, 1.5, 2, 2.5, 3, 4, 5, 8, 10, 20)


def map_axes(ax, left=True, size=13):
    ax.set_extent([100, 180, 0, 50], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='50m', linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5)
    ax.set_xticks(np.arange(100, 181, 20), crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(0, 51, 10), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=size)
    if not left:
        ax.set_yticklabels([])


def levels_of(a):
    """nine contour levels; the 98th percentile of |a| within four steps"""
    q = next(q for q in STEPS if 4 * q >= np.percentile(np.abs(a), 98))
    return np.arange(-4, 5) * q


Z = np.load('/Dellwork4/cwuchiu/AGU_revision/compare/Revision_type_freq_TC_time_maps.npz')
lon1, lat1 = np.arange(100.5, 180), np.arange(0.5, 50)
fig = plt.figure(figsize=(27, 4.6 * len(ROWS)))
gs = fig.add_gridspec(len(ROWS), 4, left=0.04, right=0.93, top=0.97, bottom=0.03, hspace=0.30, wspace=0.13)
for row, (key, name, unit, scale) in enumerate(ROWS):
    maps = Z['C|' + key] * scale / 4.5
    levels, axs = levels_of(maps), []
    for col in range(4):
        ax = fig.add_subplot(gs[row, col], projection=ccrs.PlateCarree())
        axs.append(ax)
        map_axes(ax, col == 0)
        x = maps[col].reshape(50, 80)
        filled = ax.contourf(lon1, lat1, x, levels=levels, cmap='RdBu_r', extend='both', transform=ccrs.PlateCarree())
        ax.contour(lon1, lat1, x, levels=levels, colors='k', linewidths=.45, transform=ccrs.PlateCarree())
        ax.set_title(f'({"abcdefghijklmnopqrst"[4 * row + col]}) {name}: {COLUMNS[col]}', fontsize=15, fontweight='bold')
    cb = fig.colorbar(filled, ax=axs, orientation='vertical', fraction=.012, pad=.01, ticks=levels, extend='both')
    cb.ax.tick_params(labelsize=12)
    cb.set_label(f'{name}\n({unit} decade$^{{-1}}$)', fontsize=13)
save(fig, 'FigureS11.png', dpi=300, tight=False)
