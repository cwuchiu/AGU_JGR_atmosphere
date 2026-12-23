# -*- coding: utf-8 -*-
# Figure 9 of the manuscript
# copied from AGU-response-final-261213/figures_python/figures/Figure9.py; picture: ../Figures/Figure9.png
"""
Figure 9: trajectory model experiments and decomposition of the track density change (1979-2001 to 2002-2024)
  (a-d) simulated track density, (e) total change, (f) change due to genesis points, (g) change due to steering flow
Input: data/trajectory_model.npz
"""

import os

import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from matplotlib.colors import TwoSlopeNorm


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


z = np.load(DATA + 'trajectory_model.npz')
ll, le, el, ee = z['density']
share, (low, high) = float(z['share_genesis']), z['share_genesis_ci']


def map_panel(position, title, color, labelsize, left):
    ax = fig.add_subplot(position, projection=ccrs.PlateCarree(), anchor='S')
    ax.set_extent([100, 180, 0, 50], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='50m', linewidth=0.8, color=color)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=':')
    ax.set_xticks(np.arange(100, 181, 20), crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(0, 51, 10), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(axis='both', labelsize=labelsize)
    if not left:
        ax.set_yticklabels([])
    ax.set_title(title, fontsize=16, fontweight='bold', pad=10)
    return ax


def colorbar(filled, position, ticks, label):
    cb = fig.colorbar(filled, cax=fig.add_subplot(position), orientation='horizontal', ticks=ticks)
    cb.set_label(label, fontsize=16, fontweight='bold')
    cb.ax.tick_params(labelsize=16)


fig = plt.figure(figsize=(28, 14.5))
top = fig.add_gridspec(2, 12, height_ratios=[1, 0.06], top=0.95, bottom=0.53, left=0.05, right=0.96, hspace=0.20, wspace=0.4)
bottom = fig.add_gridspec(2, 12, height_ratios=[1, 0.05], top=0.46, bottom=0.06, left=0.05, right=0.96, hspace=0.20, wspace=0.4)
lon, lat = np.linspace(100, 180, 80), np.linspace(0, 50, 50)

# track density and pattern correlation with (a)
levels = np.linspace(0, 0.002, 11)
for i, (title, density) in enumerate((('(a) Late Genesis + Late Steering Flow', ll), ('(b) Late Genesis + Early Steering Flow', le),
                                      ('(c) Early Genesis + Late Steering Flow', el), ('(d) Early Genesis + Early Steering Flow', ee))):
    ax = map_panel(top[0, 3 * i:3 * i + 3], title, 'gray', 16, i == 0)
    filled = ax.contourf(lon, lat, density, levels=levels, cmap='hot_r', transform=ccrs.PlateCarree())
    if i > 0:
        ax.text(0.95, 0.95, f'PCC = {np.corrcoef(density.ravel(), ll.ravel())[0, 1]:.3f}', transform=ax.transAxes, fontsize=16,
                fontweight='bold', ha='right', va='top', bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='black', alpha=0.8))
colorbar(filled, top[1, 1:11], levels, 'Track Density')

# density change
for i, (title, change) in enumerate((
        ('(e) Total Change (Late - Early)', ll - ee),
        (f'(f) Genesis Shift ({share:.1f}%, 95% CI {low:.0f}–{high:.0f}%)', z['d_genesis']),
        (f'(g) Steering Flow Change ({100 - share:.1f}%, 95% CI {100 - high:.0f}–{100 - low:.0f}%)', z['d_steering']))):
    ax = map_panel(bottom[0, 4 * i:4 * i + 4], title, 'black', 12, i == 0)
    filled = ax.contourf(lon, lat, change, levels=np.linspace(-0.0008, 0.0008, 17), cmap='RdBu_r',
                         norm=TwoSlopeNorm(vmin=-0.0008, vcenter=0, vmax=0.0008), extend='both', transform=ccrs.PlateCarree())
colorbar(filled, bottom[1, 1:11], np.linspace(-0.0008, 0.0008, 9), 'Density Change')
save(fig, 'Figure9.png', dpi=400, tight=False)
