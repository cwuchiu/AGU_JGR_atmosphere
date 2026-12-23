# -*- coding: utf-8 -*-
# Figure 6 of the manuscript
# copied from AGU_revision/figures_python_pvalue/figures/Figure6.py; picture: ../Figures/Figure6.png
"""
Figure 6: the four WNPSH types (northern edge latitude, ridge latitude, WNPSHI), Jun-Nov 1979-2024
  (a-d) track density (shading) and WNPSH occurrence frequency (contours) of each type
  (e-h) yearly frequency of each type from the TC-present time steps (version C) and its trend
Input: data/A1_WNPSH_types.npz, AGU_revision/compare/Revision_type_freq_TC_time.npz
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
from scipy import stats


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
YEARS = np.arange(1979, 2025)
PVALUE = 'p-value'


def trend(x, y):
    """linear trend: slope, intercept, half width of the 95% confidence interval, p-value (two-sided)"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    r = stats.linregress(x[ok], y[ok])
    return r.slope, r.intercept, stats.t.ppf(0.975, ok.sum() - 2) * r.stderr, r.pvalue


def save(fig, name, dpi=600, tight=True, **kw):
    if tight:
        fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(FIG + name, dpi=dpi, **({'bbox_inches': 'tight'} | kw))
    plt.close(fig)
    print('saved', FIG + name, flush=True)


LON1, LAT1 = np.meshgrid(np.arange(100.0, 180.0), np.arange(0.0, 50.0))     # west and south edge of the boxes


# ==================== figure ====================


NAMES = ['south-positioned', 'central, high WNPSHI', 'central, low WNPSHI', 'north-positioned']
COLORS = ('g', 'b', 'k', 'purple')


def map_axes(ax, left=True, size=14):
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


Z = np.load(DATA + 'A1_WNPSH_types.npz')
FREQ = np.load('/Dellwork4/cwuchiu/AGU_revision/compare/Revision_type_freq_TC_time.npz')['C TC hours, whole year']
fig = plt.figure(figsize=(24, 10.5))
gs = fig.add_gridspec(2, 4, top=0.91, bottom=0.08, left=0.07, right=0.96, hspace=0.60, wspace=0.25)
for i in range(4):
    ax = fig.add_subplot(gs[0, i], projection=ccrs.PlateCarree())
    map_axes(ax, i == 0)
    sh = ax.pcolormesh(LON1, LAT1, Z['TRK'][i], cmap='Reds', norm=TwoSlopeNorm(vmin=0, vcenter=0.0010, vmax=0.0020),
                       transform=ccrs.PlateCarree())
    lines = ax.contour(LON[::4], LAT[::4], Z['OCC'][i], levels=np.linspace(0, 1, 11), linewidths=0.8, transform=ccrs.PlateCarree())
    ax.clabel(lines, inline=True, fontsize=8, fmt='%.2f')
    ax.set_title(f'({"abcd"[i]}) Cluster {i + 1} ({NAMES[i]})\nCase number = {int(Z["npt_k"][i])}', fontweight='bold', fontsize=15, pad=10)

    ax = fig.add_subplot(gs[1, i])
    y = FREQ[:, i]
    s, b, _, pvalue = trend(YEARS, y)
    ax.plot(YEARS, y, color=COLORS[i], linewidth=1.8, marker='o', markersize=3)
    ax.plot(YEARS, s * YEARS + b, '--', color='crimson', linewidth=1.5, zorder=999,
            label=f'Slope: {s * 10:.3f} decade$^{{-1}}$\n{PVALUE}={pvalue:.2e}')
    ax.set_ylim(top=y.max() + 0.35 * (y.max() - y.min()))
    ax.legend(loc='upper right', fontsize=11, framealpha=0.8)
    ax.set_title(f'({"efgh"[i]}) Cluster {i + 1}', fontweight='bold', fontsize=16, pad=10)
    ax.set_xlabel('Year', fontsize=15)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.tick_params(axis='both', labelsize=14)
    if i == 0:
        ax.set_ylabel('Occurrence frequency', fontsize=15)
cb = fig.colorbar(sh, cax=fig.add_axes([0.10, 0.515, 0.80, 0.020]), orientation='horizontal', ticks=np.linspace(0, 0.002, 5))
cb.ax.tick_params(labelsize=14)
cb.set_label('Normalized Track Density', fontsize=15, fontweight='bold', labelpad=6)
save(fig, 'Figure6.png', tight=False)
