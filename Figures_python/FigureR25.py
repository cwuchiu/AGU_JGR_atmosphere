# -*- coding: utf-8 -*-
# Figure R25 of the response letter
# copied from AGU-response-final-261213/figures_python/figures/FigureR25.py; picture: ../Figures/FigureR25.png
"""
Figure R25, Jun-Nov 1979-2024
  (a) number of TCs in the western North Pacific, (b) number and (c) percentage of TCs within 300 km of Taiwan and Japan
  (d)-(f) the same for TC track points; insets: 300 km ranges
Input: data/TC_near_land.npz
"""

import os

import matplotlib
matplotlib.use('Agg')
import numpy as np
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
from scipy import stats


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
YEARS = np.arange(1979, 2025)
TITLE_SIZE, LABEL_SIZE, TICK_SIZE, LEGEND_SIZE = 20, 18, 16, 15
PVALUE = 'p-value'


def trend(x, y):
    """linear trend: slope, intercept, half width of the 95% confidence interval, p-value"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    r = stats.linregress(x[ok], y[ok])
    return r.slope, r.intercept, stats.t.ppf(0.975, ok.sum() - 2) * r.stderr, r.pvalue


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


def year_axis(ax):
    ax.set_xlim(1979, 2024)
    ax.set_xticks(np.linspace(1979, 2024, 10))
    ax.set_xlabel('Year', fontsize=LABEL_SIZE)


def multi_ts(ax, series, unit, title, ylabel, headroom=0.45, legend_size=13):
    """yearly series with linear trends; series = [(y, color, name), ...]"""
    lo, hi = np.inf, -np.inf
    for y, color, name in series:
        s, i, ci, p = trend(YEARS, y)
        ax.plot(YEARS, y, 'o-', color=color, linewidth=2, markersize=6,
                label=f'{name}: {s * 10:+.2f} ± {ci * 10:.2f}{unit} decade$^{{-1}}$ ({PVALUE} = {p:.2g})')
        ax.plot(YEARS, s * YEARS + i, '--', color=color, linewidth=2)
        lo, hi = min(lo, np.nanmin(y)), max(hi, np.nanmax(y))
    ax.set_ylim(top=hi + headroom * (hi - lo))
    style_axis(ax, title, None, ylabel)
    ax.legend(fontsize=legend_size, loc='upper right')
    ax.set_xlim(1979, 2024)


def save(fig, name, dpi=600, tight=True, **kw):
    if tight:
        fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(FIG + name, dpi=dpi, **({'bbox_inches': 'tight'} | kw))
    plt.close(fig)
    print('saved', FIG + name, flush=True)


# ==================== figure ====================


plt = plt
REGIONS = (('Taiwan', 'navy'), ('Japan', 'darkgreen'))
z = np.load(DATA + 'TC_near_land.npz')


def inset_map(ax):
    """300 km ranges around Taiwan and Japan"""
    pos = ax.get_position()
    axm = fig.add_axes([pos.x0 + 0.004, pos.y1 - 0.36 * pos.height - 0.008, 0.26 * pos.width, 0.36 * pos.height],
                       projection=ccrs.PlateCarree())
    axm.set_extent([113, 152, 17, 50], crs=ccrs.PlateCarree())
    axm.add_feature(cfeature.LAND, facecolor='0.85')
    axm.coastlines(resolution='50m', linewidth=0.5)
    for name, color in REGIONS:
        axm.contour(z['lon'], z['lat'], z['distance_' + name], levels=[300], colors=[color], linewidths=2,
                    transform=ccrs.PlateCarree())
    axm.text(0.97, 0.04, '300 km', transform=axm.transAxes, ha='right', va='bottom', fontsize=13)


fig, axs = plt.subplots(2, 3, figsize=(30, 13.6))
for (ax1, ax2, ax3), key, (a, b, c), unit, ylabel, near in (
        (axs[0], 'storms', 'abc', 'TCs', 'Number of TCs', 'passing within'),
        (axs[1], 'points', 'def', 'TC track points', 'Number of track points', 'within')):
    y = z[key + '_all']
    s, i, ci, p = trend(YEARS, y)
    ax1.plot(YEARS, y, 'o-', color='dimgray', linewidth=2, markersize=6)
    ax1.plot(YEARS, s * YEARS + i, '--', color='crimson', linewidth=2,
             label=f'Trend: {s * 10:.2f} ± {ci * 10:.2f} decade$^{{-1}}$\n({PVALUE} = {p:.2g})')
    ax1.set_ylim(top=y.max() + 0.35 * np.ptp(y))
    style_axis(ax1, f'({a}) Number of WNP {unit} (Jun–Nov)', None, ylabel, 'upper right')
    multi_ts(ax2, [(z[f'{key}_{name}'], color, name) for name, color in REGIONS], '',
                f'({b}) Number of WNP {unit} {near} 300 km', ylabel, headroom=0.65)
    multi_ts(ax3, [(100 * z[f'{key}_{name}'] / y, color, name) for name, color in REGIONS], '%',
                f'({c}) Partition of WNP {unit} {near} 300 km', 'Partition (%)', headroom=0.65)
for ax in axs.ravel():
    year_axis(ax)
fig.tight_layout()
for ax in axs[:, 1:].ravel():
    inset_map(ax)
save(fig, 'FigureR25.png', tight=False)
