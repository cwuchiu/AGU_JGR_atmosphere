# -*- coding: utf-8 -*-
# Figure R14 of the response letter
# copied from AGU_revision/final_figures_pvalue/FigureN53_FigureR14_ridge_hours.py; picture: ../Figures/FigureR14.png
"""
Figure R14: 1979-2024 trends of the WNPSH indices for Z500 thresholds of 5860-5900 gpm, ERA5 and Tv adjustment
  (a) area  (b) centroid longitude  (c) ridge latitude  (d) western edge  (e) northern edge
Input: data/WNPSH_index.nc
Ridge latitude: mean of all Jun-Nov hours of each year (adjusted and eddy WNPSH), as in Figure R1.
"""

import os
import warnings

import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import netCDF4 as nc
from scipy import stats


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
YEARS = np.arange(1979, 2025)
NY, NM = len(YEARS), len(YEARS) * 6
TITLE_SIZE, LABEL_SIZE, TICK_SIZE, LEGEND_SIZE = 20, 18, 16, 15


def nanmean(a, axis=None):
    """mean without missing values, NaN where all values are missing"""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a, axis=axis)


def yearly(monthly):
    """Jun-Nov mean of each year: (276, ...) -> (46, ...)"""
    m = np.asarray(monthly, float)
    return nanmean(m.reshape((NY, 6) + m.shape[1:]), axis=1)


def trend(x, y):
    """linear trend: slope, intercept, half width of the 95% confidence interval, p-value"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    r = stats.linregress(x[ok], y[ok])
    return r.slope, r.intercept, stats.t.ppf(0.975, ok.sum() - 2) * r.stderr, r.pvalue


def wnpsh_index(definition, name):
    """monthly mean (276,) of an hourly WNPSH index; names in data/calc_hourly_WNPSH.py"""
    with nc.Dataset(DATA + 'WNPSH_index.nc') as d:
        return np.array(d.variables[name][d.definitions.split(',').index(definition)], float)

def yearly_ridge(definition):
    """mean ridge latitude of all Jun-Nov hours of each year (46,), as in Figure R1"""
    lat, hours = (wnpsh_index(definition, name).reshape(NY, 6) for name in ('ridge_lat', 'ridge_hours'))
    return np.nansum(lat * hours, axis=1) / hours.sum(axis=1)


def annual(definition, key):
    """Jun-Nov mean of each year; the ridge latitude of the adjusted and eddy WNPSH from all hours (as Figure R1)"""
    if key == 'ridge_lat' and not definition.startswith('ERA5'):
        return yearly_ridge(definition)
    return yearly(wnpsh_index(definition, key))



def save(fig, name, dpi=600, tight=True, **kw):
    if tight:
        fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(FIG + name, dpi=dpi, **({'bbox_inches': 'tight'} | kw))
    plt.close(fig)
    print('saved', FIG + name, flush=True)


# ==================== figure ====================

THRESHOLDS = np.arange(5860, 5901, 10)
SERIES = [('ERA5', 'gray', 'ERA5 (no adjustment)', -0.7), ('Tv1979', 'darkgreen', r'$\overline{T_v}$ adjusted (1979 start)', 0.7)]
PANELS = [('area', 'Area index (SHAI)', '10$^6$ km$^2$ decade$^{-1}$', (0, 0)),
          ('centroid_lon', 'Centroid Longitude', '° decade$^{-1}$', (1, 0)),
          ('ridge_lat', 'Ridge Latitude', '° decade$^{-1}$', (1, 1)),
          ('west', 'Western Edge Longitude', '° decade$^{-1}$', (2, 0)),
          ('north', 'Northern Edge Latitude', '° decade$^{-1}$', (2, 1))]

fig, axs = plt.subplots(3, 2, figsize=(16, 11), sharex=True)
for letter, (key, title, unit, place) in zip('abcde', PANELS):
    ax = axs[place]
    for name, color, _, dx in SERIES:
        # trend per decade, 95% confidence interval and p-value for each threshold
        s, _, ci, p = np.array([trend(YEARS, annual(name if t == 5880 else f'{name}_{t}', key))
                                for t in THRESHOLDS]).T
        x = THRESHOLDS + dx
        ax.errorbar(x, s * 10, yerr=ci * 10, color=color, linestyle='-', linewidth=2, elinewidth=1.6, capsize=4, zorder=3)
        for use, face in ((p < 0.05, color), (p >= 0.05, 'white')):
            ax.plot(x[use], s[use] * 10, 'o', color=color, markerfacecolor=face, markersize=9, markeredgewidth=2, zorder=4)
    ax.axhline(0, color='k', linewidth=1)
    ax.axvline(5880, color='k', linestyle=':', linewidth=1.5, zorder=1)
    ax.set_title(f'({letter}) {title}', fontsize=TITLE_SIZE, fontweight='bold')
    ax.set_ylabel(f'Trend\n({unit})', fontsize=LABEL_SIZE)
    ax.tick_params(axis='both', labelsize=TICK_SIZE)
    ax.grid(True, linestyle='--', alpha=0.5)
axs[0, 0].set_xticks(THRESHOLDS)
axs[0, 0].set_xlim(5856, 5904)
for ax in axs[2]:
    ax.set_xlabel('Threshold of $Z_{500}$ (gpm)', fontsize=LABEL_SIZE)

# legend
axs[0, 1].axis('off')
axs[0, 1].legend(handles=[Line2D([], [], color=c, linewidth=3, label=label) for _, c, label, _ in SERIES] +
                 [Line2D([], [], color='k', marker='o', linestyle='none', markersize=9, markeredgewidth=2, markerfacecolor=f, label=label)
                  for f, label in (('k', 'p-value < 0.05'), ('white', 'p-value ≥ 0.05'))],
                 fontsize=18, loc='center', labelspacing=0.8, borderpad=0.8)
fig.tight_layout(w_pad=3.0, h_pad=1.0)
fig.align_ylabels(axs)
save(fig, 'FigureR14.png', tight=False)
