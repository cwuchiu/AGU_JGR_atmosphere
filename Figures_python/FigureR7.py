# -*- coding: utf-8 -*-
# Figure R7 of the response letter
# copied from AGU-response-final-261213/figures_python/figures/FigureR7.py; picture: ../Figures/FigureR7.png
"""
Figure R7: TC genesis position against WNPSH indices, one dot per year, linear trends removed
  R7: genesis longitude and western edge, area, centroid longitude, (a)-(c) Tv adjustment  (d)-(f) eddy geopotential height
Input: data/WNPSH_index.nc, data/TC_time_1979_2024_not_set_noET_34kt.nc
"""

import os
import warnings

import matplotlib
matplotlib.use('Agg')
import numpy as np
import netCDF4 as nc
import matplotlib.pyplot as plt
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


def wnpsh_index(definition, name):
    """monthly mean (276,) of an hourly WNPSH index; names in data/calc_hourly_WNPSH.py"""
    with nc.Dataset(DATA + 'WNPSH_index.nc') as d:
        return np.array(d.variables[name][d.definitions.split(',').index(definition)], float)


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


def save(fig, name, dpi=600, tight=True, **kw):
    if tight:
        fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(FIG + name, dpi=dpi, **({'bbox_inches': 'tight'} | kw))
    plt.close(fig)
    print('saved', FIG + name, flush=True)


# ==================== figure ====================

T = YEARS - YEARS.mean()
TV = r'$\overline{T_v}$ adjusted'
SERIES = [('Tv1979', 'darkgreen', TV, TV + r': $Z_{500,\ \mathrm{adjust}}$ ≥ 5880 gpm'),
          ('eddy_JJASON_0', 'red', 'eddy', r'Eddy: $Z_{500}$ − [$Z_{500}$]$_{\mathrm{0–40°N,\ Jun–Nov}}$ ≥ 0')]


def index(name, key):
    """yearly anomalies of a WNPSH index without the linear trend"""
    return detrend(yearly(wnpsh_index(name, key)))


def detrend(x):
    return x - np.polyval(np.polyfit(T, x, 1), T)


def limits(x, upper=1.1):
    """axis range around zero"""
    m = np.abs(x).max()
    return -1.1 * m, upper * m


def scatter(ax, x, y, color, title, xlabel, ylabel=None):
    """yearly anomalies with the regression line, r and p-value (n - 3 degrees of freedom)"""
    r, n = np.corrcoef(x, y)[0, 1], len(x) - 3
    p = 2 * stats.t.sf(abs(r) * np.sqrt(n / (1 - r * r)), n)
    b = np.sum(x * y) / np.sum(x * x)
    ax.axhline(0, color='k', linewidth=0.8)
    ax.axvline(0, color='k', linewidth=0.8)
    ax.plot(x, y, 'o', color=color, markersize=9, markeredgecolor='white', markeredgewidth=0.6)
    ends = np.array([x.min(), x.max()])
    p_text = '< 0.001' if p < 0.001 else f'= {p:.2g}'
    ax.plot(ends, b * ends, 'k--', linewidth=2.5, label=f'r = {r:+.2f} (p-value {p_text})'.replace('-0', '−0'))
    style_axis(ax, None, xlabel, ylabel)
    ax.set_title(title, fontsize=TITLE_SIZE, fontweight='bold', pad=10)
    ax.set_axisbelow(True)
    ax.legend(fontsize=16, loc='upper left', handlelength=1.7, handletextpad=0.5, borderpad=0.35)


# yearly mean genesis position
with nc.Dataset(DATA + 'TC_time_1979_2024_not_set_noET_34kt.nc') as d:
    year = np.asarray(d.variables['time'][:]).astype(np.int64) // 1000000
    lon, lat, lifetime = (np.asarray(d.variables[v][:], float) for v in ('lon', 'lat', 'lifetime'))
genesis = lifetime == 0
gen_lat, gen_lon = (detrend(np.array([x[genesis & (year == y)].mean() for y in YEARS])) for x in (lat, lon))

# Figure R7
PANELS = [('west', 'Western edge', 'Western edge anomaly (°)'), ('area', 'Area index (SHAI)', 'SHAI anomaly (10$^6$ km$^2$)'),
          ('centroid_lon', 'Centroid longitude', 'Centroid longitude anomaly (°)')]
fig, axs = plt.subplots(2, 3, figsize=(15, 10.4), sharey=True)
for i, (name, color, short, _) in enumerate(SERIES):
    for j, (key, label, xlabel) in enumerate(PANELS):
        x = index(name, key)
        scatter(axs[i, j], x, gen_lon, color, f'({"abcdef"[3 * i + j]}) {label}\n({short})', xlabel,
                'Genesis longitude anomaly (°)' if j == 0 else None)
        axs[i, j].set_xlim(limits(x))
axs[0, 0].set_ylim(limits(gen_lon, 1.28))
save(fig, 'FigureR7.png')
