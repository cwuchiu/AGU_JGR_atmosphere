# -*- coding: utf-8 -*-
# Figure R3 of the response letter
# copied from AGU_revision/final_figures_pvalue/FigureN50_FigureR3_ridge_hours.py; picture: ../Figures/FigureR3.png
"""
Figure R3: WNPSH indices from eddy geopotential height, threshold 8 gpm
  (a) area  (b) central intensity  (c) centroid longitude  (d) ridge latitude  (e) western edge  (f) northern edge
Input: data/WNPSH_index.nc
Ridge latitude: mean of all Jun-Nov hours of each year (adjusted and eddy WNPSH), as in Figure R1.
"""

import os
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import netCDF4 as nc
from scipy import stats


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
YEARS = np.arange(1979, 2025)
NY, NM = len(YEARS), len(YEARS) * 6
TITLE_SIZE, LABEL_SIZE, TICK_SIZE, LEGEND_SIZE = 20, 18, 16, 15
PVALUE = 'p-value'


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

FIGURES = [('FigureR3.png', [('eddy_JJA_8', '#B8860B', 'Eddy (Jun–Aug mean)'), ('eddy_JJASON_8', '#8B4513', 'Eddy (Jun–Nov mean)')])]
PANELS = [('area', '(a) Area index (SHAI)', 'SHAI (10$^6$ km$^2$)', ''),
          ('zmax', '(b) Central intensity ($Z_{max}$)', '$Z_{max}$ − [$Z_{500}$]$_{0–40°N}$ (gpm)', ' gpm'),
          ('centroid_lon', '(c) Centroid Longitude', 'Longitude (°E)', '°E'),
          ('ridge_lat', '(d) Ridge Latitude', 'Latitude (°N)', '°N'),
          ('west', '(e) Western Edge Longitude', 'Longitude (°E)', '°E'),
          ('north', '(f) Northern Edge Latitude', 'Latitude (°N)', '°N')]

for filename, series in FIGURES:
    fig, axs = plt.subplots(3, 2, figsize=(18, 18), sharex=True)
    for ax, (key, title, ylabel, unit) in zip(axs.ravel(), PANELS):
        multi_ts(ax, [(annual(name, key), color, label) for name, color, label in series],
                    unit, title, ylabel, headroom=0.4)
    for ax in axs[2]:
        year_axis(ax)
    save(fig, filename)
