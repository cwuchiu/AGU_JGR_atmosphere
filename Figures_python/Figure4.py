# -*- coding: utf-8 -*-
# Figure 4 of the manuscript
# copied from AGU_revision/figures_python_pvalue/figures/Figure4.py; picture: ../Figures/Figure4.png
"""
Figure 4: yearly WNPSH position (Jun-Nov) and its linear trends
  (a) centroid longitude, (b) ridge latitude, (c) western edge, (d) northern edge
Input: data/WNPSH_index.nc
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
    """linear trend: slope, intercept, half width of the 95% confidence interval, p-value (two-sided)"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    r = stats.linregress(x[ok], y[ok])
    return r.slope, r.intercept, stats.t.ppf(0.975, ok.sum() - 2) * r.stderr, r.pvalue


def wnpsh_index(definition, name):
    """monthly mean (276,) of an hourly WNPSH index; names in data/calc_hourly_WNPSH.py"""
    with nc.Dataset(DATA + 'WNPSH_index.nc') as d:
        return np.array(d.variables[name][d.definitions.split(',').index(definition)], float)


def yearly_ridge(definition):
    """mean ridge latitude of all Jun-Nov hours of each year (46,)"""
    lat, hours = (wnpsh_index(definition, name).reshape(NY, 6) for name in ('ridge_lat', 'ridge_hours'))
    return np.nansum(lat * hours, axis=1) / hours.sum(axis=1)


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


def save(fig, name, dpi=600, tight=True, **kw):
    if tight:
        fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(FIG + name, dpi=dpi, **({'bbox_inches': 'tight'} | kw))
    plt.close(fig)
    print('saved', FIG + name, flush=True)


# ==================== figure ====================


lon, west, north = (yearly(wnpsh_index('Tv1979', name)) for name in ('centroid_lon', 'west', 'north'))
panels = [(lon, 'navy', '°E', '(a) Centroid Longitude (1979-2024)', 'Longitude (°E)'),
          (yearly_ridge('Tv1979'), 'darkgreen', '°N', '(b) Ridge Latitude (1979-2024)', 'Latitude (°N)'),
          (west, 'navy', '°E', '(c) Western Edge Longitude (1979-2024)', 'Longitude (°E)'),
          (north, 'darkgreen', '°N', '(d) Northern Edge Latitude (1979-2024)', 'Latitude (°N)')]

fig, axs = plt.subplots(2, 2, figsize=(18, 12), sharex=True)
for ax, (y, color, unit, title, ylabel) in zip(axs.flat, panels):
    slope, intercept, ci, pvalue = trend(YEARS, y)
    ax.plot(YEARS, y, 'o-', color=color, linewidth=2, markersize=6)
    ax.plot(YEARS, slope * YEARS + intercept, '--', color='crimson', linewidth=2,
            label=f'Trend: {slope * 10:.2f} ± {ci * 10:.2f}{unit} decade$^{{-1}}$\n({PVALUE}={pvalue:.2e})')
    ax.set_ylim(top=y.max() + 0.35 * (y.max() - y.min()))
    style_axis(ax, title, None, ylabel, legend='upper right')
for ax in axs[1]:
    year_axis(ax)
save(fig, 'Figure4.png')
