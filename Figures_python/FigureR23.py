# -*- coding: utf-8 -*-
# Figure R23 of the response letter
# copied from AGU-response-final-261213/figures_python/figures/FigureR23.py; picture: ../Figures/FigureR23.png
"""
Figure R23: WNPSH wind ridge latitude (zero of the 500 hPa zonal wind), Jun-Nov 1979-2024
Input: data/wind_ridge.nc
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


def save(fig, name, dpi=600, tight=True, **kw):
    if tight:
        fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(FIG + name, dpi=dpi, **({'bbox_inches': 'tight'} | kw))
    plt.close(fig)
    print('saved', FIG + name, flush=True)


# ==================== figure ====================


plt = plt
with nc.Dataset(DATA + 'wind_ridge.nc') as d:
    y = yearly(np.array(d.variables['ridge_lat'][:]))

s, i, ci, p = trend(YEARS, y)
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(YEARS, y, 'o-', color='darkgreen', linewidth=2, markersize=6)
ax.plot(YEARS, s * YEARS + i, '--', color='crimson', linewidth=2,
        label=f'Trend: {s * 10:.2f} ± {ci * 10:.2f}°N / decade\n({PVALUE} = {p:.2e})')
ax.set_ylim(top=y.max() + 0.35 * (y.max() - y.min()))
style_axis(ax, 'Wind Ridge Latitude (no threshold)', None, 'Latitude (°N)', 'upper right')
year_axis(ax)
save(fig, 'FigureR23.png')
