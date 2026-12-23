# -*- coding: utf-8 -*-
# Figure 2 of the manuscript
# copied from AGU_revision/figures_python_pvalue/figures/Figure2.py; picture: ../Figures/Figure2.png
"""
Figure 2: yearly WNPSH intensity indices (Jun-Nov) and their linear trends
  (a) 850 hPa shear vorticity, (b, c) highest Z500 with and without adjustment, (d) area with and without adjustment
Input: data/shear_vorticity_hourly_new.nc, data/WNPSH_index.nc
"""

import os
import warnings

import matplotlib
matplotlib.use('Agg')
import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
YEARS = np.arange(1979, 2025)
NY, NM = len(YEARS), len(YEARS) * 6
DAYS = np.array([30, 31, 31, 30, 31, 30])                # days of each month, Jun-Nov
HOURS = np.tile(DAYS * 24, NY)                           # hours of each month in the hourly files
START = np.concatenate([[0], np.cumsum(HOURS)[:-1]])     # first hour of each month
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


def save(fig, name, dpi=600, tight=True, **kw):
    if tight:
        fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(FIG + name, dpi=dpi, **({'bbox_inches': 'tight'} | kw))
    plt.close(fig)
    print('saved', FIG + name, flush=True)


# ==================== figure ====================


def p_text(p):
    return f'({PVALUE} = {p:.2f})' if p >= 0.01 else f'({PVALUE} = {p:.2e})'


with nc.Dataset(DATA + 'shear_vorticity_hourly_new.nc') as d:
    sv850 = np.add.reduceat(np.array(d.variables['SV850'][:], float), START) / HOURS

fig, axs = plt.subplots(4, 1, figsize=(10, 14), sharex=True)

panels = [(sv850, 'royalblue', '(a) WNPSHI (850 hPa shear vorticity)', 'Shear Vorticity (m s$^{-1}$)'),
          (wnpsh_index('Tv1979', 'zmax'), 'darkgreen', r'(b) Central Intensity Index ($Z_{max}$) - Adjusted',
           'Geopotential Height (gpm)'),
          (wnpsh_index('ERA5', 'zmax'), 'darkgreen', r'(c) Central Intensity Index ($Z_{max}$) - ERA5',
           'Geopotential Height (gpm)')]
for ax, (y, color, title, ylabel) in zip(axs, panels):
    y = yearly(y)
    slope, intercept, _, pvalue = trend(YEARS, y)
    data, = ax.plot(YEARS, y, '.-', color=color, linewidth=2, markersize=8)
    line, = ax.plot(YEARS, slope * YEARS + intercept, '--', color='crimson', linewidth=2)
    if ax is axs[0]:
        data.set_label(f'Trend: {slope * 10:+.2e} m s$^{{-1}}$ decade$^{{-1}}$ {p_text(pvalue)}')
    else:
        line.set_label(f'Trend: {slope * 10:+.2f} gpm decade$^{{-1}}$ {p_text(pvalue)}')
    ax.set_title(title, fontweight='bold', fontsize=16)
    ax.set_ylabel(ylabel, fontsize=16)
    ax.set_ylim(top=y.max() + 0.30 * (y.max() - y.min()))
    ax.legend(fontsize=12, loc='upper right')

ax = axs[3]
for definition, name, color, trend_color in (('Tv1979', 'Adj', 'royalblue', 'darkblue'), ('ERA5', 'ERA5', 'crimson', 'firebrick')):
    y = yearly(wnpsh_index(definition, 'area'))
    slope, intercept, ci, pvalue = trend(YEARS, y)
    ax.plot(YEARS, y, '.-', color=color, linewidth=2, markersize=8, zorder=2)
    ax.plot(YEARS, slope * YEARS + intercept, '--', color=trend_color, linewidth=2, zorder=3,
            label=f'1979–2024 ({name}): {slope * 10:+.2f} ± {ci * 10:.2f} $\\times$10$^{{6}}$ km$^{{2}}$ decade$^{{-1}}$ '
                  + p_text(pvalue))
ax.set_title('(d) SHAI', fontweight='bold', fontsize=16)
ax.set_ylabel('SHAI (10$^{6}$ km$^{2}$)', fontsize=16)
ax.set_xlim(1979, 2024)
ax.set_xticks(np.linspace(1979, 2024, 10))
ax.set_xlabel('Year', fontsize=16)
ax.legend(fontsize=9, loc='upper left', framealpha=0.9)
for ax in axs:
    ax.tick_params(axis='both', labelsize=14)
save(fig, 'Figure2.png', bbox_inches=None)
