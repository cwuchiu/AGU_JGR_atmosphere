# -*- coding: utf-8 -*-
# Figure R10 of the response letter
# copied from AGU-response-final-261213/figures_python/figures/FigureR9.py; picture: ../Figures/FigureR10.png
"""
Figure R10: background of eddy geopotential height, [Z500] over 0-40N of each year
  (a) Jun-Aug mean  (b) Jun-Nov mean
Input: data/Z500_background.nc
"""

import os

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

with nc.Dataset(DATA + 'Z500_background.nc') as d:
    background = np.array(d.variables['monthly_0_40N'][:]).reshape(NY, 6)

fig, axs = plt.subplots(1, 2, figsize=(18, 6.5))
for ax, months, color, title in ((axs[0], 3, 'purple', '(a) Mean background geopotential height (JJA)'),
                                 (axs[1], 6, 'red', '(b) Mean background geopotential height (JJASON)')):
    multi_ts(ax, [(background[:, :months].mean(axis=1), color, r'[$Z_{500}$]$_{0–40°N}$')], ' gpm', title,
                'Geopotential height (gpm)', headroom=0.3)
    year_axis(ax)
limits = np.array([ax.get_ylim() for ax in axs])
for ax in axs:
    ax.set_ylim(limits[:, 0].min(), limits[:, 1].max())
save(fig, 'FigureR10.png')
