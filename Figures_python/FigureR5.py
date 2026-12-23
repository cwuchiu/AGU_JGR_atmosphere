# -*- coding: utf-8 -*-
# Figure R5 of the response letter (same picture as Figure 12)
# copied from AGU-response-final-261213/figures_python/figures/FigureR5.py; picture: ../Figures/FigureR5.png
"""
Figure R5 (= Figure 12 of the manuscript): tropical Pacific SST and the east edge of the monsoon trough (MT), Jun-Nov 1979-2024
  (a) SST of the western and central Pacific, (b) longitude of the MT east edge and west Pacific SST gradient (WPG)
Input: ERA5 monthly SST, data/MT_hourly.nc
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
ERA5_SFC_MONTHLY = '/Dellwork5/cwuchiu/SH/Monthly_1979-2024_sfc.nc'
YEARS = np.arange(1979, 2025)
NY, NM = len(YEARS), len(YEARS) * 6
DAYS = np.array([30, 31, 31, 30, 31, 30])                # days of each month, Jun-Nov
TITLE_SIZE, LABEL_SIZE, TICK_SIZE, LEGEND_SIZE = 20, 18, 16, 15
PVALUE = 'p-value'


def nanmean(a, axis=None):
    """mean without missing values, NaN where all values are missing"""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a, axis=axis)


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


WARM, COLD, GREEN, PURPLE = 'crimson', 'navy', 'darkgreen', 'darkorchid'


def sst_box(s, n, w, e):
    """area mean SST of each month (year, month)"""
    with nc.Dataset(ERA5_SFC_MONTHLY) as d:
        lat, lon = np.array(d.variables['latitude'][:]), np.array(d.variables['longitude'][:])
        j, i = np.where((lat >= s) & (lat <= n))[0], np.where((lon >= w) & (lon <= e))[0]
        sst = np.ma.filled(d.variables['sst'][:, j[0]:j[-1] + 1, i[0]:i[-1] + 1], np.nan).astype(float)
    weight = np.cos(np.deg2rad(lat[j]))[:, None] * np.isfinite(sst[0])
    return (np.nansum(sst * weight, axis=(1, 2)) / weight.sum()).reshape(NY, 12)


def jun_nov(monthly):
    return (monthly[:, 5:11] * DAYS).sum(axis=1) / DAYS.sum()


central, west = sst_box(-5, 5, 160, 210), sst_box(0, 10, 130, 150)

# WPG: Jun-Nov SST of each box standardized, central minus western Pacific (same series as in nc_code/data/A1_WNPSH_types.py)
standardize = lambda a: (a - a.mean()) / a.std()
wpg = standardize(central[:, 5:11].mean(axis=1)) - standardize(west[:, 5:11].mean(axis=1))
with nc.Dataset(DATA + 'MT_hourly.nc') as d:
    mt = nanmean(np.array(d.variables['mt_east_hourly'][:], float).reshape(NY, -1), axis=1)

fig, axs = plt.subplots(1, 2, figsize=(23, 7.2))
ax = axs[0]
west, central = jun_nov(west) - 273.15, jun_nov(central) - 273.15
for y, color, name in ((west, WARM, 'West Pacific (0°–10°N, 130°–150°E)'),
                       (central, COLD, 'Central Pacific (5°S–5°N, 160°E–150°W)')):
    s, i, ci, p = trend(YEARS, y)
    ax.plot(YEARS, y, 'o-', color=color, linewidth=2, markersize=6,
            label=f'{name}:\n{s * 10:+.2f} ± {ci * 10:.2f} °C decade$^{{-1}}$ ({PVALUE} = {p:.2g})')
    ax.plot(YEARS, s * YEARS + i, '--', color=color, linewidth=2)
lo, hi = min(west.min(), central.min()), max(west.max(), central.max())
ax.set_ylim(lo - 0.1, hi + 0.6 * (hi - lo))
style_axis(ax, '(a) SST (Jun–Nov)', None, 'SST (°C)')
ax.legend(fontsize=14, loc='upper right')

ax, ax2 = axs[1], axs[1].twinx()
handles = []
for a, y, color, marker, name, unit in ((ax, mt, GREEN, 'o-', 'MT east edge', '°'), (ax2, wpg, PURPLE, 's-', 'WPG', '')):
    s, i, ci, p = trend(YEARS, y)
    handles += a.plot(YEARS, y, marker, color=color, linewidth=2, markersize=6,
                      label=f'{name}: {s * 10:+.2f} ± {ci * 10:.2f}{unit} decade$^{{-1}}$ ({PVALUE} = {p:.2g})')
    a.plot(YEARS, s * YEARS + i, '--', color=color, linewidth=2)
style_axis(ax, '(b) Monsoon Trough East Edge Longitude and WPG', None, 'Longitude (°E)')
style_axis(ax2, ylabel='WPG', grid=False)
for a, y, color in ((ax, mt, GREEN), (ax2, wpg, PURPLE)):
    a.yaxis.label.set_color(color)
    a.tick_params(axis='y', colors=color)
    a.set_ylim(y.min() - 0.05 * (y.max() - y.min()), y.max() + 0.35 * (y.max() - y.min()))
ax.legend(handles=handles, fontsize=14, loc='upper right', title=f'r = {np.corrcoef(wpg, mt)[0, 1]:+.2f}', title_fontsize=14)
for ax in axs:
    year_axis(ax)
save(fig, 'FigureR5.png')
