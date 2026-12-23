# -*- coding: utf-8 -*-
# Figure S1 of the supporting information
# copied from AGU-response-final-261213/figures_python/figures/FigureS1.py; picture: ../Figures/FigureS1.png
"""
Figure S1: yearly Jun-Nov mean geopotential height of 100E-180, 0-50N at (a) 1000 hPa and (b) 500 hPa with linear trends
Input: ERA5 monthly z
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


FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
ERA5_Z_MONTHLY = ('/Dellwork5/cwuchiu/SH/Monthly_1979-2024_pre.nc',                 # Jun-Sep
                  '/Dellwork4/cwuchiu/AGU_review/ERA5_monthly/Monthly_z_1979-2024_ON.nc')   # Oct-Nov
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
LON2D, LAT2D = np.meshgrid(LON, LAT)
COSLAT2D = np.cos(np.deg2rad(LAT2D))
YEARS = np.arange(1979, 2025)
NY, NM = len(YEARS), len(YEARS) * 6


def month_index(year, month):
    """index of a month in the 276 Jun-Nov months of 1979-2024"""
    return (int(year) - 1979) * 6 + int(month) - 6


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


def wnp_index(lat, lon):
    """slices of a global 0.25-degree grid (north to south) for 100E-180, 0-50N"""
    j, i = int(np.argmin(np.abs(lat - LAT[0]))), int(np.argmin(np.abs(lon - LON[0])))
    return slice(j, j + len(LAT)), slice(i, i + len(LON))


def save(fig, name, dpi=600, tight=True, **kw):
    if tight:
        fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(FIG + name, dpi=dpi, **({'bbox_inches': 'tight'} | kw))
    plt.close(fig)
    print('saved', FIG + name, flush=True)


# ==================== figure ====================


G = 9.80665


def read_height(level):
    """area-weighted mean height (gpm) of the 276 months"""
    out = np.empty(NM)
    for path in ERA5_Z_MONTHLY:
        with nc.Dataset(path) as d:
            j, i = wnp_index(np.array(d.variables['latitude'][:]), np.array(d.variables['longitude'][:]))
            k = int(np.argmin(abs(d.variables['pressure_level'][:] - level)))
            z = np.array(d.variables['z'][:, k, j, i], float) / G
            time = d.variables['valid_time']
            m = [month_index(t.year, t.month) for t in nc.num2date(time[:], time.units)]
            out[m] = np.sum(z * COSLAT2D, axis=(1, 2)) / COSLAT2D.sum()
    return out


fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=400)
for ax, level, title, color in zip(axes, (1000, 500), ('(a) 1000 hPa Geopotential Height', '(b) 500 hPa Geopotential Height'),
                                   ('#1f77b4', '#2ca02c')):
    y = yearly(read_height(level))
    slope, intercept, ci, p = trend(YEARS, y)
    r2 = np.corrcoef(YEARS, y)[0, 1] ** 2
    ax.plot(YEARS, y, marker='o', markersize=4.5, color=color, linewidth=1.5, alpha=0.85, label='WNP mean (Jun-Nov)')
    ax.plot(YEARS, slope * YEARS + intercept, '--', color='#d62728', linewidth=2,
            label=f'Trend: {slope * 10:+.2f} ± {ci * 10:.2f} gpm/decade\nTotal ΔZ: {slope * 45:+.2f} gpm\n'
                  f'(p = {p:.2e}, R² = {r2:.2f})')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=10)
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel('Geopotential Height (gpm)', fontsize=12)
    ax.set_xticks(np.linspace(1979, 2024, 10))
    ax.set_xlim(1979, 2024)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='upper left', fontsize=9.5)
save(fig, 'FigureS1.png')
