# -*- coding: utf-8 -*-
# Figure 3 of the manuscript
# copied from AGU-response-final-261213/figures_python/figures/Figure3.py; picture: ../Figures/Figure3.png
"""
Figure 3: (a) Theil-Sen trend of the adjusted 500 hPa geopotential height (hatching: Mann-Kendall p < 0.05)
          (b) linear change of the 300-850 hPa steering flow per decade (shading: speed, vectors: direction)
Input: data/Tvbar_hgt_monthly.nc, data/fit_curve.nc, data/Monthly_steering_1979_2025_300-850hPa.nc
"""

import os
import warnings
from multiprocessing import Pool

import matplotlib
matplotlib.use('Agg')
import cartopy.crs as ccrs
import netCDF4 as nc
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import pymannkendall as mk
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from scipy import stats


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
YEARS = np.arange(1979, 2025)
NY, NM = len(YEARS), len(YEARS) * 6


def nanmean(a, axis=None):
    """mean without missing values, NaN where all values are missing"""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a, axis=axis)


def yearly(monthly):
    """Jun-Nov mean of each year: (276, ...) -> (46, ...)"""
    m = np.asarray(monthly, float)
    return nanmean(m.reshape((NY, 6) + m.shape[1:]), axis=1)


def tv_offset(start=1979):
    """virtual temperature adjustment of each month (276,) in gpm; start: first year of the adjustment, 1979 or 2004"""
    with nc.Dataset(DATA + 'fit_curve.nc') as d:
        return np.array(d.variables[f'offset_{start}'][:], float)


def save(fig, name, dpi=600, tight=True, **kw):
    if tight:
        fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(FIG + name, dpi=dpi, **({'bbox_inches': 'tight'} | kw))
    plt.close(fig)
    print('saved', FIG + name, flush=True)


def tc_slope(y):
    """linear trend per year of yearly values (46, ...)"""
    t = YEARS - YEARS.mean()
    return np.tensordot(t, y - y.mean(axis=0), 1) / np.sum(t ** 2)


N_WORKERS = 24
LEVELS = np.arange(-0.2, 1.01, 0.1)


def yearly_height():
    """Jun-Nov mean adjusted height of each year (46, 201, 321)"""
    with nc.Dataset(DATA + 'Tvbar_hgt_monthly.nc') as d:
        return yearly(np.array(d.variables['hgt500_m'][:], float) - tv_offset(1979)[:, None, None])


def trend_row(y):
    """Theil-Sen slope and Mann-Kendall p-value along one latitude, y (46, 321)"""
    return [(stats.theilslopes(ts, YEARS)[0], mk.original_test(ts).p) for ts in y.T]


def theil_sen(y):
    """Theil-Sen slope and Mann-Kendall p-value at each grid point, y (46, 201, 321)"""
    with Pool(N_WORKERS) as pool:
        return np.moveaxis(np.array(pool.map(trend_row, y.swapaxes(0, 1))), 2, 0)


def map_axis(ax):
    """map of 100E-180, 0-50N with tick labels"""
    ax.set_xticks(np.linspace(-180, 180, 37), crs=ccrs.PlateCarree())
    ax.set_yticks(np.linspace(-90, 90, 19), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.set_extent([100, 180, 0, 50], crs=ccrs.PlateCarree())
    ax.tick_params(axis='both', labelsize=14)


def draw(ax, slope, p, title):
    """shading and contours of the slope, hatching where p < 0.05"""
    map_axis(ax)
    plt.rcParams['hatch.color'] = 'gray'
    kw = dict(levels=LEVELS, transform=ccrs.PlateCarree())
    shading = ax.contourf(LON, LAT, slope, cmap='RdBu_r', alpha=0.9, extend='both',
                          norm=TwoSlopeNorm(vmin=LEVELS.min(), vcenter=0.0, vmax=LEVELS.max()), **kw)
    lines = ax.contour(LON, LAT, slope, colors='k', linewidths=0.8, **kw)
    ax.clabel(lines, inline=True, fontsize=10, fmt='%.2f')
    ax.contourf(LON, LAT, p, levels=[0, 0.05], colors='none', hatches=['////'], transform=ccrs.PlateCarree())
    ax.coastlines(resolution='50m', linewidth=1, alpha=0.8)
    ax.set_title(title, fontsize=16, fontweight='bold', y=1.03)
    return shading


# ==================== figure ====================


def colorbar(fig, ax, shading, label):
    cax = inset_axes(ax, width='3.2%', height='100%', loc='lower left', bbox_to_anchor=(1.03, 0.0, 1, 1),
                     bbox_transform=ax.transAxes, borderpad=0)
    cbar = fig.colorbar(shading, cax=cax, orientation='vertical')
    cbar.set_label(label, fontsize=14, labelpad=10)
    cbar.ax.tick_params(labelsize=14)


if __name__ == '__main__':
    with nc.Dataset(DATA + 'Monthly_steering_1979_2025_300-850hPa.nc') as d:
        u, v = (tc_slope(yearly(d.variables[name][:NM])) * 10 for name in ('U_steer', 'V_steer'))
    speed = np.hypot(u, v)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 7.5), subplot_kw={'projection': ccrs.PlateCarree()},
                                      gridspec_kw={'wspace': 0.28})
    slope, p = theil_sen(yearly_height())
    shading = draw(ax1, slope, p, '(a) 500 hPa Geopotential Height Trend (1979–2024)')
    colorbar(fig, ax1, shading, '500 hPa geopotential height trend (gpm $yr^{-1}$)')

    map_axis(ax2)
    shading = ax2.contourf(LON, LAT, speed, levels=np.arange(0, 0.71, 0.1), cmap='YlOrRd', extend='max', alpha=0.60,
                           transform=ccrs.PlateCarree())
    s = speed[::10, ::10]
    unit = [np.where(s > 0.05, x[::10, ::10] / s, 0.0) for x in (u, v)]
    ax2.quiver(LON[::10], LAT[::10], *unit, scale=0.6, scale_units='xy', angles='xy', pivot='mid', color='black',
               alpha=0.75, width=0.003, headwidth=3.5, headlength=4.5, transform=ccrs.PlateCarree())
    ax2.coastlines(resolution='50m', linewidth=1, alpha=0.8)
    ax2.set_title('(b) 1979-2024 (300-850 hPa) Steering Flow change', fontsize=16, fontweight='bold', y=1.03)
    colorbar(fig, ax2, shading, 'Steering flow speed change (m s$^{-1}$ decade$^{{-1}}$)')
    save(fig, 'Figure3.png', tight=False)
