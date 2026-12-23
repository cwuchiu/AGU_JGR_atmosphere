# -*- coding: utf-8 -*-
# Figure 10 of the manuscript
# based on AGU-response-final-261213/figures_python/figures/Figure10.py; picture: ../Figures/Figure10.png
"""
Figure 10: environment and monsoon trough at TC times, Jun-Nov 1979-2024
  trends of (a) 500 hPa vertical velocity and (b) meridional gradient of the 500 hPa zonal wind;
  yearly mean (c) longitude and (d) latitude of the monsoon trough axis
Input: data/TC_time_1979_2024_noET_34kt.nc, TC_time_MT_noET_34kt.nc,
       compare/TC_time_omega500_dudy500_yearly.npz (TC_time_omega500_dudy500_yearly.py)
"""

import os
import warnings

import matplotlib
matplotlib.use('Agg')
import numpy as np
import netCDF4 as nc
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.ndimage import gaussian_filter
from scipy import stats


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
CMP = '/Dellwork4/cwuchiu/AGU_revision/compare/'
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
YEARS = np.arange(1979, 2025)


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


def save(fig, name, dpi=600, tight=True, **kw):
    if tight:
        fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(FIG + name, dpi=dpi, **({'bbox_inches': 'tight'} | kw))
    plt.close(fig)
    print('saved', FIG + name, flush=True)


# ==================== figure ====================


with nc.Dataset(DATA + 'TC_time_1979_2024_noET_34kt.nc') as d:
    year = np.array(d.variables['time'][:]) // 1000000


def smoothed_trend(mean):
    """smoothed linear trend per decade of the yearly mean at TC times"""
    x = YEARS - YEARS.mean()
    return gaussian_filter(np.sum(x[:, None, None] * (mean - mean.mean(axis=0)), axis=0) / np.sum(x ** 2) * 10, sigma=1.5)


# yearly mean vertical velocity and meridional gradient of the zonal wind at 500 hPa at TC times
Z = np.load(CMP + 'TC_time_omega500_dudy500_yearly.npz')

# mean position of the monsoon trough axis at each TC time, averaged over each year
with nc.Dataset(DATA + 'TC_time_MT_noET_34kt.nc') as d:
    mt_lat = np.array(d.variables['mt_lat'][:])
mt_lon = np.where(np.isfinite(mt_lat), LON, np.nan)
mt_lon, mt_lat = (np.array([nanmean(nanmean(x[year == y], axis=1)) for y in YEARS]) for x in (mt_lon, mt_lat))

fig = plt.figure(figsize=(21, 12), dpi=144)
for n, (field, levels, label, title) in enumerate((
        (smoothed_trend(Z['omega500'].astype(float)) * 1e3, np.arange(-6, 6.1, 2),
         r'$\omega_{500}$ Trend (10$^{-3}$ Pa s$^{-1}$ decade$^{-1}$)', r'(a) $\omega_{500}$ Trend (1979-2024)'),
        (smoothed_trend(Z['dudy500'].astype(float)) * 1e6, np.arange(-1.5, 1.6, 0.5),
         r'$\partial u_{500}/\partial y$ Trend (10$^{-6}$ s$^{-1}$ decade$^{-1}$)',
         r'(b) $\partial u_{500}/\partial y$ Trend (1979-2024)')), 1):
    ax = fig.add_subplot(2, 2, n, projection=ccrs.PlateCarree())
    colors = plt.get_cmap('RdBu_r')(np.linspace(0, 1, len(levels) + 1))
    filled = ax.contourf(LON, LAT, field, levels=levels, colors=colors, extend='both', transform=ccrs.PlateCarree())
    lines = ax.contour(LON, LAT, field, levels=levels, colors='k', linewidths=0.7, transform=ccrs.PlateCarree())
    ax.clabel(lines, inline=True, fontsize=12, fmt='%g')
    ax.coastlines()
    ax.add_feature(cfeature.BORDERS, linestyle=':')
    ax.set_extent([100, 180, 0, 50], crs=ccrs.PlateCarree())
    ax.set_xticks(np.arange(100, 181, 20), crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(0, 51, 10), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(axis='both', labelsize=16)
    cax = inset_axes(ax, width='3.5%', height='100%', loc='lower left', bbox_to_anchor=(1.02, 0, 1, 1), bbox_transform=ax.transAxes,
                     borderpad=0)
    cb = fig.colorbar(filled, cax=cax, orientation='vertical', ticks=levels)
    cb.ax.tick_params(labelsize=14)
    cb.set_label(label, fontsize=16)
    ax.set_title(title, fontsize=18, fontweight='bold')

for n, (y, color, name, direction, yticks, title) in enumerate((
        (mt_lon, 'royalblue', 'Longitude', 'E', np.linspace(120, 145, 6), '(c) Monsoon Trough Longitude (1979-2024)'),
        (mt_lat, 'darkgreen', 'Latitude', 'N', np.linspace(13, 18, 9), '(d) Monsoon Trough Latitude (1979-2024)')), 3):
    ax = fig.add_subplot(2, 2, n)
    slope, intercept, _, p = trend(YEARS, y)
    ax.plot(YEARS, y, 'o-', color=color)
    ax.plot(YEARS, YEARS * slope + intercept, 'r--',
            label=rf'Trend: {slope * 10:.2f} $^\circ${direction} decade$^{{-1}}$ (p={p:.2e})')
    ax.set_title(title, fontsize=18, fontweight='bold')
    ax.set_xlabel('Year', fontsize=16)
    ax.set_ylabel(rf'{name} ($^\circ${direction})', fontsize=16)
    ax.tick_params(axis='both', labelsize=16)
    ax.set_xlim(1979, 2024)
    ax.set_xticks(np.linspace(1979, 2024, 10))
    ax.set_ylim(yticks[0], yticks[-1])
    ax.set_yticks(yticks)
    ax.legend(loc='upper right', fontsize=16)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.set_box_aspect(50 / 80)
save(fig, 'Figure10.png')
