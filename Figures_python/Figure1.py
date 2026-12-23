# -*- coding: utf-8 -*-
# Figure 1 of the manuscript
# picture: ../Figures/Figure1.png
"""
Figure 1: linear trend of the normalized TC track density, 1979-2024 (KDE of the positive minus KDE of the negative trends)
Input: data/TC_time_1979_2024_not_set_noET_34kt.nc
"""

import os

import matplotlib
matplotlib.use('Agg')
import cartopy.crs as ccrs
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import gaussian_kde
import netCDF4 as nc


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
YEARS = np.arange(1979, 2025)
custom_bwr = mcolors.LinearSegmentedColormap.from_list(
    'custom_bwr', [(0, 'blue'), (0.48, 'white'), (0.52, 'white'), (1, 'red')])


def map_format(ax, labelsize=14, extent=(100, 180, 0, 50)):
    """coastlines, borders and tick labels"""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
    ax.coastlines(resolution='50m', linewidth=1)
    ax.set_xticks(np.linspace(-180, 180, 37), crs=ccrs.PlateCarree())
    ax.set_yticks(np.linspace(-90, 90, 19), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.add_feature(cfeature.BORDERS, linewidth=0.5)
    ax.tick_params(axis='both', labelsize=labelsize)
    ax.set_extent(extent, crs=ccrs.PlateCarree())


def kde_difference(f, lon, lat):
    """weighted Gaussian KDE of the positive part minus the one of the negative part of a gridded field;
    each KDE is multiplied by the sum of its part, so the values stay trends of the density"""
    def part(mask):
        if mask.sum() < 3:
            return np.zeros(f.shape)
        w = np.abs(f[mask])
        k = gaussian_kde(np.vstack([lon[mask], lat[mask]]), bw_method='silverman', weights=w)
        return k(np.vstack([lon.ravel(), lat.ravel()])).reshape(f.shape) * w.sum()
    return part(f > 0) - part(f < 0)


def save(fig, name, dpi=600, tight=True, **kw):
    if tight:
        fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(FIG + name, dpi=dpi, **({'bbox_inches': 'tight'} | kw))
    plt.close(fig)
    print('saved', FIG + name, flush=True)


LON1, LAT1 = np.meshgrid(np.arange(100.5, 180.0), np.arange(0.5, 50.0))     # centres of the boxes


def read_points():
    """all track points sorted by time: lon, lat, year, genesis (True at the first point of a TC)"""
    with nc.Dataset(DATA + 'TC_time_1979_2024_not_set_noET_34kt.nc') as d:
        lon, lat, time, lifetime = (np.array(d.variables[name][:]) for name in ('lon', 'lat', 'time', 'lifetime'))
    return lon, lat, time // 10 ** 6, lifetime == 0


def count(lon, lat):
    """number of points in each 1-degree box of 100E-180, 0-50N"""
    return np.histogram2d(lat, lon, bins=(np.arange(52.0), np.arange(100.0, 182.0)))[0][:50, :80]


def slope(y):
    """linear trend per year of yearly values (46, ...)"""
    t = YEARS - YEARS.mean()
    return np.tensordot(t, y - y.mean(axis=0), 1) / np.sum(t ** 2)


# ==================== figure ====================


lon, lat, year, _ = read_points()
density = np.array([count(lon[year == y], lat[year == y]) / np.sum(year == y) for y in YEARS])
change = kde_difference(slope(density) * 10, LON1, LAT1) * 1e4               # 1e-4 per decade

fig, ax = plt.subplots(subplot_kw={'projection': ccrs.PlateCarree()}, figsize=(10, 5), dpi=144)
map_format(ax)
levels = np.linspace(-1, 1, 11)
shading = ax.pcolormesh(LON1, LAT1, change, cmap=custom_bwr, alpha=0.7, transform=ccrs.PlateCarree(),
                        norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1))
lines = ax.contour(LON1, LAT1, change, levels=levels, colors='black', linewidths=0.4, transform=ccrs.PlateCarree())
ax.clabel(lines, inline=True, fontsize=8, fmt='%.1f')
ax.set_title('Kernel density of TC Track Change (Increase: Red, Decrease: Blue) \n 1979-2024', fontsize=14, fontweight='bold')
cbar = fig.colorbar(shading, ax=ax, ticks=levels, orientation='vertical')
cbar.set_label('KDE 1979-2024\n($10^{-4}$ decade$^{-1}$)', fontsize=14, fontweight='bold')
cbar.ax.tick_params(labelsize=12)
save(fig, 'Figure1.png', tight=False, bbox_inches=None)
