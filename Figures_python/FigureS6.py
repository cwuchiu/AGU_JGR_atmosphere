# -*- coding: utf-8 -*-
# Figure S6 of the supporting information
# copied from AGU-response-final-261213/figures_python/figures/FigureS4.py; picture: ../Figures/FigureS6.png
"""
Figure S6: density of the TC track points relative to the genesis location, (a) 1979-2001 and (b) 2002-2024
Input: IBTrACS
"""

import os

import matplotlib
matplotlib.use('Agg')
import cartopy.crs as ccrs
import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
import xarray as xr


# ==================== settings and functions (copied from the shared modules) ====================


FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
IBTRACS = '/Dellwork5/cwuchiu/IBTrACS.WP.v04r01.nc'
YEARS = np.arange(1979, 2025)
MONTHS = np.arange(6, 12)


def save(fig, name, dpi=600, tight=True, **kw):
    if tight:
        fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(FIG + name, dpi=dpi, **({'bbox_inches': 'tight'} | kw))
    plt.close(fig)
    print('saved', FIG + name, flush=True)


def read_tracks():
    """IBTrACS tracks, one (lon, lat, time) per TC; time = YYYYMMDDHH"""
    with xr.open_dataset(IBTRACS, mask_and_scale=False, decode_times=False) as d:
        lon, lat, wind, season, basin, nature, track_type, time = (
            d[name].values for name in ('usa_lon', 'usa_lat', 'usa_wind', 'season', 'basin', 'nature', 'track_type', 'iso_time'))
    tracks = []
    for year in YEARS:
        kind = b'PROVISIONAL' if year == 2024 else b'main'
        for i in np.where((season == year) & (basin[:, 0] == b'WP') & (track_type == kind) & (wind.max(axis=1) >= 34))[0]:
            if not all(int(t[5:7]) in MONTHS for t in time[i] if t):
                continue
            ok = (lat[i] != -9999) & (lon[i] >= 100) & (lat[i] >= 0) & (nature[i] != b'ET')
            if ok.any():
                hour = np.array([int(t[0:4] + t[5:7] + t[8:10] + t[11:13]) for t in time[i, ok]])
                tracks.append((lon[i, ok], lat[i, ok], hour))
    return tracks


# ==================== figure ====================


def relative_density(tracks):
    """smoothed two-dimensional histogram of the positions relative to the first point: x, y, density"""
    dx, dy = (np.concatenate([t[k] - t[k][0] for t in tracks if len(t[k]) > 1]) for k in (0, 1))
    h, x, y = np.histogram2d(dx, dy, bins=60, range=[(-30, 10), (-10, 20)], density=True)
    return (x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2, gaussian_filter(h.T, sigma=1.5)


tracks = read_tracks()
early, late = ([t for t in tracks if (t[2][0] // 10 ** 6 >= 2002) == k] for k in (False, True))

fig, axes = plt.subplots(2, 1, figsize=(10, 10), layout='constrained', subplot_kw={'projection': ccrs.PlateCarree()})
levels = np.linspace(0, 0.02, 11)
for ax, period, title in zip(axes, (early, late), ('(a) 1979-2001', '(b) 2002-2024')):
    shading = ax.contourf(*relative_density(period), levels=levels, cmap='hot_r')
    ax.set_title(title, fontweight='bold', fontsize=16)
    ax.set_xlabel('Relative Longitude', fontsize=16)
    ax.tick_params(axis='both', labelsize=16)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.set_extent([-20, 5, -5, 10])
    ax.plot(0, 0, 'bX', markersize=10)
    ax.set_xticks([-20, -10, 0], crs=ccrs.PlateCarree())
    ax.set_yticks([-5, 5], crs=ccrs.PlateCarree())
axes[0].set_ylabel('Relative Latitude', fontsize=16)
cbar = fig.colorbar(shading, ax=axes, location='bottom', ticks=levels, pad=0.01, aspect=40, shrink=0.6)
cbar.set_label('Track density', fontsize=16)
cbar.ax.tick_params(labelsize=14)
fig.suptitle('Track density relative to genesis location', fontweight='bold', fontsize=20)
save(fig, 'FigureS6.png', tight=False, bbox_inches=None)
