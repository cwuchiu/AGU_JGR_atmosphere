# -*- coding: utf-8 -*-
# Figure 8 of the manuscript
# picture: ../Figures/Figure8.png
"""
Figure 8: long-term changes in TC genesis, Jun-Nov 1979-2024
  (a) mean genesis longitude, (b) mean genesis latitude, (c) mean genesis location of each year, (d) trend of the genesis density (KDE)
Input: data/TC_time_1979_2024_not_set_noET_34kt.nc
"""

import os

import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import TwoSlopeNorm
import matplotlib.colors as mcolors
from scipy import stats
from scipy.stats import gaussian_kde
import netCDF4 as nc


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
YEARS = np.arange(1979, 2025)
PVALUE = 'p-value'
custom_bwr = mcolors.LinearSegmentedColormap.from_list(
    'custom_bwr', [(0, 'blue'), (0.48, 'white'), (0.52, 'white'), (1, 'red')])


def trend(x, y):
    """linear trend: slope, intercept, half width of the 95% confidence interval, p-value (two-sided)"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    r = stats.linregress(x[ok], y[ok])
    return r.slope, r.intercept, stats.t.ppf(0.975, ok.sum() - 2) * r.stderr, r.pvalue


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


def grid_labels(ax):
    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.5, crs=ccrs.PlateCarree())
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {'size': 11}


lon, lat, year, genesis = read_points()
lon, lat, year = lon[genesis], lat[genesis], year[genesis]
mean_lon, mean_lat = (np.array([x[year == y].mean() for y in YEARS]) for x in (lon, lat))
density = np.array([count(lon[year == y], lat[year == y]) / np.sum(year == y) for y in YEARS])
kde = kde_difference(slope(density) * 10, LON1, LAT1) * 1e4                  # 1e-4 per decade

plt.rcParams.update({'font.size': 13, 'axes.titlesize': 15, 'axes.labelsize': 13, 'xtick.labelsize': 12, 'ytick.labelsize': 12,
                     'legend.fontsize': 11})
fig = plt.figure(figsize=(18, 12))
gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.15], hspace=0.32, wspace=0.55)
ends = []
for k, (y, color, title, ylabel) in enumerate(((mean_lon, 'royalblue', '(a) Genesis Longitude', 'Longitude (°E)'),
                                               (mean_lat, 'darkgreen', '(b) Genesis Latitude', 'Latitude (°N)'))):
    ax = fig.add_subplot(gs[0, 2 * k:2 * k + 2])
    s, b, _, pvalue = trend(YEARS, y)
    line = s * YEARS + b
    ends.append(line[[0, -1]])
    ax.plot(YEARS, line, '--', color='crimson', linewidth=2,
            label=f'Trend: {s * 10:.2f}° decade$^{{-1}}$\n({PVALUE}={pvalue:.2e})')
    ax.plot(YEARS, y, 'o-', color=color, linewidth=1.8, markersize=4)
    ax.set_title(title, fontweight='bold', pad=10)
    ax.set_xlabel('Year')
    ax.set_ylabel(ylabel)
    ax.set_xticks(np.arange(1980, 2025, 10))
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.set_ylim(top=y.max() + 0.30 * (y.max() - y.min()))
    ax.legend(loc='upper left')

ax = fig.add_subplot(gs[0, 4:6], projection=ccrs.PlateCarree())
ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor='gray')
ax.set_extent([125, 155, 7.5, 22.5], crs=ccrs.PlateCarree())
grid_labels(ax)
points = ax.scatter(mean_lon, mean_lat, c=YEARS, cmap='seismic', s=45, edgecolor='k', linewidths=0.5, transform=ccrs.PlateCarree(), zorder=3)
start, end = zip(*ends)
ax.annotate('', xy=end, xytext=start, transform=ccrs.PlateCarree(), zorder=4,
            arrowprops=dict(facecolor='red', edgecolor='black', width=2, headwidth=7, alpha=0.85))
ax.set_title('(c) Annual Mean Genesis Location', fontweight='bold', pad=10)
ax.set_aspect('auto')
cb = fig.colorbar(points, ax=ax, orientation='horizontal', fraction=0.06, pad=0.22, aspect=30, ticks=np.linspace(1979, 2024, 10))
cb.set_label('Year', fontsize=11)
cb.ax.tick_params(labelsize=10)

levels = np.linspace(-2.5, 2.5, 11)
ax = fig.add_subplot(gs[1, 1:5], projection=ccrs.PlateCarree())
ax.coastlines(resolution='50m', linewidth=0.8)
ax.add_feature(cfeature.BORDERS, linewidth=0.5)
ax.set_extent([100, 180, 0, 50], crs=ccrs.PlateCarree())
grid_labels(ax)
shading = ax.pcolormesh(LON1, LAT1, kde, cmap=custom_bwr, alpha=0.9, transform=ccrs.PlateCarree(),
                        norm=TwoSlopeNorm(vmin=-2.5, vcenter=0, vmax=2.5))
lines = ax.contour(LON1, LAT1, kde, levels=levels, colors='black', linewidths=0.4, transform=ccrs.PlateCarree())
ax.clabel(lines, inline=True, fontsize=8, fmt='%.1f')
ax.set_title('(d) Genesis Density Trend (1979-2024)', fontweight='bold', pad=10)
ax.set_aspect('auto')
cb = fig.colorbar(shading, ax=ax, location='bottom', ticks=levels, aspect=45, shrink=0.9, pad=0.10)
cb.set_label('Genesis KDE ($10^{-4}$ decade$^{-1}$)', fontsize=14, labelpad=8)
cb.ax.tick_params(labelsize=11)
save(fig, 'Figure8.png', tight=False)
