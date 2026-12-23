# -*- coding: utf-8 -*-
# Figure S10 of the supporting information (same picture as Figure R19)
# copied from AGU-response-final-261213/figures_python/figures/FigureR19.py; picture: ../Figures/FigureS10.png
"""
Figure S10: changes per 1 degree of northward shift of the WNPSH ridge, linear trends removed
  (a) genesis latitude, monsoon trough axis latitude and centroid latitude of the DGPI
  (b) centroid latitude of the DGPI from each single factor
  (c) DGPI and (d) genesis density; stippling: p < 0.05
Input: data/DGPI_ridge.npz, data/WNPSH_index.nc, data/MT_hourly.nc
"""

import os
import warnings

import matplotlib
matplotlib.use('Agg')
import numpy as np
import netCDF4 as nc
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import TwoSlopeNorm


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
YEARS = np.arange(1979, 2025)
NY, NM = len(YEARS), len(YEARS) * 6
DAYS = np.array([30, 31, 31, 30, 31, 30])                # days of each month, Jun-Nov
HOURS = np.tile(DAYS * 24, NY)                           # hours of each month in the hourly files
START = np.concatenate([[0], np.cumsum(HOURS)[:-1]])     # first hour of each month
TITLE_SIZE, LABEL_SIZE, TICK_SIZE, LEGEND_SIZE = 20, 18, 16, 15
custom_bwr = mcolors.LinearSegmentedColormap.from_list(
    'custom_bwr', [(0, 'blue'), (0.48, 'white'), (0.52, 'white'), (1, 'red')])


def nanmean(a, axis=None):
    """mean without missing values, NaN where all values are missing"""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a, axis=axis)


def yearly(monthly):
    """Jun-Nov mean of each year: (276, ...) -> (46, ...)"""
    m = np.asarray(monthly, float)
    return nanmean(m.reshape((NY, 6) + m.shape[1:]), axis=1)


def wnpsh_index(definition, name):
    """monthly mean (276,) of an hourly WNPSH index; names in data/calc_hourly_WNPSH.py"""
    with nc.Dataset(DATA + 'WNPSH_index.nc') as d:
        return np.array(d.variables[name][d.definitions.split(',').index(definition)], float)


def yearly_ridge(definition):
    """mean ridge latitude of all Jun-Nov hours of each year (46,)"""
    lat, hours = (wnpsh_index(definition, name).reshape(NY, 6) for name in ('ridge_lat', 'ridge_hours'))
    return np.nansum(lat * hours, axis=1) / hours.sum(axis=1)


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


def save(fig, name, dpi=600, tight=True, **kw):
    if tight:
        fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(FIG + name, dpi=dpi, **({'bbox_inches': 'tight'} | kw))
    plt.close(fig)
    print('saved', FIG + name, flush=True)


# ==================== figure ====================


plt = plt
plt.rcParams['hatch.color'] = 'gray'
T = YEARS - YEARS.mean()
rng = np.random.default_rng(2026)

# ==================== yearly series ====================
z = np.load(DATA + 'DGPI_ridge.npz')
ridge = yearly_ridge('Tv1979')
with nc.Dataset(DATA + 'MT_hourly.nc') as d:
    mt = np.ma.filled(d.variables['mt_mean_hourly'][:], np.nan).astype(float)
mt = yearly([nanmean(mt[s:s + n]) for s, n in zip(START, HOURS)])


def detrend(y):
    return y - np.polyval(np.polyfit(T, y, 1), T)


def regression(y):
    """slope per degree of ridge latitude and its 95% confidence interval from a bootstrap over the years"""
    x, y = detrend(ridge), detrend(y)
    i = rng.integers(0, NY, (5000, NY))
    return (np.sum(x * y) / np.sum(x * x),
            *np.percentile(np.sum(x[i] * y[i], axis=1) / np.sum(x[i] ** 2, axis=1), [2.5, 97.5]))


def bars(ax, items, title, ylim):
    for x, (_, y) in enumerate(items):
        b, lo, hi = regression(y)
        ax.bar(x, b, width=0.5, color='navy')
        ax.errorbar(x, b, yerr=[[b - lo], [hi - b]], fmt='none', ecolor='k', capsize=5, linewidth=2)
        ax.text(x, hi + 0.02 if b >= 0 else lo - 0.02, f'{b:+.2f}', ha='center', va='bottom' if b >= 0 else 'top', fontsize=13)
    ax.set_ylim(*ylim)
    ax.axhline(0, color='k', linewidth=1)
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([name for name, _ in items])
    style_axis(ax, title, None, 'Shift per 1° ridge shift (°)')
    ax.tick_params(axis='x', labelsize=15)


# ==================== figure ====================
fig = plt.figure(figsize=(18, 10.5))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.5], hspace=0.3, wspace=0.22)
bars(fig.add_subplot(gs[0, 0]),
     [('Genesis\nlatitude', z['genesis_lat']), ('MT axis\nlatitude', mt), ('DGPI\ncentroid', z['centroid_all'])],
     '(a) Northward shift per 1° ridge shift', (0, 2.3))
bars(fig.add_subplot(gs[0, 1]),
     [('Vertical\nwind shear', z['centroid_vws']), (r'$\partial u_{500}/\partial y$', z['centroid_dudy500']),
      (r'$\omega_{500}$', z['centroid_omega500']), (r'$\eta_{850}$', z['centroid_eta850'])],
     '(b) DGPI centroid by single factor', (-0.2, 0.45))

for k, (name, title, label) in enumerate((
        ('DGPI', '(c) DGPI per 1° ridge shift', 'DGPI'),
        ('genesis', '(d) Genesis density per 1° ridge shift', 'Genesis density (yr$^{-1}$)'))):
    ax = fig.add_subplot(gs[1, k], projection=ccrs.PlateCarree())
    map_format(ax, extent=(100, 180, 0, 30))
    f = z['slope_' + name]
    vm = np.nanpercentile(np.abs(f), 99)
    ct = ax.pcolormesh(z['lon'], z['lat'], f, cmap=custom_bwr, norm=TwoSlopeNorm(vmin=-vm, vcenter=0, vmax=vm),
                       transform=ccrs.PlateCarree(), alpha=0.7)
    ax.contourf(z['lon'], z['lat'], (z['p_' + name] < 0.05).astype(float), levels=[0.5, 1.5], colors='none', hatches=['...'],
                transform=ccrs.PlateCarree())
    ax.set_title(title, fontsize=14, fontweight='bold')
    cb = fig.colorbar(ct, ax=ax, orientation='vertical', shrink=0.62, pad=0.03)
    cb.set_label(label, fontsize=14, fontweight='bold')
    cb.ax.tick_params(labelsize=12)
save(fig, 'FigureS10.png', tight=False)
