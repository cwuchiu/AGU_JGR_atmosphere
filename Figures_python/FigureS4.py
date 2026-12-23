# -*- coding: utf-8 -*-
# Figure S4 of the supporting information (same picture as Figure R24)
# copied from AGU-response-final-261213/figures_python/figures/FigureR24.py; picture: ../Figures/FigureS4.png
"""
Figure S4, Jun-Nov 1979-2024
  (a) linear trend of the 925-500 hPa mean temperature; hatching: p < 0.05; blank: mean surface pressure below 925 hPa
  (b) WNPSH ridge latitude and temperature difference between 15-25N and 40-50N, 120E-180
Input: ERA5 monthly temperature and surface pressure, data/WNPSH_index.nc
"""

import os

import matplotlib
matplotlib.use('Agg')
import numpy as np
import netCDF4 as nc
import cartopy.crs as ccrs
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
ERA5_SFC_MONTHLY = '/Dellwork5/cwuchiu/SH/Monthly_1979-2024_sfc.nc'
ERA5_T_MONTHLY = '/Dellwork4/cwuchiu/Monthly/t1940-2024.nc'
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
LON2D, LAT2D = np.meshgrid(LON, LAT)
COSLAT2D = np.cos(np.deg2rad(LAT2D))
YEARS = np.arange(1979, 2025)
NY, NM = len(YEARS), len(YEARS) * 6
DAYS = np.array([30, 31, 31, 30, 31, 30])                # days of each month, Jun-Nov
TITLE_SIZE, LABEL_SIZE, TICK_SIZE, cm_LEGEND_SIZE = 20, 18, 16, 15
PVALUE = 'p-value'


def trend(x, y):
    """linear trend: slope, intercept, half width of the 95% confidence interval, p-value"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    r = stats.linregress(x[ok], y[ok])
    return r.slope, r.intercept, stats.t.ppf(0.975, ok.sum() - 2) * r.stderr, r.pvalue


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
        ax.legend(fontsize=cm_LEGEND_SIZE, loc=legend)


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


plt = plt
plt.rcParams['hatch.color'] = 'gray'
LEGEND_SIZE = 14
WNP = slice(160, 361), slice(400, 721)                              # 50N-0, 100E-180 of the global grid
JUN_NOV = (np.arange(NY)[:, None] * 12 + np.arange(5, 11)).ravel()


# ==================== data ====================
def jun_nov_mean(monthly):
    """yearly Jun-Nov mean weighted by the days of each month"""
    return np.average(monthly.reshape(NY, 6, *monthly.shape[1:]), axis=1, weights=DAYS)


with nc.Dataset(ERA5_T_MONTHLY) as d:
    d.set_auto_mask(False)
    level = np.array(d.variables['pressure_level'][:], float)
    k = np.where((level <= 925) & (level >= 500))[0]
    dp = np.abs(np.diff(level[k]))
    weight = (np.append(dp, 0) + np.append(0, dp)) / 2
    start = (YEARS[0] - 1940) * 12
    temperature = sum(w * d.variables['t'][(slice(start, None), int(n)) + WNP][JUN_NOV].astype(float) for n, w in zip(k, weight))
    temperature = jun_nov_mean(temperature / weight.sum())
with nc.Dataset(ERA5_SFC_MONTHLY) as d:
    d.set_auto_mask(False)
    pressure = jun_nov_mean(d.variables['sp'][(slice(None),) + WNP][JUN_NOV].astype(float)).mean(axis=0)
above = pressure >= 92500.0
temperature = np.where(above, temperature, np.nan)

x = (YEARS - YEARS.mean())[:, None, None]
anomaly = temperature - temperature.mean(axis=0)
slope = np.sum(x * anomaly, axis=0) / np.sum(x ** 2)
error = np.sqrt(np.sum((anomaly - x * slope) ** 2, axis=0) / (NY - 2) / np.sum(x ** 2))
pvalue = 2 * stats.t.sf(np.abs(slope / error), NY - 2)


def box_mean(south, north):
    """area-weighted mean temperature over 120E-180"""
    w = COSLAT2D * (above & (LAT2D >= south) & (LAT2D <= north) & (LON2D >= 120))
    return np.nansum(temperature * w, axis=(1, 2)) / w.sum()


difference = box_mean(15, 25) - box_mean(40, 50)
ridge = yearly_ridge('Tv1979')

# ==================== figure ====================
pc = ccrs.PlateCarree()
fig = plt.figure(figsize=(24, 7.4))
gs = fig.add_gridspec(1, 2, width_ratios=[1.46, 1], wspace=0.42)

# (a) trend map
ax = fig.add_subplot(gs[0], projection=pc)
reds = mcolors.LinearSegmentedColormap.from_list('reds', plt.get_cmap('RdBu_r')(np.linspace(0.5, 1, 128)))
levels = np.round(np.arange(0, 0.501, 0.05), 2)
cf = ax.contourf(LON, LAT, slope * 10, levels=levels, cmap=reds, transform=pc)
ax.contourf(LON, LAT, pvalue, levels=[0, 0.05], colors='none', hatches=['////'], transform=pc)
ax.coastlines(resolution='50m', linewidth=1, alpha=0.8, zorder=4)
ax.set_extent([100, 180, 0, 50], crs=pc)
ax.set_xticks(np.arange(100, 181, 20), crs=pc)
ax.set_yticks(np.arange(0, 51, 10), crs=pc)
ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
ax.yaxis.set_major_formatter(LatitudeFormatter())
style_axis(ax, '(a) Trend in 925-500 hPa Mean Temperature', grid=False)
ax.legend(handles=[Patch(facecolor='none', edgecolor='gray', hatch='////', label=f'{PVALUE} < 0.05')],
          fontsize=LEGEND_SIZE, loc='lower left', framealpha=0.9)
cax = inset_axes(ax, width='3.2%', height='100%', loc='lower left', bbox_to_anchor=(1.03, 0.0, 1, 1),
                 bbox_transform=ax.transAxes, borderpad=0)
cb = fig.colorbar(cf, cax=cax, orientation='vertical', ticks=levels[::2])
cb.set_label('Temperature trend (K decade$^{-1}$)', fontsize=TICK_SIZE, labelpad=12)
cb.ax.tick_params(labelsize=TICK_SIZE)

# (b) time series
ax = fig.add_subplot(gs[1])
ax2 = ax.twinx()
lines = []
for a, y, color, style, size, name, unit in (
        (ax, ridge, 'darkgreen', 'o-', 6, 'Ridge latitude', '°N'),
        (ax2, difference, 'navy', 's-', 5, 'Temperature difference', 'K')):
    s, i, ci, p = trend(YEARS, y)
    lines += a.plot(YEARS, y, style, color=color, linewidth=2, markersize=size,
                    label=f'{name}:\n{s * 10:+.2f} ± {ci * 10:.2f} {unit} decade$^{{-1}}$ ({PVALUE} = {p:.2g})')
    a.plot(YEARS, s * YEARS + i, '--', color=color, linewidth=2)
    a.set_ylim(y.min() - 0.05 * np.ptp(y), y.max() + 0.75 * np.ptp(y))
style_axis(ax, '(b) Ridge Latitude and Temperature Difference')
year_axis(ax)
ax.set_ylabel('Ridge Latitude (°N)', fontsize=LABEL_SIZE, color='darkgreen')
ax.tick_params(axis='y', colors='darkgreen')
ax2.set_ylabel('Temperature Difference (K)', fontsize=LABEL_SIZE, color='navy')
ax2.tick_params(axis='y', labelsize=TICK_SIZE, colors='navy')
ax.legend(handles=lines, fontsize=LEGEND_SIZE, loc='upper left', title=f'r = {np.corrcoef(ridge, difference)[0, 1]:+.2f}',
          title_fontsize=LEGEND_SIZE)
save(fig, 'FigureS4.png', tight=False)
