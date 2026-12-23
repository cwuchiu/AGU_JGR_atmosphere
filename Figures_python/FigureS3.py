# -*- coding: utf-8 -*-
# Figure S3 of the supporting information (same picture as Figure R15)
# copied from AGU-response-final-261213/figures_python/figures/FigureR15.py; picture: ../Figures/FigureS3.png
"""
Figure S3: total cloud cover and 500 hPa vertical velocity (omega) in the WNPSH, without and with the Tv adjustment
  (a) total cloud cover  (b) omega  (c), (d) the same minus the WNP mean
Input: data/cloud_cover_monthly.nc, ERA5 monthly vertical velocity, data/Tvbar_hgt_monthly.nc, data/fit_curve.nc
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
ERA5_W_MONTHLY = '/Dellwork5/cwuchiu/SH/Monthly_W_1979-2024_pre.nc'
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
LON2D, LAT2D = np.meshgrid(LON, LAT)
COSLAT2D = np.cos(np.deg2rad(LAT2D))
YEARS = np.arange(1979, 2025)
MONTHS = np.arange(6, 12)
NY, NM = len(YEARS), len(YEARS) * 6
THRESHOLD = 5880.0        # gpm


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


def wnp_index(lat, lon):
    """slices of a global 0.25-degree grid (north to south) for 100E-180, 0-50N"""
    j, i = int(np.argmin(np.abs(lat - LAT[0]))), int(np.argmin(np.abs(lon - LON[0])))
    return slice(j, j + len(LAT)), slice(i, i + len(LON))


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


# ==================== figure ====================

SERIES = (('ERA5', 'gray', 0.0), (r'$Z_{500,\,\mathrm{adjust}}$', 'darkgreen', tv_offset(1979)[:, None, None]))


def read_omega500():
    """monthly mean omega at 500 hPa (10^-2 Pa s-1)"""
    with nc.Dataset(ERA5_W_MONTHLY) as d:
        d.set_auto_mask(False)
        j, i = wnp_index(np.array(d.variables['latitude'][:]), np.array(d.variables['longitude'][:]))
        k = int(np.where(np.isclose(d.variables['pressure_level'][:], 500))[0][0])
        t = d.variables['valid_time']
        use = [n for n, v in enumerate(nc.num2date(t[:], t.units)) if v.month in MONTHS and v.year in YEARS]
        return d.variables['w'][:, k, j, i][use].astype(float) * 100


def region_mean(x, mask):
    """area-weighted mean over the mask in each month: (46, 6), NaN without a grid cell"""
    w = mask * COSLAT2D
    size = w.sum(axis=(1, 2))
    return np.where(size > 0, (x * w).sum(axis=(1, 2)) / np.where(size > 0, size, 1), np.nan).reshape(NY, 6)


def signed(v):
    """two decimals with a sign, 0.00 without"""
    text = f'{v:+.2f}'
    return '0.00' if float(text) == 0 else text


with nc.Dataset(DATA + 'cloud_cover_monthly.nc') as d:
    cloud = np.array(d.variables['tcc'][:], float)
with nc.Dataset(DATA + 'Tvbar_hgt_monthly.nc') as d:
    z500 = np.array(d.variables['hgt500_m'][:], float)

VARIABLES = ((cloud, 5, ('(a) Total cloud cover inside 5880 gpm', '(c) Total cloud cover minus WNP mean'),
              ('Total cloud cover (%)', 'Difference from WNP mean (%)')),
             (read_omega500(), 1, (r'(b) $\omega_{500}$ inside 5880 gpm', r'(d) $\omega_{500}$ minus WNP mean'),
              (r'$\omega_{500}$ (10$^{-2}$ Pa s$^{-1}$)', r'Difference from WNP mean (10$^{-2}$ Pa s$^{-1}$)')))
fig, axes = plt.subplots(2, 2, figsize=(14, 11.4))
for column, (x, step, titles, ylabels) in zip(axes.T, VARIABLES):
    inside = [region_mean(x, z500 - offset >= THRESHOLD) for _, _, offset in SERIES]
    wnp = region_mean(x, np.ones(x.shape, bool))
    for ax, subtract, title, ylabel in zip(column, (0, wnp), titles, ylabels):
        low, high = np.inf, -np.inf
        for m, (label, color, _) in zip(inside, SERIES):
            y = nanmean(m - subtract, axis=1)
            s, b, ci, p = trend(YEARS, y)
            ax.plot(YEARS, y, 'o-', color=color, linewidth=2, markersize=6,
                    label=f'{label}: {signed(s * 10)} ± {ci * 10:.2f} decade$^{{-1}}$ (p-value = {p:.2g})')
            ax.plot(YEARS, s * YEARS + b, '--', color=color, linewidth=2)
            low, high = min(low, y.min()), max(high, y.max())
        ax.set_title(title, fontsize=18, fontweight='bold', pad=10)
        ax.set_xlabel('Year', fontsize=16)
        ax.set_ylabel(ylabel, fontsize=16)
        ax.set_xlim(1978, 2025)
        ax.set_xticks(np.arange(1979, 2025, 5))
        ax.set_ylim(low - 0.06 * (high - low), high + 0.26 * (high - low))
        ax.yaxis.set_major_locator(plt.MultipleLocator(step))
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.tick_params(axis='both', labelsize=13.5)
        ax.legend(fontsize=13, loc='upper left', handlelength=1.7, handletextpad=0.5, borderpad=0.35)
fig.tight_layout(w_pad=1.2, h_pad=1.8)
save(fig, 'FigureS3.png', tight=False)
