# -*- coding: utf-8 -*-
# Figure S2 of the supporting information
# copied from AGU-response-final-261213/figures_python/figures/FigureS2.py; picture: ../Figures/FigureS2.png
"""
Figure S2: yearly Jun-Nov mean virtual temperature anomaly (500-1000 hPa, 100E-180, 0-50N) with linear fits of 1979-2003
and 2004-2024; shading: 95% confidence intervals from the HAC covariance (two lags)
Input: data/Tvbar_hgt_monthly.nc
"""

import os

import matplotlib
matplotlib.use('Agg')
import netCDF4 as nc
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
LON2D, LAT2D = np.meshgrid(LON, LAT)
COSLAT2D = np.cos(np.deg2rad(LAT2D))
YEARS = np.arange(1979, 2025)
NY, NM = len(YEARS), len(YEARS) * 6
DAYS = np.array([30, 31, 31, 30, 31, 30])                # days of each month, Jun-Nov


def save(fig, name, dpi=600, tight=True, **kw):
    if tight:
        fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(FIG + name, dpi=dpi, **({'bbox_inches': 'tight'} | kw))
    plt.close(fig)
    print('saved', FIG + name, flush=True)


# ==================== figure ====================


with nc.Dataset(DATA + 'Tvbar_hgt_monthly.nc') as d:
    tv = np.sum(np.array(d.variables['Tvbar_m'][:], float) * COSLAT2D, axis=(1, 2)) / COSLAT2D.sum()
tv = np.average(tv.reshape(NY, 6), axis=1, weights=DAYS)
tv -= tv.mean()

t, post = YEARS - 2004, YEARS >= 2004
x = np.column_stack([np.ones(NY), t, post, post * t]).astype(float)
fit = sm.OLS(tv, x).fit(cov_type='HAC', cov_kwds={'maxlags': 2}, use_t=True).get_prediction(x)
low, high = fit.conf_int().T

plt.rcParams.update({'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8})
fig, ax = plt.subplots(figsize=(6.8, 3.8), constrained_layout=True)
for period, color, name in ((~post, '#0072B2', '1979–2003'), (post, '#D55E00', '2004–2024')):
    ax.fill_between(YEARS[period], low[period], high[period], color=color, alpha=0.16, linewidth=0)
    ax.plot(YEARS[period], fit.predicted_mean[period], color=color, linewidth=2.0, label=f'Linear fit ({name})')
ax.scatter(YEARS, tv, s=25, facecolor='0.25', edgecolor='white', linewidth=0.45, zorder=4, label='Annual JJASON mean Tv')
ax.axvline(2003.5, color='0.35', linestyle='--', linewidth=1.1, alpha=0.6)
ax.axhline(0, color='0.65', linewidth=0.7, linestyle=':')
ax.set_xlim(1978, 2025)
ax.set_xticks(np.arange(1979, 2025, 5))
ax.set_xlabel('Year')
ax.set_ylabel('WNP JJASON mean Tv (K)')
ax.legend(loc='upper left', frameon=False, ncol=2, handlelength=2.2)
ax.tick_params(axis='both', length=3)
ax.spines[['top', 'right']].set_visible(False)
save(fig, 'FigureS2.png', tight=False)
