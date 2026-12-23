# -*- coding: utf-8 -*-
# Figure 13 of the manuscript
# copied from AGU-response-final-261213/figures_python/figures/Figure13.py; picture: ../Figures/Figure13.png
"""
Figure 13: yearly Jun-Nov mean 500 hPa geopotential height of the western North Pacific, ERA5 and HiRAM present-day simulation
Input: ERA5 monthly z, HiRAM monthly hgt
"""

import os

import matplotlib
matplotlib.use('Agg')
import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt


# ==================== settings and functions (copied from the shared modules) ====================


FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
ERA5_Z_MONTHLY = ('/Dellwork5/cwuchiu/SH/Monthly_1979-2024_pre.nc',                 # Jun-Sep
                  '/Dellwork4/cwuchiu/AGU_review/ERA5_monthly/Monthly_z_1979-2024_ON.nc')   # Oct-Nov
HIRAM_MONTHLY_DIR = '/Dellwork5/cwuchiu/HiRAM/present_clim/'
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
YEARS = np.arange(1979, 2025)
NY, NM = len(YEARS), len(YEARS) * 6


def month_index(year, month):
    """index of a month in the 276 Jun-Nov months of 1979-2024"""
    return (int(year) - 1979) * 6 + int(month) - 6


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


def hiram(year, month):
    """domain mean 500 hPa height of one month"""
    with nc.Dataset(HIRAM_MONTHLY_DIR + f'mon_{year}{year}_{month:02d}{month:02d}.nc') as d:
        return d.variables['hgt'][5].mean()


def era5_monthly():
    """domain mean 500 hPa height (gpm) of the 276 Jun-Nov months"""
    out = np.full(NM, np.nan)
    for path in ERA5_Z_MONTHLY:
        with nc.Dataset(path) as d:
            j, i = wnp_index(np.array(d.variables['latitude'][:]), np.array(d.variables['longitude'][:]))
            k = int(np.argmin(abs(d.variables['pressure_level'][:] - 500)))
            time = d.variables['valid_time']
            m = [month_index(t.year, t.month) for t in nc.num2date(time[:], time.units)]
            out[m] = np.array(d.variables['z'][:, k, j, i], float).mean(axis=(1, 2)) / 9.81
    return out


era5 = era5_monthly().reshape(NY, 6).mean(axis=1)
present = [np.mean([hiram(year, month) for month in range(6, 12)]) for year in range(1979, 2005)]

fig, ax = plt.subplots(figsize=(10, 6), dpi=144)
ax.plot(YEARS, era5, 'o-', color='navy', linewidth=2, markersize=6, label='ERA5')
ax.plot(YEARS[:26], present, 'o-', color='darkgreen', linewidth=2, markersize=6, label='HiRAM_present')
ax.set_xlabel('year', fontsize=16)
ax.set_ylabel('Geopotential Height (gpm)', fontsize=16)
ax.set_xlim(1979, 2004)
ax.set_xticks(np.linspace(1979, 2004, 6))
ax.tick_params(axis='both', labelsize=16)
ax.legend(fontsize=16)
ax.set_title('WNP Mean Geopotential Height from 1979 to 2004', fontsize=20, fontweight='bold')
save(fig, 'Figure13.png', bbox_inches=None)
