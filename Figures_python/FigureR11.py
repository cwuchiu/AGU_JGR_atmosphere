# -*- coding: utf-8 -*-
# Figure R11 of the response letter
# copied from AGU-response-final-261213/figures_python/figures/FigureR10.py; picture: ../Figures/FigureR11.png
"""
Figure R11: Z500 averaged over 100E-180 in each month (1979-2024 mean) and the Jun-Nov and Jun-Aug backgrounds
Input: ERA5 monthly Z500, data/Z500_background.nc
"""

import os

import matplotlib
matplotlib.use('Agg')
import numpy as np
import netCDF4 as nc
import matplotlib.pyplot as plt


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
ERA5_Z_MONTHLY = ('/Dellwork5/cwuchiu/SH/Monthly_1979-2024_pre.nc',                 # Jun-Sep
                  '/Dellwork4/cwuchiu/AGU_review/ERA5_monthly/Monthly_z_1979-2024_ON.nc')   # Oct-Nov
YEARS = np.arange(1979, 2025)
cm_MONTHS = np.arange(6, 12)
NY, NM = len(YEARS), len(YEARS) * 6
G0 = 9.8                  # m s-2


def month_index(year, month):
    """index of a month in the 276 Jun-Nov months of 1979-2024"""
    return (int(year) - 1979) * 6 + int(month) - 6


def read_monthly_z500(lat_s=0.0, lat_n=50.0):
    """ERA5 monthly mean Z500 (gpm) of the 276 months at all longitudes: z (276, lat, 1440), lat (north to south), lon"""
    out = None
    for path in ERA5_Z_MONTHLY:
        with nc.Dataset(path) as d:
            d.set_auto_mask(False)
            lat, lon = np.array(d.variables['latitude'][:]), np.array(d.variables['longitude'][:])
            j = np.where((lat >= lat_s - 1e-6) & (lat <= lat_n + 1e-6))[0]
            k = int(np.where(np.isclose(d.variables['pressure_level'][:], 500))[0][0])
            t, z = d.variables['valid_time'], d.variables['z']
            z.set_var_chunk_cache(2 ** 30, 10007, 0.75)
            if out is None:
                out = np.full((NM, len(j), len(lon)), np.nan, dtype=np.float32)
            for it, dt in enumerate(nc.num2date(t[:], t.units)):
                if dt.month in cm_MONTHS and YEARS[0] <= dt.year <= YEARS[-1]:
                    out[month_index(dt.year, dt.month)] = np.asarray(z[it, k, j[0]:j[-1] + 1], np.float32) / G0
    return out, lat[j], lon


def save(fig, name, dpi=600, tight=True, **kw):
    if tight:
        fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(FIG + name, dpi=dpi, **({'bbox_inches': 'tight'} | kw))
    plt.close(fig)
    print('saved', FIG + name, flush=True)


# ==================== figure ====================

MONTHS = [('Jun', 'royalblue'), ('Jul', 'darkgreen'), ('Aug', 'crimson'), ('Sep', 'darkorange'), ('Oct', 'purple'), ('Nov', 'dimgray')]
LEGEND_SIZE = 16

z, lat, lon = read_monthly_z500()
profile = z[:, :, (lon >= 100) & (lon <= 180)].mean(axis=2).reshape(NY, 6, len(lat)).mean(axis=0)
with nc.Dataset(DATA + 'Z500_background.nc') as d:
    month = np.array(d.variables['monthly_0_40N'][:]).reshape(NY, 6).mean(axis=0)
jjason, jja = month.mean(), month[:3].mean()

fig, ax = plt.subplots(figsize=(10.5, 6.6))
lines = [ax.plot(p, lat, color=c, linewidth=2.8, label=m)[0] for p, (m, c) in zip(profile, MONTHS)]
ax.axvspan(jjason, jja, color='0.9', zorder=0)
backgrounds = [ax.axvline(b, color='k', linestyle=ls, linewidth=2.4, zorder=1, label=f'{name} background ({b:.0f} gpm)')
               for b, ls, name in ((jjason, '-', 'JJASON'), (jja, '--', 'JJA'))]
ax.set_xlim(5820, 5900)
ax.set_ylim(0, 50)
ax.set_yticks(np.arange(0, 51, 10))
ax.set_yticklabels(['0°'] + [f'{t}°N' for t in np.arange(10, 51, 10)])
ax.add_artist(ax.legend(handles=backgrounds, fontsize=LEGEND_SIZE, loc='upper right', handlelength=2.0, framealpha=1))
ax.legend(handles=lines, fontsize=LEGEND_SIZE, loc='upper right', bbox_to_anchor=(1.0, 0.845), ncol=3, handlelength=1.3,
          columnspacing=0.9, handletextpad=0.4, framealpha=1)
ax.set_title('$Z_{500}$ averaged over 100°E–180°', fontsize=21)
ax.set_xlabel('$Z_{500}$ (gpm)', fontsize=20)
ax.set_ylabel('Latitude', fontsize=20)
ax.tick_params(labelsize=18)
ax.grid(linestyle=':', alpha=0.6)
save(fig, 'FigureR11.png', tight=False)
