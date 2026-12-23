# -*- coding: utf-8 -*-
# Figure S9 of the supporting information (same picture as Figure R20)
# copied from AGU-response-final-261213/figures_python/figures/FigureR20.py; picture: ../Figures/FigureS9.png
"""
Figure S9: anomalies of (a)-(d) 850 hPa relative vorticity and (e)-(h) vertical wind shear at the TC times of each WNPSH type,
  stippling where |t| > 2, monsoon trough axis of the type (solid) and of all TC times (dashed)
Input: data/A1_WNPSH_types.npz
"""

import os

import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.ndimage import gaussian_filter


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)


def save(fig, name, dpi=600, tight=True, **kw):
    if tight:
        fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(FIG + name, dpi=dpi, **({'bbox_inches': 'tight'} | kw))
    plt.close(fig)
    print('saved', FIG + name, flush=True)


# ==================== figure ====================


plt.rcParams['hatch.color'] = 'gray'                    # colour of the significance dots

NAMES = ['south-positioned', 'central, high WNPSHI', 'central, low WNPSHI', 'north-positioned']
LAT1, LON1 = np.arange(0.5, 50), np.arange(100.5, 180)


def map_axes(ax, size=16):
    ax.set_extent([100, 180, 0, 50], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='50m', linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5)
    ax.set_xticks(np.arange(100, 181, 20), crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(0, 51, 10), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=size)


Z = np.load(DATA + 'A1_WNPSH_types.npz')
means, mean_all, variances, days = Z['MEANS'], Z['MALL'], Z['VARS'], Z['q_days']
fig = plt.figure(figsize=(30, 10.5))
for row, (j, levels, name, unit) in enumerate(((1, np.arange(-1.0, 1.01, 0.25), 'ζ850', r'10$^{-5}$ s$^{-1}$'),
                                                (0, np.arange(-6.0, 6.01, 1.5), 'VWS', r'm s$^{-1}$'))):
    for c in range(4):
        anomaly = (means[c, j] - mean_all[j]).reshape(50, 80)
        t = anomaly / np.sqrt(variances[c, j].reshape(50, 80) / days[c])
        ax = fig.add_subplot(2, 4, row * 4 + c + 1, projection=ccrs.PlateCarree())
        field = gaussian_filter(anomaly, 0.4)
        filled = ax.contourf(LON1, LAT1, field, levels=levels, cmap=plt.get_cmap('RdBu_r', len(levels) + 1), extend='both',
                             transform=ccrs.PlateCarree())
        ax.contour(LON1, LAT1, field, levels=levels, colors='k', linewidths=0.5, transform=ccrs.PlateCarree())
        ax.contourf(LON1, LAT1, (np.abs(t) > 2).astype(float), levels=[0.5, 1.5], colors='none', hatches=['..'], transform=ccrs.PlateCarree())
        ax.plot(LON, Z['MT_T'][c], '-', color='m', linewidth=3, transform=ccrs.PlateCarree())
        ax.plot(LON, Z['MT_A'], '--', color='m', linewidth=2, transform=ccrs.PlateCarree())
        map_axes(ax)
        ax.set_title(f'({"abcdefgh"[row * 4 + c]}) Cluster {c + 1}: {name}\n({NAMES[c]})', fontsize=18, fontweight='bold')
    cax = inset_axes(ax, width='4%', height='100%', loc='lower left', bbox_to_anchor=(1.03, 0, 1, 1), bbox_transform=ax.transAxes, borderpad=0)
    cb = fig.colorbar(filled, cax=cax, orientation='vertical', ticks=levels)
    cb.ax.tick_params(labelsize=14)
    cb.set_label(f'{name} anomaly ({unit})', fontsize=16)
fig.subplots_adjust(wspace=0.14, hspace=0.2)
save(fig, 'FigureS9.png', dpi=300, tight=False)
