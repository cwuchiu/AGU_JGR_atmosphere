# -*- coding: utf-8 -*-
# Figure S7 of the supporting information
# copied from AGU-response-final-261213/figures_python/figures/FigureS5.py; picture: ../Figures/FigureS7.png
"""
Figure S7: TC genesis points and mean 300-850 hPa steering flow at TC times, (a) 1979-2001 and (b) 2002-2024
Input: data/trajectory_model.npz
"""

import os

import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter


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


z = np.load(DATA + 'trajectory_model.npz')
late = z['genesis_late']

fig, axs = plt.subplots(2, 1, figsize=(10, 10), subplot_kw={'projection': ccrs.PlateCarree()})
for ax, title, (u, v), k in zip(axs, ('(a) Early Period', '(b) Late Period'), z['mean_flow'], (~late, late)):
    ax.set_xticks(np.linspace(-180, 180, 37), crs=ccrs.PlateCarree())
    ax.set_yticks(np.linspace(-90, 90, 19), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.set_extent([100, 180, 0, 50], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor='gray')
    ax.tick_params(axis='both', labelsize=14)
    q = ax.quiver(LON[::10], LAT[::10], u[::10, ::10], v[::10, ::10], scale=1.5, scale_units='xy', angles='xy', color='royalblue')
    ax.quiverkey(q, X=0.9, Y=1.03, U=10, label='10 m/s', coordinates='axes', labelpos='E', fontproperties={'size': 14})
    ax.scatter(z['genesis_lon'][k], z['genesis_lat'][k], s=12, c='red', alpha=0.4, transform=ccrs.PlateCarree())
    ax.set_title(title + ': Mean Steering flow & Genesis locations', fontsize=15, fontweight='bold', pad=15)
save(fig, 'FigureS7.png', dpi=300, bbox_inches=None)
