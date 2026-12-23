# -*- coding: utf-8 -*-
# Figure R4 of the response letter (same picture as Figure 7)
# picture: ../Figures/FigureR4.png
"""
Long-term changes in TC genesis and track density: observed, related to the WNPSH, related to the WPG, and WNPSH + WPG
  smoothing: Gaussian kernel density estimate with bandwidths from Silverman's rule, as Figures 1 and 8d
  lower right corners: pattern correlation (PCC) with the observed change
Input : compare/Revision_Figure7_changes.npz (Figure7_density_changes.py)
Output: ../Figures/FigureR4.png
"""

import os

import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import matplotlib.colors as mcolors
from scipy.stats import gaussian_kde


# ==================== settings and functions (copied from the shared modules) ====================


FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
custom_bwr = mcolors.LinearSegmentedColormap.from_list(
    'custom_bwr', [(0, 'blue'), (0.48, 'white'), (0.52, 'white'), (1, 'red')])


def save(fig, name, dpi=600, tight=True, **kw):
    if tight:
        fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(FIG + name, dpi=dpi, **({'bbox_inches': 'tight'} | kw))
    plt.close(fig)
    print('saved', FIG + name, flush=True)


LON1, LAT1 = np.meshgrid(np.arange(100.5, 180.0), np.arange(0.5, 50.0))     # centres of the boxes


# ==================== figure ====================


COLUMNS = ['Observed', 'WNPSH (type frequency)', 'WPG', 'WNPSH + WPG']
TRACK_CMAP = LinearSegmentedColormap.from_list('wb', [(0, 'blue'), (0.4, 'white'), (0.6, 'white'), (1, 'red')])


def map_axes(ax, left=True, size=13):
    ax.set_extent([100, 180, 0, 50], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='50m', linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5)
    ax.set_xticks(np.arange(100, 181, 20), crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(0, 51, 10), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=size)
    if not left:
        ax.set_yticklabels([])


def kde_difference(f, lon, lat):
    """weighted Gaussian KDE of the positive part minus the one of the negative part of a gridded field;
    each KDE is multiplied by the sum of its part, so the values stay changes in density"""
    def part(mask):
        w = np.abs(f[mask])
        k = gaussian_kde(np.vstack([lon[mask], lat[mask]]), bw_method='silverman', weights=w)
        return k(np.vstack([lon.ravel(), lat.ravel()])).reshape(f.shape) * w.sum()
    return part(f > 0) - part(f < 0)


def pcc_label(change, observed):
    """pattern correlation with the observed change"""
    return f'PCC {np.corrcoef(change.ravel(), observed.ravel())[0, 1]:.2f}'


Z = np.load('/Dellwork4/cwuchiu/AGU_revision/compare/Revision_Figure7_changes.npz')
fig = plt.figure(figsize=(27, 9.6))
gs = fig.add_gridspec(2, 4, left=0.04, right=0.93, top=0.93, bottom=0.05, hspace=0.16, wspace=0.13)
for row, (key, name, vmax, cmap) in enumerate((('genesis', 'Genesis density', 2.0, custom_bwr), ('track', 'Track density', 0.8, TRACK_CMAP))):
    levels, axs = np.linspace(-vmax, vmax, 11), []
    change = [kde_difference(f, LON1, LAT1) for f in Z[key]]                 # over 45 years
    for col in range(4):
        ax = fig.add_subplot(gs[row, col], projection=ccrs.PlateCarree())
        axs.append(ax)
        map_axes(ax, col == 0)
        z = change[col] * 1e4 / 4.5
        shading = ax.pcolormesh(LON1, LAT1, z, cmap=cmap, alpha=0.7, transform=ccrs.PlateCarree(),
                                norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax))
        ax.contour(LON1, LAT1, z, levels=levels, colors='black', linewidths=0.4, transform=ccrs.PlateCarree())
        ax.set_title(f'({"abcdefgh"[4 * row + col]}) {name}: {COLUMNS[col]}', fontsize=15, fontweight='bold')
        if col:
            ax.text(0.98, 0.03, pcc_label(change[col], change[0]), transform=ax.transAxes, ha='right', va='bottom', fontsize=12,
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.85))
    cb = fig.colorbar(shading, ax=axs, orientation='vertical', fraction=0.012, pad=0.01, ticks=levels, extend='both')
    cb.ax.tick_params(labelsize=12)
    cb.set_label(f'{name}\n(10$^{{-4}}$ decade$^{{-1}}$)', fontsize=13)
save(fig, 'FigureR4.png', dpi=300, tight=False)
