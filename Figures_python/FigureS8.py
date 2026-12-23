# -*- coding: utf-8 -*-
# Figure S8 of the supporting information (same picture as Figure R18)
# copied from AGU-response-final-261213/figures_python/figures/FigureR18.py; picture: ../Figures/FigureS8.png
"""
Figure S8: DGPI factors of each WNPSH type at the TC times
  (a) contribution to ln(DGPI + 1) over the ocean of 0-30N with 95% ranges, (b) pattern correlation with the genesis density anomaly,
  (c)-(d) omega500 and du500/dy contributions, Cluster 4 minus Cluster 1, with the difference of the genesis density (contours)
Input: data/A1_WNPSH_types.npz
"""

import os

import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from matplotlib.colors import TwoSlopeNorm
from scipy.ndimage import gaussian_filter
from global_land_mask import globe
import matplotlib.colors as mcolors


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
TITLE_SIZE, LABEL_SIZE, TICK_SIZE, LEGEND_SIZE = 20, 18, 16, 15
custom_bwr = mcolors.LinearSegmentedColormap.from_list(
    'custom_bwr', [(0, 'blue'), (0.48, 'white'), (0.52, 'white'), (1, 'red')])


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


LON1, LAT1 = np.meshgrid(np.arange(100.0, 180.0), np.arange(0.0, 50.0))     # west and south edge of the boxes


# ==================== figure ====================


plt.rcParams['hatch.color'] = 'gray'                    # colour of the significance dots

LABEL = {0: 'VWS', 1: r'$\eta_{850}$', 2: r'$\omega_{500}$', 3: r'$\partial u_{500}/\partial y$', 4: 'Total'}
COLOR = {0: 'dimgray', 1: 'firebrick', 2: 'royalblue', 3: 'darkgreen', 4: 'navy'}
CLUSTER = np.arange(1, 5)
TICKS = [f'Cluster {k}\n({n})' for k, n in zip(CLUSTER, ['south', 'central,\nhigh WNPSHI', 'central,\nlow WNPSHI', 'north'])]
LA, LO = np.meshgrid(np.arange(0.5, 50), np.arange(100.5, 180), indexing='ij')
OCEAN = ~globe.is_land(LA, LO)
REGION = OCEAN & (LA <= 30)


def bar_panel(ax, title, ylabel, ylim, ncol):
    ax.axhline(0, color='k', linewidth=1)
    ax.set_xticks(CLUSTER)
    ax.set_xticklabels(TICKS)
    ax.set_ylim(ylim)
    style_axis(ax, title, None, ylabel)
    ax.legend(fontsize=13, loc='upper right', ncol=ncol, columnspacing=0.9, handlelength=1.2)
    ax.tick_params(axis='x', labelsize=13)


def pcc(a, b):
    """pattern correlation over the ocean of 0-30N after 2-degree smoothing"""
    return np.corrcoef(gaussian_filter(a, 2)[REGION], gaussian_filter(b, 2)[REGION])[0, 1]


Z = np.load(DATA + 'A1_WNPSH_types.npz')
mean, ci, contrib, gen, gen_all = Z['BM'], Z['BCI'], Z['CON'], Z['GEN'], Z['GALL']
fig = plt.figure(figsize=(18, 10.5))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.5], hspace=0.3, wspace=0.22)
ax = fig.add_subplot(gs[0, 0])
for j in range(5):
    ax.bar(CLUSTER + (j - 2) * 0.16, mean[:, j], 0.16, color=COLOR[j], label=LABEL[j],
           yerr=[mean[:, j] - ci[0, :, j], ci[1, :, j] - mean[:, j]], capsize=4, ecolor='k', error_kw=dict(linewidth=1.5))
lim = 1.25 * max(np.abs(ci).max(), 0.05)
bar_panel(ax, '(a) DGPI factor contributions', 'Contribution to ln(DGPI + 1)', (-lim, lim), 5)

ax = fig.add_subplot(gs[0, 1])
for i, j in enumerate((4, 2, 3, 0, 1)):
    r = [pcc(np.nan_to_num(np.where(OCEAN, contrib[c, j].reshape(50, 80), 0)), gen[c] - gen_all) for c in range(4)]
    ax.bar(CLUSTER + (i - 2) * 0.16, r, 0.16, color=COLOR[j], label='All four factors' if j == 4 else LABEL[j] + ' only')
bar_panel(ax, '(b) DGPI vs genesis density anomaly', 'Pattern correlation', (-0.4, 1.0), 3)

gen_diff = gaussian_filter(gen[3] - gen[0], 2)
for k, j in enumerate((2, 3)):
    diff = (contrib[3, j] - contrib[0, j]).reshape(50, 80)
    ax = fig.add_subplot(gs[1, k], projection=ccrs.PlateCarree())
    map_format(ax, extent=(100, 180, 0, 30))
    shading = ax.pcolormesh(LON1, LAT1, np.where(OCEAN, diff, np.nan), cmap=custom_bwr, norm=TwoSlopeNorm(vmin=-0.45, vcenter=0, vmax=0.45),
                            transform=ccrs.PlateCarree(), alpha=0.7)
    dots = (np.abs(diff) > 2 * Z['DSTD'][k].reshape(50, 80)) & OCEAN
    ax.contourf(LO[0], LA[:, 0], dots.astype(float), levels=[0.5, 1.5], colors='none', hatches=['...'], transform=ccrs.PlateCarree())
    ax.contour(LO, LA, gen_diff, levels=[-0.002, -0.001, -0.0005, 0.0005, 0.001, 0.002], colors='black', linewidths=1.2, transform=ccrs.PlateCarree())
    ax.set_title(f'({"cd"[k]}) {LABEL[j]} contribution: Cluster 4 − Cluster 1', fontsize=14, fontweight='bold')
    cb = fig.colorbar(shading, ax=ax, orientation='vertical', shrink=0.62, pad=0.03)
    cb.set_label('Δ ln(DGPI + 1)', fontsize=14, fontweight='bold')
    cb.ax.tick_params(labelsize=12)
save(fig, 'FigureS8.png', dpi=300, tight=False)
