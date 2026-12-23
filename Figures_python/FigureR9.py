#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Figure R9 of the response letter
# copied from AGU_revision/final_figures_pvalue/FigureN42_FigureR11_hourly.py; picture: ../Figures/FigureR9.png
"""
Figure R9: 25% and 75% occurrence-frequency contours of the monthly WNPSH from the hourly fields (2026-12-18)
  Same layout and definitions as final_figures/FigureN26_monthly_extent_frequency_25_75.py (Figure R11), but the
  occurrence frequency comes from the hourly Z500 (Tvbar_hourly.nc, z/9.8, 100°E–180°, 0–50°N), as in
  FigureN41_FigureR8_hourly.py (Figure R8): each hour is 1 where the field is above its threshold, otherwise 0, and the
  hours of each calendar month (all 46 years) are averaged into an occurrence frequency.
  Layout: 5 rows x 2 maps: one definition per row, 25% on the left and 75% on the right.
  Definitions: see FigureN41_FigureR8_hourly.py (ERA5, Tv, eddy, present, eddy_jja).
  Data: compare/Revision_R8_hourly_frequency.npz (written by FigureN41_FigureR8_hourly.py)
  The log lists, per definition and month, the area inside the 25%, 50% and 75% contours, the months with no grid
    point at 75%, and the southern edge.
  Output: ../Figures/FigureR9.png, output/FigureR9.txt
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import cartopy.crs as ccrs  # noqa: E402
import cartopy.feature as cfeature  # noqa: E402
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lib'))
import review_base as ru  # noqa: E402

REV = '/Dellwork4/cwuchiu/AGU_revision/'
FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output') + '/'   # text log
NAME = 'FigureR9'
NPZ = REV + 'compare/Revision_R8_hourly_frequency.npz'
MON = ['Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov']
C_MON = ['royalblue', 'darkgreen', 'crimson', 'darkorange', 'purple', 'dimgray']
TITLE_SIZE, TICK_SIZE, LEGEND_SIZE = 14, 12, 13
PCTS = (25, 50, 75)
SHOWN = (25, 75)
PLOT = ['ERA5', 'Tv', 'eddy', 'present', 'eddy_jja']
TITLE = {'ERA5': 'ERA5', 'Tv': '$T_v$ adjusted', 'eddy': 'Eddy', 'present': 'Present eddy', 'eddy_jja': 'JJA eddy'}

z = np.load(NPZ, allow_pickle=True)
defs = [str(s) for s in z['defs']]
LAT, LON = np.asarray(z['lat']), np.asarray(z['lon'])
assert np.allclose(LAT, ru.LAT) and np.allclose(LON, ru.LON)
AREA = np.asarray(ru.AREA, float)                                           # grid-cell area (km²), half cells on the edges
freq = z['counts_cal'] / np.asarray(z['hours_cal'])[:, None, None, None]    # (month, def, lat, lon)
S20 = LAT < 20 - 1e-6
COLS = np.where(LON >= 120 - 1e-6)[0]

log_lines = []


def out(s=''):
    print(s, flush=True)
    log_lines.append(s)


def region_stats(reg):
    """area (10^6 km²), southern edge (median over 120–180°E, °N) and share of the area south of 20°N"""
    a = (reg * AREA).sum()
    south = [LAT[np.where(reg[:, i])[0].max()] for i in COLS if reg[:, i].any()]   # LAT runs north → south
    return a / 1e6, (float(np.median(south)) if south else np.nan), ((reg[S20] * AREA[S20]).sum() / a if a > 0 else np.nan)


# ==================== 1. figure: 5 rows x 2 maps (one definition per row, 25% left and 75% right) ====================
MAP_W, MAP_H = 3.10, 3.10 * 50 / 80                                         # size of one map (inch)
LEFT, GAP, RIGHT = 0.62, 0.70, 0.22                                         # left margin, gap between the columns, right margin
TOP, TITLE_H, TICK_H = 0.66, 0.28, 0.28                                     # legend and column titles; map title; longitude labels
ROW_H = TITLE_H + MAP_H + TICK_H
FIG_W, FIG_H = LEFT + 2 * MAP_W + GAP + RIGHT, TOP + 5 * ROW_H
fig = plt.figure(figsize=(FIG_W, FIG_H))
for jp, p in enumerate(SHOWN):
    fig.text((LEFT + jp * (MAP_W + GAP) + MAP_W / 2) / FIG_W, 1 - 0.50 / FIG_H, f'Occurrence frequency ≥ {p}%',
             ha='center', va='center', fontsize=TITLE_SIZE, fontweight='bold')
LETTERS = 'abcdefghij'
empty = []
for r, key in enumerate(PLOT):
    k = defs.index(key)
    for jp, p in enumerate(SHOWN):
        ax = fig.add_axes([(LEFT + jp * (MAP_W + GAP)) / FIG_W, 1 - (TOP + r * ROW_H + TITLE_H + MAP_H) / FIG_H,
                           MAP_W / FIG_W, MAP_H / FIG_H], projection=ccrs.PlateCarree(central_longitude=180))
        ax.set_extent([100, 180, 0, 50], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, facecolor='0.92', zorder=0)
        ax.coastlines(resolution='50m', linewidth=0.5, color='k')
        ax.set_xticks(np.arange(100, 181, 20), crs=ccrs.PlateCarree())
        ax.set_yticks(np.arange(0, 51, 10), crs=ccrs.PlateCarree())
        ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
        ax.yaxis.set_major_formatter(LatitudeFormatter())
        ax.tick_params(labelsize=TICK_SIZE)
        for m in range(6):
            if freq[m, k].max() >= p / 100:
                ax.contour(LON, LAT, freq[m, k], levels=[p / 100], colors=[C_MON[m]], linewidths=1.7,
                           transform=ccrs.PlateCarree())
            else:
                empty.append(f'{key} {p}% {MON[m]}')
        ax.set_title(f'({LETTERS[2 * r + jp]}) {TITLE[key]}', fontsize=TITLE_SIZE, pad=4)
handles = [plt.Line2D([], [], color=C_MON[m], linewidth=2.0, label=MON[m]) for m in range(6)]
fig.legend(handles=handles, loc='center', bbox_to_anchor=(0.5, 1 - 0.17 / FIG_H), ncol=6, fontsize=LEGEND_SIZE,
           frameon=False, columnspacing=1.3, handlelength=1.9)
png = FIG_DIR + NAME + '.png'
os.makedirs(FIG_DIR, exist_ok=True)
fig.savefig(png, dpi=600, bbox_inches='tight')
plt.close(fig)
out(f'saved {png}')

# ==================== 2. numbers for the text ====================
out('months with no grid point at the level (no contour drawn): ' + (', '.join(empty) if empty else 'none'))
out('maximum hourly occurrence frequency in the domain (%), by month')
for key in PLOT:
    k = defs.index(key)
    out(f'{key:<10}' + ''.join(f'{MON[m]:>6}{freq[m, k].max() * 100:5.1f}' for m in range(6)))
out('region with hourly occurrence frequency ≥ 25% / 50% / 75%: area (10^6 km2) | southern edge (median over '
    '120–180°E, °N) | share south of 20°N')
for key in PLOT:
    k = defs.index(key)
    for m in range(6):
        s = [region_stats(freq[m, k] >= p / 100) for p in PCTS]
        out(f'{key:<10}{MON[m]:<4}' + '  area ' + '/'.join(f'{v[0]:5.2f}' for v in s)
            + '  south ' + '/'.join(f'{v[1]:4.1f}' for v in s) + '  s20 ' + '/'.join(f'{v[2] * 100:3.0f}%' for v in s))
os.makedirs(OUT_DIR, exist_ok=True)
open(OUT_DIR + NAME + '.txt', 'w', encoding='utf-8').write('\n'.join(log_lines) + '\n')
