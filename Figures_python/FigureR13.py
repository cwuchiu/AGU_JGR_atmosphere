#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Figure R13 of the response letter
# copied from AGU_revision/final_figures_pvalue/FigureN43_FigureR13_hourly.py; picture: ../Figures/FigureR13.png
"""
Figure R13: present eddy with a 0–50°N background, from the hourly fields (2026-12-18)
  Same layout as review/Revision_eddy_present_0_50N.py (Figure R13), but every quantity comes from the hourly Z500
  (Tvbar_hourly.nc, z/9.8, 100°E–180°, 0–50°N), as in FigureN41_FigureR8_hourly.py (Figure R8 g–h):
    WNPSH  : Z500 − [Z500] ≥ 0, [Z500] = cos-weighted mean over 0–50°N and all longitudes at the same hour
    (a) 50% contour of the hourly occurrence frequency of each calendar month (46 years)
    (b) area above the threshold of each hour, averaged over the hours of each month; bars = mean of the 46 yearly
        values, error bars = ± 1 s.d.
  The y range of (b) is that of Figure R8 (h) (present eddy, 0–40°N), so that the two figures can be compared directly;
  the text file lists both backgrounds.
  Data: compare/Revision_R8_hourly_frequency.npz (written by FigureN41_FigureR8_hourly.py)
  Output: ../Figures/FigureR13.png, output/FigureR13.txt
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
NAME = 'FigureR13'
NPZ = REV + 'compare/Revision_R8_hourly_frequency.npz'
NY = len(ru.YEARS)
MON = ['Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov']
C_MON = ['royalblue', 'darkgreen', 'crimson', 'darkorange', 'purple', 'dimgray']
TITLE_SIZE, LABEL_SIZE, TICK_SIZE, LEGEND_SIZE = 20, 18, 16, 17

z = np.load(NPZ, allow_pickle=True)
defs = [str(s) for s in z['defs']]
LAT, LON = np.asarray(z['lat']), np.asarray(z['lon'])
assert np.allclose(LAT, ru.LAT) and np.allclose(LON, ru.LON)
AREA = np.asarray(ru.AREA, float)                                           # grid-cell area (km²), half cells on the edges
freq = z['counts_cal'] / np.asarray(z['hours_cal'])[:, None, None, None]    # (month, def, lat, lon)
a_yr = np.asarray(z['area_monthly']).reshape(NY, 6, len(defs)) / 1e6       # 10^6 km², (year, month, def)
a_mean, a_std = a_yr.mean(axis=0), a_yr.std(axis=0, ddof=1)
k50, k40 = defs.index('present_50'), defs.index('present')
ymax_r8h = (a_mean[:, k40] + a_std[:, k40]).max() * 1.4                     # y range of Figure R8 (h)
ymax = max(ymax_r8h, (a_mean[:, k50] + a_std[:, k50]).max() * 1.15)

log_lines = []


def out(s=''):
    print(s, flush=True)
    log_lines.append(s)


# ==================== 1. figure ====================
fig = plt.figure(figsize=(13.9, 5.2))
gs = fig.add_gridspec(1, 2, width_ratios=[1.6, 0.85], wspace=0.22)

# (a) map: 50% contour of each month
ax_map = fig.add_subplot(gs[0], projection=ccrs.PlateCarree(central_longitude=180))
ax_map.set_extent([100, 180, 0, 50], crs=ccrs.PlateCarree())
ax_map.add_feature(cfeature.LAND, facecolor='0.92', zorder=0)
ax_map.coastlines(resolution='50m', linewidth=0.7, color='k')
ax_map.set_xticks(np.arange(100, 181, 20), crs=ccrs.PlateCarree())
ax_map.set_yticks(np.arange(0, 51, 10), crs=ccrs.PlateCarree())
ax_map.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
ax_map.yaxis.set_major_formatter(LatitudeFormatter())
ax_map.tick_params(labelsize=TICK_SIZE)
for m in range(6):
    ax_map.contour(LON, LAT, freq[m, k50], levels=[0.5], colors=[C_MON[m]], linewidths=2.6, transform=ccrs.PlateCarree())
handles = [plt.Line2D([], [], color=C_MON[m], linewidth=2.6, label=MON[m]) for m in range(6)]
ax_map.legend(handles=handles, fontsize=LEGEND_SIZE, loc='upper left', ncol=6, columnspacing=0.5, handlelength=1.3,
              handletextpad=0.4)
ax_map.set_title('(a) ' + r'Present eddy: $Z_{500}$ − [$Z_{500}$]$_{0–50°N,\,\mathrm{same\;hour}}$ ≥ 0' +
                 '\n100°E–180°, hourly occurrence frequency ≥ 50%', fontsize=TITLE_SIZE)

# (b) area by month
ax_bar = fig.add_subplot(gs[1])
x = np.arange(6)
ax_bar.bar(x, a_mean[:, k50], yerr=a_std[:, k50], color=C_MON, edgecolor='k', linewidth=0.8, capsize=5, alpha=0.85)
ax_bar.errorbar([np.nan], [np.nan], yerr=[np.nan], fmt='none', ecolor='k', capsize=5,
                label='mean ± 1 s.d.')                                      # legend handle for the error bars
for xi, v, e in zip(x, a_mean[:, k50], a_mean[:, k50] + a_std[:, k50]):
    ax_bar.text(xi, e + 0.012 * ymax, f'{v:.1f}', ha='center', va='bottom', fontsize=13)
ax_bar.set_xticks(x)
ax_bar.set_xticklabels(MON)
ax_bar.set_ylim(0, ymax)
ax_bar.set_ylabel('Total area (10$^6$ km$^2$)', fontsize=LABEL_SIZE)
ax_bar.tick_params(labelsize=TICK_SIZE)
ax_bar.grid(axis='y', linestyle=':', alpha=0.6)
ax_bar.legend(fontsize=LEGEND_SIZE, loc='upper left', handlelength=1.2, handletextpad=0.5, borderaxespad=0.3)
ax_bar.set_title('(b) Area by month\n100°E–180°, hourly fields', fontsize=TITLE_SIZE)
fig.canvas.draw()                                                           # the map has a fixed aspect ratio: (b) takes its height
p_map, p_bar = ax_map.get_position(), ax_bar.get_position()
ax_bar.set_position([p_bar.x0, p_map.y0, p_bar.width, p_map.height])
png = FIG_DIR + NAME + '.png'
os.makedirs(FIG_DIR, exist_ok=True)
fig.savefig(png, dpi=600, bbox_inches='tight')
plt.close(fig)
out(f'saved {png}')

# ==================== 2. numbers for the text ====================
domain = AREA.sum() / 1e6
out(f'y range of (b): 0–{ymax:.2f} (Figure R8 h: 0–{ymax_r8h:.2f})')
out(f'Area by month from the hourly fields, 100°E–180° (10^6 km2; whole domain 0–50°N: {domain:.1f}): '
    'mean ± 1 s.d. of the 46 yearly values')
out(f'{"":<22}' + ''.join(f'{m:>14}' for m in MON) + f'{"Jun–Nov":>10}')
for lab, k in (('0-50N', k50), ('0-40N', k40)):
    out(f'{lab:<22}' + ''.join(f'{v:8.2f}±{e:5.2f}' for v, e in zip(a_mean[:, k], a_std[:, k])) + f'{a_mean[:, k].mean():10.2f}')
out(f'{"0-50N / whole domain":<22}' + ''.join(f'{v * 100:13.0f}%' for v in a_mean[:, k50] / domain)
    + f'{a_mean[:, k50].mean() / domain * 100:9.0f}%')
out('Region with hourly occurrence frequency ≥ 50%: area (10^6 km2) and southern edge (°N, median over 120–180°E)')
cols = np.where(LON >= 120 - 1e-6)[0]
for lab, k in (('0-50N', k50), ('0-40N', k40)):
    cells = []
    for m in range(6):
        reg = freq[m, k] >= 0.5
        south = [LAT[np.where(reg[:, i])[0].max()] for i in cols if reg[:, i].any()]   # LAT runs north → south
        cells.append(f' {MON[m]} {(reg * AREA).sum() / 1e6:5.2f} {float(np.median(south)) if south else np.nan:5.1f} |')
    out(f'{lab:<8}' + ''.join(cells))
trop = LAT <= 20 + 1e-6
out('Part of the WNP tropics (100°E–180°, 0–20°N) with hourly occurrence frequency ≥ 50% (%)')
for lab, k in (('0-50N', k50), ('0-40N', k40)):
    out(f'{lab:<22}' + ''.join(f'{((freq[m, k][trop] >= 0.5) * AREA[trop]).sum() / AREA[trop].sum() * 100:14.0f}'
                                for m in range(6)))
os.makedirs(OUT_DIR, exist_ok=True)
open(OUT_DIR + NAME + '.txt', 'w', encoding='utf-8').write('\n'.join(log_lines) + '\n')
