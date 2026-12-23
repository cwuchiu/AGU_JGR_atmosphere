#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Figure R8 of the response letter
# copied from AGU_revision/final_figures_pvalue/FigureN41_FigureR8_hourly.py; picture: ../Figures/FigureR8.png
"""
Figure R8: monthly WNPSH extent and area from the hourly fields (2026-12-18)
  Same layout and definitions as final_figures/FigureN26_monthly_extent_frequency.py (Figure R8), but every
  quantity comes from the hourly Z500 (Tvbar_hourly.nc, z/9.8, 100°E–180°, 0–50°N):
    map  : each hour is 1 where the field is above its threshold, otherwise 0; the hours of each calendar month
           (all 46 years) are averaged into an occurrence frequency, and the map shows its 50% contour
    area : area above the threshold of each hour, averaged over the hours of each month;
           bars = mean of the 46 yearly values, error bars = ± 1 s.d.
  Definitions (subtracted value uniform in space):
    ERA5     : Z500 ≥ 5880 gpm
    Tv       : Z500 − c(t) ≥ 5880 gpm, c(t) = Tv adjustment of each month (Tv79_deg6, compare/Revision_main_checks.npz)
    eddy     : Z500 − [Z500]0–40°N ≥ 0, background = Jun–Nov mean of each year (He_0_yr)
    present  : Z500 − [Z500]0–40°N ≥ 0, background = zonal mean of the same hour
               (compare/Revision_eddy_same_time_background.npz)
    eddy_jja : Z500 − [Z500]0–40°N ≥ 0, background = Jun–Aug mean of each year (He_0_jja)
    present_50 (saved only, for Figure R13): as present, but over 0–50°N
  Checks: the monthly areas are compared with the stored monthly means of the hourly indices.
  Output: ../Figures/FigureR8.png, output/FigureR8.txt;
          compare/Revision_R8_hourly_frequency.npz (hour counts by calendar month, monthly areas)
  Usage: REV_NPROC=16 python -I FigureN41_FigureR8_hourly.py
"""
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np  # noqa: E402
import netCDF4 as nc  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import cartopy.crs as ccrs  # noqa: E402
import cartopy.feature as cfeature  # noqa: E402
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter  # noqa: E402
from multiprocessing import Pool  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lib'))
import review_base as ru  # noqa: E402

REV = '/Dellwork4/cwuchiu/AGU_revision/'
CMP = REV + 'compare/'
FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output') + '/'   # text log
NAME = 'FigureR8'
NPZ = CMP + 'Revision_R8_hourly_frequency.npz'
N_PROC = min(int(os.environ.get('REV_NPROC', '16')), 32)
YEARS, NY, NM = ru.YEARS, ru.NY, ru.NM
LAT, LON = ru.LAT, ru.LON                      # 50 → 0°N, 100–180°E, 0.25°
STARTS, LENGTHS = ru.hourly_month_starts()
MON = ['Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov']
C_MON = ['royalblue', 'darkgreen', 'crimson', 'darkorange', 'purple', 'dimgray']
TITLE_SIZE, LABEL_SIZE, TICK_SIZE, LEGEND_SIZE = 20, 18, 16, 17
DEFS = ['ERA5', 'Tv', 'eddy', 'present', 'eddy_jja', 'present_50']
PLOT = DEFS[:5]
SHORT = {'eddy': r'Eddy: $Z_{500}$ − [$Z_{500}$]$_{0–40°N,\,\mathrm{Jun–Nov}}$ ≥ 0', 'ERA5': 'ERA5: $Z_{500}$ ≥ 5880 gpm',
         'Tv': r'$T_v$ adjusted: $Z_{500,\,\mathrm{adjust}}$ ≥ 5880 gpm',
         'present': r'Present eddy: $Z_{500}$ − [$Z_{500}$]$_{0–40°N,\,\mathrm{same\;hour}}$ ≥ 0',
         'eddy_jja': r'JJA eddy: $Z_{500}$ − [$Z_{500}$]$_{0–40°N,\,\mathrm{Jun–Aug}}$ ≥ 0'}

AREA = np.asarray(ru.AREA, float)              # grid-cell area (km²), (lat, lon); half cells on the domain edges
ROWA = AREA[:, 160]                            # area of a full-width cell at each latitude
COLW = (AREA[100] / AREA[100, 160]).astype(np.float32)   # relative width of each longitude (0.5 on the edges)
assert np.allclose(AREA, ROWA[:, None] * COLW[None, :])
S20 = LAT < 20 - 1e-6

# ==================== 1. thresholds: Z500 ≥ T, T = one value per month or per hour ====================
q = np.load(CMP + 'Revision_main_checks.npz', allow_pickle=True)
q_names = [str(n) for n in q['names']]
q_metrics = [str(m) for m in q['metrics']]
p = np.load(CMP + 'Revision_eddy_same_time_background.npz', allow_pickle=True)
p_bands = [str(b) for b in p['bands']]
p_metrics = [str(m) for m in p['metrics']]


def q_level(n):
    j = q_names.index(n)
    return np.asarray(q['off'][j], float) + float(q['thr'][j])


T_MONTH = {'ERA5': np.full(NM, 5880.0), 'Tv': q_level('Tv79_deg6'), 'eddy': q_level('He_0_yr'),
           'eddy_jja': q_level('He_0_jja')}
T_HOUR = {'present': np.asarray(p['background_hourly'][p_bands.index('0-40N')], float),
          'present_50': np.asarray(p['background_hourly'][p_bands.index('0-50N')], float)}
assert T_HOUR['present'].size == LENGTHS.sum()


def worker(idx):
    """one month: hour counts above the threshold (def, lat, lon), mean area and mean area south of 20°N (def)"""
    i0, n = int(STARTS[idx]), int(LENGTHS[idx])
    with nc.Dataset(ru.TV_FILE) as d:
        raw = np.asarray(d.variables['hgt500'][i0:i0 + n], dtype=np.float32) * np.float32(ru.HGT_SCALE)
    counts = np.empty((len(DEFS), len(LAT), len(LON)), np.int32)
    area, a20 = np.empty(len(DEFS)), np.empty(len(DEFS))
    for k, key in enumerate(DEFS):
        if key in T_MONTH:
            inside = raw >= np.float32(T_MONTH[key][idx])
        else:
            inside = raw >= T_HOUR[key][i0:i0 + n].astype(np.float32)[:, None, None]
        counts[k] = inside.sum(axis=0)
        rows = inside.astype(np.float32) @ COLW                              # cells above the threshold (hour, lat)
        area[k] = (rows @ ROWA).mean()
        a20[k] = (rows[:, S20] @ ROWA[S20]).mean()
        del inside
    return idx, counts, area, a20


if __name__ == '__main__':
    log_lines = []

    def out(s=''):
        print(s, flush=True)
        log_lines.append(s)

    if os.path.exists(NPZ) and '--recompute' not in sys.argv:
        z = np.load(NPZ, allow_pickle=True)
        assert [str(s) for s in z['defs']] == DEFS
        counts_cal, area, area20 = z['counts_cal'], z['area_monthly'], z['area_s20_monthly']
    else:
        counts_cal = np.zeros((6, len(DEFS), len(LAT), len(LON)), np.int64)
        area = np.full((NM, len(DEFS)), np.nan)
        area20 = np.full((NM, len(DEFS)), np.nan)
        with Pool(N_PROC) as pool:
            for k, (idx, c_, a_, s_) in enumerate(pool.imap_unordered(worker, range(NM), chunksize=1)):
                counts_cal[idx % 6] += c_
                area[idx], area20[idx] = a_, s_
                if (k + 1) % 46 == 0:
                    print(f'hourly fields: {k + 1}/{NM} months', flush=True)
        np.savez(NPZ, defs=np.array(DEFS), counts_cal=counts_cal,
                 hours_cal=np.array([LENGTHS[m::6].sum() for m in range(6)]), area_monthly=area,
                 area_s20_monthly=area20, lat=LAT, lon=LON, years=YEARS,
                 note='hourly Z500 (Tvbar_hourly.nc) above the threshold of each definition; counts_cal (Jun..Nov, def, '
                      'lat, lon): number of hours over 1979-2024; area_monthly (276, def): monthly mean of the hourly '
                      'area (km2); area_s20_monthly: the same south of 20N')
    hours_cal = np.array([LENGTHS[m::6].sum() for m in range(6)])

    # checks against the stored monthly means of the hourly indices
    ref = {'ERA5': q['monthly'][:, q_names.index('ERA5'), q_metrics.index('area_all')],
           'Tv': q['monthly'][:, q_names.index('Tv79_deg6'), q_metrics.index('area_all')],
           'eddy': q['monthly'][:, q_names.index('He_0_yr'), q_metrics.index('area_all')],
           'eddy_jja': q['monthly'][:, q_names.index('He_0_jja'), q_metrics.index('area_all')],
           'present': p['monthly'][:, p_bands.index('0-40N'), p_metrics.index('area_all')],
           'present_50': p['monthly'][:, p_bands.index('0-50N'), p_metrics.index('area_all')]}
    for k, key in enumerate(DEFS):
        r = np.asarray(ref[key], float)
        r = r * (1e6 if np.nanmax(r) < 1e3 else 1.0)
        out(f'check {key:<10} monthly area vs stored hourly index: max |diff| / mean = '
            f'{np.nanmax(np.abs(area[:, k] - r)) / np.nanmean(r):.1e}')

    # ==================== 2. figure: 3 rows x 2 definitions, each = 50% contour + area by month ====================
    freq = counts_cal / hours_cal[:, None, None, None]
    a_yr = area.reshape(NY, 6, len(DEFS)) / 1e6                              # 10^6 km²
    a_mean, a_std = a_yr.mean(axis=0), a_yr.std(axis=0, ddof=1)
    fig = plt.figure(figsize=(27.7, 18.0))
    gs = fig.add_gridspec(3, 4, width_ratios=[1.6, 0.85, 1.6, 0.85], wspace=0.22, hspace=0.34)
    LETTERS = 'abcdefghij'
    for n, key in enumerate(PLOT):
        k = DEFS.index(key)
        r, c = divmod(n, 2)
        ax = fig.add_subplot(gs[r, 2 * c], projection=ccrs.PlateCarree(central_longitude=180))
        ax.set_extent([100, 180, 0, 50], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, facecolor='0.92', zorder=0)
        ax.coastlines(resolution='50m', linewidth=0.7, color='k')
        ax.set_xticks(np.arange(100, 181, 20), crs=ccrs.PlateCarree())
        ax.set_yticks(np.arange(0, 51, 10), crs=ccrs.PlateCarree())
        ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
        ax.yaxis.set_major_formatter(LatitudeFormatter())
        ax.tick_params(labelsize=TICK_SIZE)
        for m in range(6):
            ax.contour(LON, LAT, freq[m, k], levels=[0.5], colors=[C_MON[m]], linewidths=2.6,
                       transform=ccrs.PlateCarree())
        handles = [plt.Line2D([], [], color=C_MON[m], linewidth=2.6, label=MON[m]) for m in range(6)]
        ax.legend(handles=handles, fontsize=LEGEND_SIZE, loc='upper left', ncol=6, columnspacing=0.5,
                  handlelength=1.3, handletextpad=0.4)
        ax.set_title(f'({LETTERS[2 * n]}) {SHORT[key]}\n100°E–180°, hourly occurrence frequency ≥ 50%',
                     fontsize=TITLE_SIZE)

        ax = fig.add_subplot(gs[r, 2 * c + 1])
        x = np.arange(6)
        ymax = (a_mean[:, k] + a_std[:, k]).max() * 1.4
        ax.bar(x, a_mean[:, k], yerr=a_std[:, k], color=C_MON, edgecolor='k', linewidth=0.8, capsize=5, alpha=0.85)
        ax.errorbar([np.nan], [np.nan], yerr=[np.nan], fmt='none', ecolor='k', capsize=5,
                    label='mean ± 1 s.d.')                                   # legend handle for the error bars
        for xi, v, e in zip(x, a_mean[:, k], a_mean[:, k] + a_std[:, k]):
            ax.text(xi, e + 0.012 * ymax, f'{v:.1f}', ha='center', va='bottom', fontsize=13)
        ax.set_xticks(x)
        ax.set_xticklabels(MON)
        ax.set_ylim(0, ymax)
        ax.set_ylabel('Total area (10$^6$ km$^2$)', fontsize=LABEL_SIZE)
        ax.tick_params(labelsize=TICK_SIZE)
        ax.grid(axis='y', linestyle=':', alpha=0.6)
        ax.legend(fontsize=LEGEND_SIZE, loc='upper right', handlelength=1.2, handletextpad=0.5, borderaxespad=0.3)
        ax.set_title(f'({LETTERS[2 * n + 1]}) Area by month\n100°E–180°, hourly fields', fontsize=TITLE_SIZE)
    png = FIG_DIR + NAME + '.png'
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(png, dpi=600, bbox_inches='tight')
    plt.close(fig)
    out(f'saved {png}')

    # ==================== 3. numbers for the text ====================
    out('Area by month from the hourly fields (10^6 km2): mean ± 1 s.d. of the 46 yearly values')
    out(f'{"":<11}' + ''.join(f'{m:>14}' for m in MON) + f'{"Jun-Nov":>10}')
    for k, key in enumerate(DEFS):
        out(f'{key:<11}' + ''.join(f'{v:8.2f}±{e:5.2f}' for v, e in zip(a_mean[:, k], a_std[:, k]))
            + f'{a_mean[:, k].mean():10.2f}')
    out('ratio to ERA5 (by month | Jun–Nov mean)')
    for k, key in enumerate(DEFS[1:], start=1):
        out(f'{key:<11}' + ''.join(f'{v:14.2f}' for v in a_mean[:, k] / a_mean[:, 0])
            + f'{a_mean[:, k].mean() / a_mean[:, 0].mean():10.2f}')
    out('share of the hourly area south of 20°N (by month | Jun–Nov)')
    for k, key in enumerate(DEFS):
        s = area20[:, k].reshape(NY, 6).sum(axis=0) / area[:, k].reshape(NY, 6).sum(axis=0)
        out(f'{key:<11}' + ''.join(f'{v * 100:13.0f}%' for v in s)
            + f'{area20[:, k].sum() / area[:, k].sum() * 100:9.0f}%')
    out('region with hourly occurrence frequency ≥ 50%: area (10^6 km2), southern edge (median over 120–180°E, °N), '
        'share south of 20°N')
    ix = np.where(LON >= 120 - 1e-6)[0]
    for k, key in enumerate(DEFS):
        cells = []
        for m in range(6):
            reg = freq[m, k] >= 0.5
            a = (reg * AREA).sum() / 1e6
            south = [LAT[np.where(reg[:, i])[0].max()] for i in ix if reg[:, i].any()]   # LAT runs north → south
            se = float(np.median(south)) if south else np.nan
            sh = (reg[S20] * AREA[S20]).sum() / 1e6 / a if a > 0 else np.nan
            cells.append(f'  {MON[m]} {a:5.2f} {se:4.1f}°N {sh * 100:3.0f}%')
        out(f'{key:<11}' + ''.join(cells))
    os.makedirs(OUT_DIR, exist_ok=True)
    open(OUT_DIR + NAME + '.txt', 'w', encoding='utf-8').write('\n'.join(log_lines) + '\n')
