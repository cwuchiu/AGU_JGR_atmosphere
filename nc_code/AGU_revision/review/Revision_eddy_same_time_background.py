#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Revision_eddy_same_time_background: eddy geopotential height, zonal mean of the same time as the background (2026-12-13)
  WNPSH : Z500 − [Z500] ≥ 0, [Z500] = cos-weighted mean over all longitudes and 0–40°N or 0–50°N, taken at the same time:
          monthly-mean fields use the zonal mean of the same month, hourly fields the zonal mean of the same hour
          (Figure R5 uses one background per year, the Jun–Nov or the Jun–Aug mean of 0–40°N)
  (a), (c) 50% contour of the occurrence frequency of each month (inside: WNPSH in at least 23 of the 46 years), every
           year's monthly-mean field counted as 1 where it reaches the threshold and 0 elsewhere
  (b), (d) area of each year's monthly-mean field, mean ± 1 s.d. over the 46 years; diamonds = area from the hourly fields
           (monthly mean of the hourly area, then the 46-year mean)
  The deseasonalized eddy of Figure R5 (g)–(h) is the monthly definition with another threshold:
    Z500 − [Z500]′ ≥ 5880  ⇔  Z500 − [Z500] ≥ 5880 − (1979–2024 mean of [Z500] in that calendar month) − r,
    r = Jun–Nov 1979 mean of the deseasonalized [Z500]; the text file lists these thresholds and checks the identity
  Trends: linear regression of the Jun–Nov means, 95% confidence interval and p value with n − 2 degrees of freedom
  Data: ERA5 monthly Z500 and hourly z500 (0–50°N, all longitudes), g0 = 9.8; the hourly indices use the functions of
        review_base.py and Revision_offset_sensitivity.py; the other definitions: compare/Revision_main_checks.npz
  Output: compare/Revision_eddy_same_time_background.png, .txt, .npz (monthly means of the hourly indices, hourly background)
  Usage: REV_NPROC=24 python Revision_eddy_same_time_background.py
"""
import glob
import os
import sys
import warnings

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
from scipy import stats  # noqa: E402

sys.path.insert(0, '/Dellwork4/cwuchiu/AGU_revision/review')
import review_base as ru  # noqa: E402
import Revision_offset_sensitivity as ros  # noqa: E402

REV = '/Dellwork4/cwuchiu/AGU_revision/'
CHECKS = REV + 'compare/Revision_main_checks.npz'
OUT_DIR = REV + 'compare/'
NAME = 'Revision_eddy_same_time_background'
Z_HOURLY_DIR = '/Dellwork4/cwuchiu/AGU_review/ERA5_hourly_z500/'
Z_JJAS_FILE = '/Dellwork5/cwuchiu/SH/Monthly_1979-2024_pre.nc'
Z_ON_FILE = '/Dellwork4/cwuchiu/AGU_review/ERA5_monthly/Monthly_z_1979-2024_ON.nc'
N_PROC = min(int(os.environ.get('REV_NPROC', '24')), 32)
G0 = 9.8
R_EARTH_KM = 6371.0
YEARS = np.arange(1979, 2025)
NY = len(YEARS)
NM = NY * 6
MON = ['Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov']
C_MON = ['royalblue', 'darkgreen', 'crimson', 'darkorange', 'purple', 'dimgray']
TITLE_SIZE, LABEL_SIZE, TICK_SIZE, LEGEND_SIZE = 20, 18, 16, 17
N_MIN = int(np.ceil(0.5 * NY))              # 23 of 46 years = occurrence frequency 0.5
LEVEL = (N_MIN - 0.5) / NY                  # contour between 22 and 23 years: it encloses frequency ≥ 0.5
LON1, LON2 = 100.0, 180.0
BANDS = {'0-40N': (40.0, '0–40°N'), '0-50N': (50.0, '0–50°N')}


def read_monthly_z500(lat_n=50.0, lat_s=0.0):
    """ERA5 monthly Z500 (gpm), Jun–Nov 1979–2024 (276 months); returns z (276, nlat, 1440), lat (north → south), lon (0–359.75)"""
    out = lat_out = lon_out = None
    filled = np.zeros(NM, dtype=bool)
    for path in (Z_JJAS_FILE, Z_ON_FILE):
        with nc.Dataset(path) as d:
            d.set_auto_mask(False)
            lat = np.array(d.variables['latitude'][:])
            lon = np.array(d.variables['longitude'][:])
            jl = np.where((lat <= lat_n + 1e-6) & (lat >= lat_s - 1e-6))[0]
            plev = np.array(d.variables['pressure_level'][:])
            k = int(np.where(np.isclose(plev, 500))[0][0])
            tv = d.variables['valid_time']
            dates = nc.num2date(tv[:], tv.units)
            z = d.variables['z']
            z.set_var_chunk_cache(2 ** 30, 10007, 0.75)                     # keep one block of months in memory
            if out is None:
                out = np.full((NM, len(jl), len(lon)), np.nan, dtype=np.float32)
                lat_out, lon_out = lat[jl], lon
            for it, dt in enumerate(dates):
                if not (6 <= dt.month <= 11 and YEARS[0] <= dt.year <= YEARS[-1]):
                    continue
                idx = (dt.year - YEARS[0]) * 6 + (dt.month - 6)
                out[idx] = np.asarray(z[it, k, jl[0]:jl[-1] + 1, :], dtype=np.float32) / G0
                filled[idx] = True
    if not filled.all():
        raise RuntimeError(f'{(~filled).sum()} months of Z500 are missing')
    return out, lat_out, lon_out


def trend(y):
    """linear trend per decade, half width of the 95% confidence interval, p value (n − 2)"""
    r = stats.linregress(YEARS, y)
    return r.slope * 10, stats.t.ppf(0.975, NY - 2) * r.stderr * 10, r.pvalue


def region(sub, thr):
    """monthly-mean fields: WNPSH mask (year, month, lat, lon), area (10^6 km²), share of the area south of 20°N by month"""
    m = (zw - np.asarray(sub, float).reshape(NY, 6)[:, :, None, None].astype(np.float32)) >= \
        np.broadcast_to(np.asarray(thr, np.float32), (6,))[None, :, None, None]
    rows = m.sum(axis=3) * cell[None, None, :]                              # area of each latitude row
    return m, rows.sum(axis=2) / 1e6, rows[:, :, lat < 20 - 1e-6].sum(axis=(0, 2)) / rows.sum(axis=(0, 2))


def edges(in50):
    """region with occurrence frequency ≥ 50%: western edge and southern edge (median over 120–180°E)"""
    ix = np.where(lon_w >= 120 - 1e-6)[0]
    s = [lat[np.where(in50[:, i])[0].max()] for i in ix if in50[:, i].any()]      # lat runs north → south
    has = in50.any(axis=0)
    return (float(lon_w[has].min()) if has.any() else np.nan), (float(np.median(s)) if s else np.nan)


def hourly_files():
    """two-year files of hourly z500 (0–50°N, all longitudes, Jun–Nov): {year: path}"""
    f = {}
    for p in sorted(glob.glob(Z_HOURLY_DIR + 'z500_0-50N_JJASON_????-????.nc')):
        y0, y1 = (int(v) for v in os.path.basename(p)[:-3].split('_')[-1].split('-'))
        f.update({y: p for y in range(y0, y1 + 1)})
    if sorted(f) != list(YEARS):
        raise RuntimeError('hourly z500 files are missing')
    return f


def hour_worker(idx):
    """one month of hourly fields with the zonal mean of the same hour as the background:
    monthly means of the indices (band, metric) and the hourly backgrounds (band, hour)"""
    year, month = int(YEARS[idx // 6]), 6 + idx % 6
    with nc.Dataset(FILES[year]) as d:
        d.set_auto_mask(False)
        tv = d.variables['valid_time']
        it = [i for i, t in enumerate(nc.num2date(tv[:], tv.units)) if t.year == year and t.month == month]
        n = len(it)
        assert n == ros.LENGTHS[idx] and it == list(range(it[0], it[0] + n))
        lon_h = np.asarray(d.variables['longitude'][:])
        ix = np.where((lon_h >= LON1 - 1e-6) & (lon_h <= LON2 + 1e-6))[0]
        assert np.allclose(d.variables['latitude'][:], ru.LAT) and np.allclose(lon_h[ix], ru.LON)
        h = np.asarray(d.variables['z'][it[0]:it[0] + n, 0], dtype=np.float32) / np.float32(G0)
    prof = h.mean(axis=2, dtype=np.float64)                                 # zonal mean of each hour and latitude
    raw = h[:, :, ix[0]:ix[-1] + 1].astype(np.float64)
    del h
    maxv, lats = raw.max(axis=1), ru.LAT[raw.argmax(axis=1)].astype(float)
    res, back = np.full((len(BANDS), len(ros.METRICS)), np.nan), np.empty((len(BANDS), n))
    for i, (north, _) in enumerate(BANDS.values()):
        j = ru.LAT <= north + 1e-6
        wj = np.cos(np.deg2rad(ru.LAT[j]))
        back[i] = prof[:, j] @ wj / wj.sum()
        f = raw - back[i][:, None, None]
        acc = np.empty((n, len(ros.METRICS)))
        for t in range(n):
            s = ru.region_stats(f[t], 0.0)
            acc[t, :-2] = [s[ros.STAT_KEY[k]] for k in ros.METRICS[:-2]]
        acc[:, -2] = ros._track(maxv - back[i][:, None], lats, 0.0)         # ridge latitude
        rows = (f >= 0.0).any(axis=2)
        acc[:, -1] = np.where(rows.any(axis=1), ru.LAT[rows.argmax(axis=1)], np.nan)     # northernmost cell
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            res[i] = np.nanmean(acc, axis=0)
        del f
    return idx, res, back


# ==================== 1. data ====================
z, lat, lon = read_monthly_z500()
w = np.cos(np.deg2rad(lat))
sel = (lon >= LON1 - 1e-6) & (lon <= LON2 + 1e-6)
lon_w = lon[sel]
zw = z[:, :, sel].reshape(NY, 6, len(lat), len(lon_w))
cell = (R_EARTH_KM ** 2) * np.deg2rad(abs(lat[1] - lat[0])) * np.deg2rad(lon[1] - lon[0]) * w   # grid-cell area (km²)
domain = cell.sum() * len(lon_w) / 1e6
bg = {}
for b, (north, _) in BANDS.items():
    j = lat <= north + 1e-6
    bg[b] = (z[:, j].mean(axis=2, dtype=np.float64) * w[j]).sum(axis=1) / w[j].sum()      # one value per month (276,)
del z

# hourly fields: every hour minus the zonal mean of that hour
assert ros.METRICS == ['area_all', 'area_main', 'cen_lon', 'cen_lat', 'west', 'lon_all', 'ridge', 'north']
FILES = hourly_files()
H = np.full((NM, len(BANDS), len(ros.METRICS)), np.nan)
bg_h = np.full((len(BANDS), int(np.sum(ros.LENGTHS))), np.nan)
with Pool(N_PROC) as pool:
    for k, (idx, r_, b_) in enumerate(pool.imap_unordered(hour_worker, range(NM), chunksize=1)):
        H[idx] = r_
        bg_h[:, ros.STARTS[idx]:ros.STARTS[idx] + ros.LENGTHS[idx]] = b_
        if (k + 1) % 46 == 0:
            print(f'hourly fields: {k + 1}/{NM} months', flush=True)
assert np.isfinite(bg_h).all()
np.savez(OUT_DIR + NAME + '.npz', bands=np.array(list(BANDS)), background_monthly=np.stack([bg[b] for b in BANDS]),
         background_hourly=bg_h.astype(np.float32), monthly=H, metrics=np.array(ros.METRICS), years=YEARS,
         note='WNPSH = Z500 - [Z500] of the same hour >= 0; monthly (276 Jun-Nov months, band, metric): monthly means of the '
              'hourly indices; background_hourly (band, hour): Jun-Nov hours of 1979-2024')
q = np.load(CHECKS, allow_pickle=True)
names = [str(n) for n in q['names']]
metrics = [str(m) for m in q['metrics']]
assert metrics == list(ros.METRICS)

res = {}
for i, (b, (_, label)) in enumerate(BANDS.items()):
    m, area, s20 = region(bg[b], 0.0)
    count = m.sum(axis=0)
    res[b] = dict(area=area, mean=area.mean(axis=0), sd=area.std(axis=0, ddof=1), freq=count / NY, in50=count >= N_MIN, s20=s20,
                  hourly=np.nanmean(H[:, i, metrics.index('area_all')].reshape(NY, 6), axis=0) * 1e-6)

# ==================== 2. figure ====================
ymax = max(np.maximum(v['mean'] + v['sd'], v['hourly']).max() for v in res.values()) * 1.3
fig = plt.figure(figsize=(13.9, 11.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 0.85], wspace=0.22, hspace=0.30)
for r, (b, v) in enumerate(res.items()):
    ax_map = fig.add_subplot(gs[r, 0], projection=ccrs.PlateCarree(central_longitude=180))
    ax_map.set_extent([LON1, LON2, 0, 50], crs=ccrs.PlateCarree())
    ax_map.add_feature(cfeature.LAND, facecolor='0.92', zorder=0)
    ax_map.coastlines(resolution='50m', linewidth=0.7, color='k')
    ax_map.set_xticks(np.arange(LON1, LON2 + 1, 20), crs=ccrs.PlateCarree())
    ax_map.set_yticks(np.arange(0, 51, 10), crs=ccrs.PlateCarree())
    ax_map.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax_map.yaxis.set_major_formatter(LatitudeFormatter())
    ax_map.tick_params(labelsize=TICK_SIZE)
    for m in range(6):
        ax_map.contour(lon_w, lat, v['freq'][m], levels=[LEVEL], colors=[C_MON[m]], linewidths=2.6,
                       transform=ccrs.PlateCarree())
    handles = [plt.Line2D([], [], color=C_MON[m], linewidth=2.6, label=MON[m]) for m in range(6)]
    ax_map.legend(handles=handles, fontsize=LEGEND_SIZE, loc='upper left', ncol=6, columnspacing=0.5, handlelength=1.3,
                  handletextpad=0.4)
    ax_map.set_title(f'({"ac"[r]}) ' + r'Monthly eddy: $Z_{500}$ − [$Z_{500}$]$_{' + BANDS[b][1] +
                     r',\,\mathrm{same\ month}}$ ≥ 0' + '\n100°E–180°, occurrence frequency ≥ 50%', fontsize=TITLE_SIZE)

    ax_bar = fig.add_subplot(gs[r, 1])
    x = np.arange(6)
    ax_bar.bar(x, v['mean'], yerr=v['sd'], color=C_MON, edgecolor='k', linewidth=0.8, capsize=5, alpha=0.85)
    ax_bar.errorbar([np.nan], [np.nan], yerr=[np.nan], fmt='none', ecolor='k', capsize=5,
                    label='mean ± 1 s.d.')                                  # legend handle for the error bars
    ax_bar.plot(x, v['hourly'], 'D', color='k', markersize=9, markerfacecolor='white', markeredgewidth=2)
    top = np.maximum(v['mean'] + v['sd'], v['hourly'] + 0.03 * ymax)
    for xi, a, e in zip(x, v['mean'], top):
        ax_bar.text(xi, e + 0.012 * ymax, f'{a:.1f}', ha='center', va='bottom', fontsize=13)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(MON)
    ax_bar.set_ylim(0, ymax)
    ax_bar.set_ylabel('Total area (10$^6$ km$^2$)', fontsize=LABEL_SIZE)
    ax_bar.tick_params(labelsize=TICK_SIZE)
    ax_bar.grid(axis='y', linestyle=':', alpha=0.6)
    ax_bar.legend(fontsize=LEGEND_SIZE, loc='upper right', handlelength=1.2, handletextpad=0.5, borderaxespad=0.3)
    ax_bar.set_title(f'({"bd"[r]}) Area by month\n100°E–180°', fontsize=TITLE_SIZE)
    fig.canvas.draw()                                                       # the map has a fixed aspect ratio: the bars take its height
    p_map, p_bar = ax_map.get_position(), ax_bar.get_position()
    ax_bar.set_position([p_bar.x0, p_map.y0, p_bar.width, p_map.height])
fig.savefig(OUT_DIR + NAME + '.png', dpi=300, bbox_inches='tight')
plt.close(fig)

# ==================== 3. numbers ====================
lines = []


def out(s=''):
    print(s, flush=True)
    lines.append(s)


HEAD = f'{"":<30}' + ''.join(f'{m:>8}' for m in MON) + f'{"Jun–Nov":>9}'


def row(label, v, nd=1):
    out(f'{label:<30}' + ''.join(f'{a:8.{nd}f}' for a in v) + f'{np.mean(v):9.{nd}f}')


out(__doc__.strip().split('\n')[0])
for i, b in enumerate(BANDS):
    jb = [str(s) for s in q['bands']].index(b)
    hm = np.array([bg_h[i, s:s + n].mean() for s, n in zip(ros.STARTS, ros.LENGTHS)])
    dev = bg_h[i] - np.repeat(hm, ros.LENGTHS)
    out(f'check {b}: monthly background against the stored band mean, max |diff| {np.max(np.abs(bg[b] - q["band_means"][:, jb])):.1e} gpm; '
        f'against the monthly mean of the hourly background, max |diff| {np.max(np.abs(bg[b] - hm)):.1e} gpm')
    out(f'   hourly background minus its monthly mean: s.d. {dev.std():.2f} gpm, |dev| > 10 gpm in {100 * np.mean(np.abs(dev) > 10):.1f}% of the hours')
out(f'domain 100°E–180°, 0–50°N: {domain:.1f} x 10^6 km2')
out()
out('Threshold of Z500 (= background), 1979–2024 mean by month (gpm)')
out(HEAD)
for b in BANDS:
    row(b, bg[b].reshape(NY, 6).mean(axis=0))
out('Area by month from the monthly-mean fields (10^6 km2)')
out(HEAD)
OTHER = {'ERA5 ≥ 5880': ('ERA5', None), 'Tv adjustment': ('Tv79_deg6', None), 'deseasonal eddy 0-40N': ('ds_0-40N', None),
         'deseasonal eddy 0-50N': ('ds_0-50N', None), 'eddy, Jun–Nov of each year': ('He_0_yr', None),
         'eddy, Jun–Aug of each year': ('He_0_jja', None)}
share = {}
for lab, (n, _) in OTHER.items():
    j = names.index(n)
    _, a, share[lab] = region(q['off'][j], float(q['thr'][j]))
    OTHER[lab] = (n, a)
    row(lab, a.mean(axis=0))
for b, v in res.items():
    row(f'eddy, same month, {b}', v['mean'])
    share[f'eddy, same month, {b}'] = v['s20']
    row(f'    s.d. {b}', v['sd'])
out('Area from hourly fields (10^6 km2)')
for lab, (n, _) in OTHER.items():
    row(lab, np.nanmean(q['monthly'][:, names.index(n), 0].reshape(NY, 6), axis=0) * 1e-6)
row('eddy, same month, 0-40N', np.nanmean(q['monthly'][:, names.index('He_0'), 0].reshape(NY, 6), axis=0) * 1e-6)
for b, v in res.items():
    row(f'eddy, same hour, {b}', v['hourly'])
out('Share of the area south of 20°N, monthly-mean fields (%)')
for lab, s in share.items():
    row(lab, 100 * s, 0)
out('Region with occurrence frequency ≥ 50%: western edge (°E) / southern edge (°N, median over 120–180°E)')
for b, v in res.items():
    out(f'{b:<30}' + ''.join(f'  {m} {a:.1f}/{c:.1f}' for m, (a, c) in zip(MON, (edges(v["in50"][k]) for k in range(6)))))
out()
out('Trends per decade of the Jun–Nov means: background (gpm); area of the monthly-mean fields (10^6 km2)')
for b, v in res.items():
    t, t2 = trend(bg[b].reshape(NY, 6).mean(axis=1)), trend(v['area'].mean(axis=1))
    out(f'{b:<30}{t[0]:+.2f} ± {t[1]:.2f} (p = {t[2]:.1e});  {t2[0]:+.2f} ± {t2[1]:.2f} (p = {t2[2]:.2g})')
out('Trends per decade of the indices from hourly fields (Jun–Nov means)')
LIST = (('area_all', 'area (10^6 km2)', 1e-6), ('west', 'western edge (°)', 1.0), ('ridge', 'ridge latitude (°)', 1.0),
        ('north', 'northern edge (°)', 1.0))
src = {f'eddy, same hour, {b}': H[:, i] for i, b in enumerate(BANDS)}
src['eddy, same month, 0-40N'] = q['monthly'][:, names.index('He_0')]
src.update({lab: q['monthly'][:, names.index(n)] for lab, (n, _) in OTHER.items()})
for lab, M in src.items():
    s = f'{lab:<30}'
    for key, what, fac in LIST:
        t = trend(np.nanmean(M[:, metrics.index(key)].reshape(NY, 6), axis=1) * fac)
        s += f' | {what} {t[0]:+.2f} ± {t[1]:.2f} (p = {t[2]:.2g})'
    out(s)
out()
out('The deseasonalized eddy written with the background of the same month: Z500 − [Z500] ≥ threshold of the month (gpm)')
out(HEAD)
for b in BANDS:
    B = bg[b].reshape(NY, 6)
    an = B - B.mean(axis=0)
    thr = 5880.0 - B.mean(axis=0) - an[0].mean()
    m1, a1, _ = region(bg[b], thr)
    m2, a2, _ = region(q['off'][names.index('ds_' + b)], 5880.0)
    row(b, thr)
    out(f'   identity: cells that differ {int((m1 != m2).sum())} of {m1.size}; largest difference of a monthly area {np.abs(a1 - a2).max():.1e} x 10^6 km2')
with open(OUT_DIR + NAME + '.txt', 'w', encoding='utf-8') as fo:
    fo.write('\n'.join(lines) + '\n')
