#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[revision] 用原始程式的季風槽演算法，算 1979–2024 年 6–11 月每個小時的季風槽軸線 (2026-12-07)

演算法：/Dellwork5/cwuchiu/SH/TC_time_MG.py 最後一段（多核心版）的 get_monsoon_trough_center_out，原樣複製，
        預設 search_lat_max = 45、max_jump = 10.0。Figure9.py 讀的 /Dellwork4/cwuchiu/TC_time_MT_noET_34kt.nc 就是這一版的結果
        （TC_time_MT_noET_34kt.py 內的預設是 40、6.0，和該檔的軸線範圍不一致；本程式第 2 部分對全部 TC 時間核對）
資料：/Dellwork5/cwuchiu/SH/UV_hourly_850.nc 的 U（逐時、0–50°N、100–180°E、0.25°；與 UV_TC_noET_34kt/ 的 850 hPa u 相同）
  hourly   每個小時的 u850 → 軸線緯度（各經度）
  daily    日平均 u850 → 軸線
  monthly  月平均 u850 → 軸線
輸出：compare/Revision_MT_original_hourly.nc、.txt
用法：REV_NPROC=24 taskset -c 0-23 python Revision_MT_original_hourly.py
"""
import os
import sys
import time
import warnings
import datetime as dt
import multiprocessing as mp

os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np  # noqa: E402
import netCDF4 as nc  # noqa: E402

sys.path.insert(0, '/Dellwork4/cwuchiu/AGU_revision/review')
import review_base as ru  # noqa: E402
import compare_configs as cc  # noqa: E402

OUT = cc.OUT
U850_FILE = '/Dellwork5/cwuchiu/SH/UV_hourly_850.nc'
MT_TC_FILE = '/Dellwork4/cwuchiu/TC_time_MT_noET_34kt.nc'
YEARS, NY = ru.YEARS, ru.NY
LAT, LON = ru.LAT, ru.LON
NPROC = min(int(os.environ.get('REV_NPROC', '24')), 32)
STARTS, LENGTHS = ru.hourly_month_starts()
NH, NDAY, NMON = int(LENGTHS.sum()), int(LENGTHS.sum()) // 24, len(STARTS)
lines = []


def out(s=''):
    print(s, flush=True)
    lines.append(s)


# ==========================================
# 季風槽演算法函數（TC_time_MG.py 多核心版，原樣複製）
# ==========================================
def get_monsoon_trough_center_out(u_850, lats, lons,
                                  anchor_lon_range=(110, 150),
                                  search_lat_max=45,
                                  max_jump=10.0):
    n_lon = len(lons)
    mt_lats = np.full(n_lon, np.nan)

    if np.ma.is_masked(u_850):
        u_850 = u_850.filled(np.nan)
    u_850 = np.array(u_850)

    if lats[0] > lats[-1]:
        process_lats = lats[::-1]
        process_u = u_850[::-1, :]
    else:
        process_lats = lats
        process_u = u_850

    lat_indices = np.where(process_lats <= search_lat_max)[0]
    if len(lat_indices) < 2:
        return mt_lats

    subset_lats = process_lats[lat_indices]
    subset_u = process_u[lat_indices, :]

    def get_candidates(lon_idx):
        col_u = subset_u[:, lon_idx]
        if np.isnan(col_u).all():
            return np.array([])

        with np.errstate(invalid='ignore'):
            valid_mask = ~np.isnan(col_u)
            if np.sum(valid_mask) < 2:
                return np.array([])
            crossings = np.where((col_u[:-1] > 0) & (col_u[1:] < 0))[0]

        cands = []
        for idx in crossings:
            u1, u2 = col_u[idx], col_u[idx+1]
            y1, y2 = subset_lats[idx], subset_lats[idx+1]
            if abs(u2 - u1) < 1e-5:
                zero_lat = y1
            else:
                zero_lat = y1 + (0 - u1) / (u2 - u1) * (y2 - y1)
            cands.append(zero_lat)
        return np.array(cands)

    anchor_indices = np.where((lons >= anchor_lon_range[0]) & (lons <= anchor_lon_range[1]))[0]
    if len(anchor_indices) == 0:
        return mt_lats

    best_anchor_lon_idx = -1
    best_anchor_lat = np.nan
    min_diff_climo = 999

    for idx in anchor_indices:
        cands = get_candidates(idx)
        if len(cands) == 0:
            continue

        diffs = np.abs(cands - 15.0)
        local_min_idx = np.argmin(diffs)
        candidate_lat = cands[local_min_idx]
        if candidate_lat < 5 or candidate_lat > 35:
            continue

        if diffs[local_min_idx] < min_diff_climo:
            min_diff_climo = diffs[local_min_idx]
            best_anchor_lat = candidate_lat
            best_anchor_lon_idx = idx

    if np.isnan(best_anchor_lat):
        return mt_lats

    mt_lats[best_anchor_lon_idx] = best_anchor_lat

    # 向東追蹤
    prev_lat = best_anchor_lat
    for i in range(best_anchor_lon_idx + 1, n_lon):
        cands = get_candidates(i)
        if len(cands) == 0: break
        dists = np.abs(cands - prev_lat)
        min_dist_idx = np.argmin(dists)
        if dists[min_dist_idx] > max_jump: break
        mt_lats[i] = cands[min_dist_idx]
        prev_lat = mt_lats[i]

    # 向西追蹤
    prev_lat = best_anchor_lat
    for i in range(best_anchor_lon_idx - 1, -1, -1):
        if lons[i] < 100: break
        cands = get_candidates(i)
        if len(cands) == 0: break
        dists = np.abs(cands - prev_lat)
        min_dist_idx = np.argmin(dists)
        if dists[min_dist_idx] > max_jump: break
        mt_lats[i] = cands[min_dist_idx]
        prev_lat = mt_lats[i]

    return mt_lats


# ============================================================================= 1. 逐時、日平均、月平均風場的軸線
def month_worker(im):
    s, n = int(STARTS[im]), int(LENGTHS[im])
    hr = np.full((n, len(LON)), np.nan, dtype=np.float32)
    dy = np.full((n // 24, len(LON)), np.nan, dtype=np.float32)
    usum = np.zeros((len(LAT), len(LON)), dtype=np.float64)
    with nc.Dataset(U850_FILE) as d:
        v = d.variables['U']
        for k in range(n // 24):
            u = np.ma.filled(v[s + 24 * k:s + 24 * (k + 1)].astype(np.float64), np.nan)
            for h in range(24):
                hr[24 * k + h] = get_monsoon_trough_center_out(u[h], LAT, LON)
            um = u.mean(axis=0)
            dy[k] = get_monsoon_trough_center_out(um, LAT, LON)
            usum += um
    mo = get_monsoon_trough_center_out(usum / (n // 24), LAT, LON).astype(np.float32)
    return im, hr, dy, mo


def nanmean_rows(a):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a, axis=1)


def east_end(a):
    ok = np.isfinite(a)
    e = np.where(ok, LON[None, :], -np.inf).max(axis=1)
    return np.where(np.isfinite(e), e, np.nan)


if __name__ == '__main__':
    t0 = time.time()
    with nc.Dataset(U850_FILE) as d:
        assert d.variables['U'].shape == (NH, len(LAT), len(LON))
    HR = np.full((NH, len(LON)), np.nan, dtype=np.float32)
    DY = np.full((NDAY, len(LON)), np.nan, dtype=np.float32)
    MO = np.full((NMON, len(LON)), np.nan, dtype=np.float32)
    with mp.Pool(NPROC) as pool:
        for i, (im, hr, dy, mo) in enumerate(pool.imap_unordered(month_worker, range(NMON), chunksize=1)):
            s, n = int(STARTS[im]), int(LENGTHS[im])
            HR[s:s + n], DY[s // 24:(s + n) // 24], MO[im] = hr, dy, mo
            if (i + 1) % 46 == 0:
                print(f'  {i + 1}/{NMON} months, {time.time() - t0:.0f} s', flush=True)

    out('=' * 150)
    out('Monsoon-trough (MT) axis with the original algorithm (get_monsoon_trough_center_out, search_lat_max = 45, max_jump = 10.0), '
        'every hour of Jun–Nov 1979–2024')
    out('=' * 150)
    out(f'u850: {U850_FILE}; {NH} hours, {NDAY} days, {NMON} months; {NPROC} processes, {time.time() - t0:.0f} s')
    for name, a in (('hourly u850', HR), ('daily-mean u850', DY), ('monthly-mean u850', MO)):
        m, e = nanmean_rows(a), east_end(a)
        nlon = np.isfinite(a).sum(axis=1)
        out(f'   {name:<18} times with an axis {100 * np.isfinite(m).mean():6.2f}%; longitude-mean latitude: mean {np.nanmean(m):6.2f}, '
            f'std {np.nanstd(m):5.2f}; axis length (longitudes with a value × 0.25°): mean {0.25 * nlon.mean():5.1f}°, '
            f'east end mean {np.nanmean(e):6.1f}°E')
    out('   fraction of hours with an axis value, by longitude:')
    fr = np.isfinite(HR).mean(axis=0)
    out('      ' + '  '.join(f'{LON[j]:.0f}°E {100 * fr[j]:.0f}%' for j in range(0, len(LON), 40)))

    # ========================================================================= 2. 與原檔 (TC 時間) 核對
    out('-' * 150)
    out(f'check against {MT_TC_FILE} (the file read by Figure9.py) at all TC times')
    with nc.Dataset(ru.TC_TIME_FILE) as d:
        tt = np.array(d.variables['time']).astype(np.int64)
    with nc.Dataset(MT_TC_FILE) as d:
        la = np.ma.filled(d.variables['mt_lat'][:].astype(np.float64), np.nan)
        le = np.ma.filled(d.variables['mt_east_lon'][:].astype(np.float64), np.nan)
    y, mth, day, hh = tt // 1000000, tt // 10000 % 100, tt // 100 % 100, tt % 100
    hidx = np.array([(int(a) - 1979) * 4392 + (dt.date(int(a), int(b), int(c)) - dt.date(int(a), 6, 1)).days * 24 + int(e)
                     for a, b, c, e in zip(y, mth, day, hh)])
    mine = HR[hidx].astype(np.float64)
    same_nan = (np.isnan(mine) == np.isnan(la)).all(axis=1)
    both = np.isfinite(mine) & np.isfinite(la)
    dmax = np.abs(np.where(both, mine - la, 0.0)).max(axis=1)
    out(f'   TC times {len(tt)}; same set of longitudes with a value: {int(same_nan.sum())} ({100 * same_nan.mean():.2f}%); '
        f'max |difference| where both have a value: {dmax.max():.2e}°; times with |difference| > 1e-3°: {int((dmax > 1e-3).sum())}')
    m1, m2 = nanmean_rows(mine), nanmean_rows(la)
    out(f'   longitude-mean latitude (Figure9.py reduction): this file {np.nanmean(m1):.4f}, original file {np.nanmean(m2):.4f}; '
        f'max |difference| {np.nanmax(np.abs(m1 - m2)):.2e}°; east end max |difference| {np.nanmax(np.abs(east_end(mine) - le)):.2e}°')
    out('=' * 150)

    # ========================================================================= 3. 輸出
    fn = OUT + 'Revision_MT_original_hourly.nc'
    if os.path.exists(fn):
        os.remove(fn)
    with nc.Dataset(fn, 'w') as d:
        d.createDimension('time', NH)
        d.createDimension('day', NDAY)
        d.createDimension('month', NMON)
        d.createDimension('lon', len(LON))
        d.createVariable('lon', 'f4', ('lon',))[:] = LON
        for name, dim, a, ln in (('mt_lat_hourly', 'time', HR, 'MT axis latitude from hourly u850'),
                                 ('mt_lat_daily_field', 'day', DY, 'MT axis latitude from daily-mean u850'),
                                 ('mt_lat_monthly_field', 'month', MO, 'MT axis latitude from monthly-mean u850')):
            v = d.createVariable(name, 'f4', (dim, 'lon'), zlib=True, complevel=4)
            v.long_name, v.units = ln, 'degrees_north'
            v[:] = a
            v = d.createVariable(name.replace('mt_lat', 'mt_mean'), 'f4', (dim,))
            v.long_name = ln + ', mean over the longitudes with a value (np.nanmean, as in Figure9.py)'
            v[:] = nanmean_rows(a)
            v = d.createVariable(name.replace('mt_lat', 'mt_east'), 'f4', (dim,))
            v.long_name = ln.replace('axis latitude', 'east end longitude')
            v[:] = east_end(a)
        d.description = ('MT axis (u850 = 0, westerly to the south and easterly to the north), original tracking algorithm '
                         '(anchor 110-150E nearest 15N, search_lat_max = 45, max_jump = 10.0); Jun-Nov 1979-2024, time = 4392 hours per year')
    with open(OUT + 'Revision_MT_original_hourly.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('saved', fn, f'{time.time() - t0:.0f} s')
