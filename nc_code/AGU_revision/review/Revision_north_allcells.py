#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[revision] 北緣改用「所有 >= 門檻格點中最北的格點」（論文原定義，包含與主區塊不相連的區塊）(2026-12-06)

做法
  逐時 Z500（Tvbar_hourly.nc 的 hgt500，z/9.8）先算每個小時、每個緯度在 100–180°E 的最大值 rowmax(t, φ)。
  所有版本都是「Z500 扣掉一個空間均勻的數 sub(t)，再取門檻 thr」，所以
      北緣(t) = max{ φ : rowmax(t, φ) − sub(t) >= thr }（沒有任何格點達到門檻時為 NaN）
  讀一次逐時資料就能得到所有版本、所有門檻的北緣；逐時 → 月平均 → 6–11 月年平均。
版本（compare_configs.py）：ERA5、paper、paper_w、adj2004、adj1992、adj1979、W&W-type eddy、He-type eddy、
  Tropical-relative；門檻 = 各版本的門檻 + (−20, −10, 0, +10, +20) gpm（Tv 調整版本即 5860–5900 gpm）。
統計：趨勢用 OLS + 殘差 lag-1 自相關的有效自由度（trend_eff）；晚期 (2002–2024) − 早期 (1979–2001) 用 Welch t 檢定。
核對：5880 的逐時北緣與 calc_hourly_WNPSH.py 輸出的 north_hourly（所有 >= 5880 格點）比較。
[第二版] (2026-12-06)：g0 = 9.8（rowmax 存 z/9.8 的原始值，float32）、門檻 >=、加入 paper_w、adj1992；
  eddy 版本與 Tv 調整版本用同一套門檻寫法；主區塊北緣（第 2、3 節）取自 Revision_threshold_sensitivity.nc 與
  Revision_hourly_configs.npz（皆為第二版）。

用法：REV_NPROC=16 python Revision_north_allcells.py [--recompute]
輸出：AGU_revision/compare/Revision_north_allcells.npz、Revision_north_allcells.txt、cache_z500_rowmax_hourly_raw.npy
"""
import os
import sys
import warnings

os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np  # noqa: E402
import netCDF4 as nc  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, '/Dellwork4/cwuchiu/AGU_revision/review')
import review_base as ru  # noqa: E402
import compare_configs as cc  # noqa: E402

N_WORKERS = min(int(os.environ.get('REV_NPROC', '16')), 32)
REV = cc.REV
OUT = cc.OUT
ROWMAX = OUT + 'cache_z500_rowmax_hourly_raw.npy'          # z/9.8 的原始值（float32）
NPZ = OUT + 'Revision_north_allcells.npz'
TXT = OUT + 'Revision_north_allcells.txt'
SHAI = 'SHAI_km2_HGT_Lon_Lat_1979_2024_monthly_hourly_'
DTHR = np.array([-20.0, -10.0, 0.0, 10.0, 20.0])
I0 = int(np.where(DTHR == 0.0)[0][0])
CFG = cc.CFG
OFF, THR, INFO, DESC = cc.build()
BASE_THR = np.array([THR[c] for c in CFG])
STARTS, LENGTHS = ru.hourly_month_starts()
NT = int(LENGTHS.sum())
LAT = np.asarray(ru.LAT, dtype=float)
assert np.all(np.diff(LAT) < 0), 'LAT must run north → south'
YEARS = ru.YEARS
LATE = ru.is_late(YEARS)

lines = []


def out(s=''):
    print(s, flush=True)
    lines.append(s)


def rowmax_worker(i):
    s, n = int(STARTS[i]), int(LENGTHS[i])
    with nc.Dataset(ru.TV_FILE) as d:
        z = np.asarray(d.variables['hgt500'][s:s + n], dtype=np.float32)
    return i, z.max(axis=2)


def north_hourly(sub_monthly, thr):
    sub = np.repeat(np.asarray(sub_monthly, dtype=np.float64), LENGTHS)
    ok = (RM - sub[:, None]) >= thr
    return np.where(ok.any(axis=1), LAT[ok.argmax(axis=1)], np.nan)


def monthly_mean(x):
    o = np.full(ru.NM, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for i in range(ru.NM):
            seg = x[STARTS[i]:STARTS[i] + LENGTHS[i]]
            o[i] = np.nanmean(seg) if np.isfinite(seg).any() else np.nan
    return o


def trend(y):
    s, _, p, ci = ru.trend_eff(YEARS, y)
    return s * 10, ci * 10, p


def ftr(y):
    s, ci, p = trend(y)
    return f'{s:+.2f}±{ci:.2f} (p={p:.3f}){"*" if p < 0.05 else " "}'


def early_late(y):
    return np.nanmean(y[LATE]) - np.nanmean(y[~LATE]), stats.ttest_ind(y[LATE], y[~LATE], equal_var=False).pvalue


if __name__ == '__main__':
    if os.path.exists(ROWMAX) and '--recompute' not in sys.argv:
        RM32 = np.load(ROWMAX)
        print('loaded', ROWMAX, RM32.shape, RM32.dtype, flush=True)
    else:
        RM32 = np.full((NT, len(LAT)), np.nan, dtype=np.float32)
        with Pool(N_WORKERS) as pool:
            for k, (i, rm) in enumerate(pool.imap_unordered(rowmax_worker, range(ru.NM), chunksize=1)):
                RM32[STARTS[i]:STARTS[i] + LENGTHS[i]] = rm
                if (k + 1) % 23 == 0:
                    print(f'rowmax: {k + 1}/{ru.NM} months', flush=True)
        assert np.isfinite(RM32).all()
        np.save(ROWMAX, RM32)
    assert RM32.shape == (NT, len(LAT)), RM32.shape
    RM = RM32.astype(np.float64) * ru.HGT_SCALE

    # ---------- 各版本、各門檻的北緣 ----------
    NM_ = np.full((len(CFG), len(DTHR), ru.NM), np.nan)
    H0 = np.full((len(CFG), NT), np.nan, dtype=np.float32)
    for ic, c in enumerate(CFG):
        for it, dt in enumerate(DTHR):
            h = north_hourly(OFF[c], BASE_THR[ic] + dt)
            NM_[ic, it] = monthly_mean(h)
            if it == I0:
                H0[ic] = h
    NY_ = np.moveaxis(ru.yearly_mean(np.moveaxis(NM_, -1, 0)), 0, -1)     # (cfg, thr, 46)

    out('=' * 118)
    out('North edge = northernmost grid cell at or above the threshold anywhere in 100–180°E, 0–50°N '
        '(all cells, paper definition); g0 = 9.8')
    out('hourly → monthly mean → Jun–Nov mean; trend per decade ± 95% CI, effective-dof p; * p < 0.05')
    out('=' * 118)

    # ---------- 核對 ----------
    out('Check against calc_hourly_WNPSH.py north_hourly (all >= 5880 cells):')
    REF = {'ERA5': REV + 'adj2004/' + SHAI + 'ERA5.nc'}
    REF.update({c: REV + c + '/' + SHAI + 'adjust_mean_2004.nc' for c in cc.TV_CASES})
    for c, fn in REF.items():
        ic = CFG.index(c)
        with nc.Dataset(fn) as d:
            ref_h = np.asarray(d.variables['north_hourly'][:], dtype=float)
            ref_m = np.asarray(d.variables['north_monthly'][:], dtype=float)
        a, b = H0[ic].astype(float), ref_h
        both = np.isfinite(a) & np.isfinite(b)
        out(f'  {c:<8} hours differing: {np.mean(np.abs(a[both] - b[both]) > 1e-6) * 100:.4f}% '
            f'(NaN mismatch {np.sum(np.isfinite(a) != np.isfinite(b))}); monthly max |diff| = '
            f'{np.nanmax(np.abs(NM_[ic, I0] - ref_m)):.4f}°')

    # ---------- 趨勢 ----------
    out('')
    out('1. Trend of the north edge, by threshold (threshold = version threshold + offset in gpm; '
        'Tv versions: 5860–5900)')
    out(f"{'version':<19}" + ''.join(f'{dt:>+26.0f}' for dt in DTHR))
    for ic, c in enumerate(CFG):
        out(f'{c:<19}' + ''.join(f'{ftr(NY_[ic, it]):>26}' for it in range(len(DTHR))))
    out('   mean latitude (base threshold): ' + ', '.join(f'{c} {np.nanmean(NY_[ic, I0]):.2f}°N'
                                                         for ic, c in enumerate(CFG)))

    # 與主區塊北緣比較
    out('')
    out('2. All cells vs main component: trend per decade (main component from Revision_threshold_sensitivity.nc)')
    th_file = OUT + 'Revision_threshold_sensitivity.nc'
    if os.path.exists(th_file):
        with nc.Dataset(th_file) as d:
            th_modes = d.modes.split(',')
            th_metrics = d.metrics.split(',')
            th_thr = np.asarray(d.variables['threshold'][:], float)
            th_main = np.asarray(d.variables['monthly'][:], float)
        jn = th_metrics.index('north')
        for it, dt in enumerate(DTHR):
            jt = int(np.argmin(np.abs(th_thr - (5880.0 + dt))))
            row = []
            for c in th_modes:
                main_y = ru.yearly_mean(th_main[:, th_modes.index(c), jt, jn])
                row.append(f'{c} all {trend(NY_[CFG.index(c), it])[0]:+.2f} / main {trend(main_y)[0]:+.2f}')
            out(f'  {5880 + dt:.0f}: ' + ';  '.join(row))
    else:
        out('  (Revision_threshold_sensitivity.nc not found)')

    out('')
    out('3. Eddy versions (monthly zonal-mean background): north edge, all cells vs main component '
        '(main component from Revision_hourly_configs.npz)')
    hc_file = OUT + 'Revision_hourly_configs.npz'
    if os.path.exists(hc_file):
        with np.load(hc_file) as z:
            hc_cfg, hc_keys, hc_S = list(z['cfg']), list(z['keys']), z['S']
        for c in cc.CFG_EDDY:
            main_y = ru.yearly_mean(hc_S[:, hc_cfg.index(c), hc_keys.index('north')])
            out(f'  {c:<20} all cells {ftr(NY_[CFG.index(c), I0]):<26} main component {ftr(main_y)}')
    for c in cc.CFG_EDDY:
        r_ = [np.corrcoef(NY_[CFG.index(c), I0], NY_[CFG.index(a), I0])[0, 1] for a in cc.ADJ]
        out(f'  r(yearly) {c} vs ' + ' / '.join(cc.ADJ) + ' (all cells): ' + ' / '.join(f'{x:.2f}' for x in r_))

    # 早晚期
    out('')
    out('4. Late (2002–2024) − early (1979–2001) mean north edge, base threshold (Welch t-test p)')
    for ic, c in enumerate(CFG):
        dl, p = early_late(NY_[ic, I0])
        out(f'  {c:<20} {dl:+.2f}° (p={p:.2g}){"*" if p < 0.05 else ""}')
    out('=' * 118)

    np.savez(NPZ, cfg=np.array(CFG), dthr=DTHR, base_thr=BASE_THR, years=YEARS,
             north_monthly=NM_, north_yearly=NY_, north_hourly_base=H0, offsets=np.stack([OFF[c] for c in CFG]),
             note='North edge = northernmost cell with Z500 - offset >= threshold (all cells), 100-180E, 0-50N; '
                  'Z500 = z/9.8; threshold = base_thr + dthr; hourly -> monthly mean (Jun-Nov 1979-2024); '
                  'eddy versions use the monthly zonal-mean background')
    with open(TXT, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('saved', NPZ, TXT)
