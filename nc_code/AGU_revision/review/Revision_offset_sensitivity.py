#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[revision] 扣除量 c(t) 的敏感度：把所有「Z500 − c(t) >= 固定門檻」的 WNPSH 定義放在同一個框架下比較 (2026-12-06)

  Tv 調整與 eddy 位勢高度都是「每個時間從 Z500 扣掉一個空間均勻的數 c(t)，再取固定門檻」(R1.2)。
  這支程式對一系列 c(t)（每個月一個值）用逐時 Z500（Tvbar_hourly.nc，z/9.8）重算 WNPSH 指標，回答三件事：
    (1) 指標的 1979–2024 趨勢是否主要由 c(t) 的趨勢決定；
    (2) eddy 與 Tv 調整之間的差異來自哪裡（季節循環、基準期、緯圈平均或區域平均、只扣熱力項或扣全部、是否平滑）；
    (3) Tv 調整本身的三組敏感度：多項式階數、區域平均的範圍、最後兩年 (2023–2024)。

  c(t) 的清單（去季節循環 = 扣掉各月份 1979–2024 的平均；ref79 = 再扣掉 1979 年 6–11 月的平均，與 adj1979 的基準相同）
    A. 既有版本（compare_configs.py）：ERA5、paper、adj2004、adj1992、adj1979、W&W-type eddy、He-type eddy、
       Tropical-relative（在這裡重算，並與 Revision_hourly_configs.npz 核對）
    B. eddy → Tv 的階梯
         eddy_ds            [Z500] 0–40°N 全緯圈平均的距平，ref79
         eddy_ds_refmean    同上，但基準 = 全期平均（與 W&W-type eddy 只差在有沒有季節循環）
         eddy_ds_fit13      eddy_ds 再用 13 階多項式平滑（與 adj1979 相同的平滑方式）
         trop_ds            [Z500] 20°S–20°N 的距平，ref79
         thick_zonal        [Z500 − Z1000] 0–40°N 全緯圈平均的距平（緯圈平均的熱力項），ref79
         thick_zonal_fit13  同上，13 階平滑
         Z500_regional      Z500 在 100–180°E、0–50°N 區域平均的距平（區域平均的「eddy」），ref79
         Tv_raw             20.3 × 區域平均 Tv 距平（沒有平滑的 Tv 調整），ref79
    C. 階數：1979 起、面積加權、ref79，1、2、3、4、5、6、8、10、16、20、25 階（13 階 = adj1979）；
       另有 adj1992 改用 BIC 選的階數、adj2004 改用 AIC（1–25）選的階數
    D. 區域：1979 起、13 階、ref79；只用海洋格點（ERA5 lsm < 0.5）、只用 1979–2024 每個 6–11 月地面氣壓都
       >= 1000 hPa 的格點（1000 hPa 不在地面下）、0–40°N、0–40°N 海洋、不加權
    E. 擬合期間改為 1979–2022（13 階）；所有版本另算到 2022 與 2020 為止的趨勢
    F. 線性扣除量 a × (t − 1979)，a = 1、2、3、3.5、4、4.5、5、6 gpm/decade（ERA5 即 a = 0）：
       「只有線性趨勢」的參考曲線
  指標（逐時 → 月平均 → 6–11 月平均）：SHAI（全部 >= 門檻的面積）、主區塊面積、Eq. 7 重心經緯度、
    全部格點單純平均經度、主區塊西緣、GPH 脊線（與 WNPSH_ridge_lat 相同演算法）、
    北緣（所有 >= 門檻格點中最北者，由 compare/cache_z500_rowmax_hourly_raw.npy 計算）。
  趨勢：OLS + 殘差 lag-1 自相關的有效自由度（trend_eff）。

用法：REV_NPROC=28 taskset -c 0-27 python Revision_offset_sensitivity.py [--recompute] [--compute-only] [--test]
      已算過的 c(t)（名稱、數值、門檻都相同）直接沿用快取，只計算新增的
輸出：AGU_revision/compare/Revision_offset_sensitivity.txt、.npz、.png、Revision_offset_sensitivity_tests.png、
      cache_offset_sensitivity_bg.npz（背景場與遮罩）
"""
import os
import sys
import warnings

os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np  # noqa: E402
import netCDF4 as nc  # noqa: E402
from numpy.polynomial import legendre as leg  # noqa: E402
from multiprocessing import Pool  # noqa: E402

sys.path.insert(0, '/Dellwork4/cwuchiu/AGU_revision/review')
import review_base as ru  # noqa: E402
import compare_configs as cc  # noqa: E402
import revision_config as rc  # noqa: E402

N_WORKERS = min(int(os.environ.get('REV_NPROC', '24')), 32)
OUT = cc.OUT
NPZ = OUT + 'Revision_offset_sensitivity.npz'
TXT = OUT + 'Revision_offset_sensitivity.txt'
BG = OUT + 'cache_offset_sensitivity_bg.npz'
ROWMAX = OUT + 'cache_z500_rowmax_hourly_raw.npy'
TV_MONTHLY_FILE = '/Dellwork4/cwuchiu/Tvbar_hgt_monthly.nc'
SFC_FILE = '/Dellwork5/cwuchiu/SH/Monthly_1979-2024_sfc.nc'
METRICS = ['area_all', 'area_main', 'cen_lon', 'cen_lat', 'west', 'lon_all', 'ridge', 'north']
HOURLY_METRICS = METRICS[:-1]
STAT_KEY = {'area_all': 'area_all', 'area_main': 'area_main', 'cen_lon': 'centroid_lon', 'cen_lat': 'centroid_lat',
            'west': 'west', 'lon_all': 'plain_lon'}
YEARS = ru.YEARS
NM = ru.NM
STARTS, LENGTHS = ru.hourly_month_starts()
T_DEC = 1979 + np.arange(NM) // 6 + (np.arange(NM) % 6 + 6 - 0.5) / 12.0
EXISTING = ['ERA5', 'paper', 'adj2004', 'adj1992', 'adj1979', 'W&W-type eddy', 'He-type eddy', 'Tropical-relative']
ORDERS = [1, 2, 3, 4, 5, 6, 8, 10, 16, 20, 25]
RAMPS = [1.0, 2.0, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0]
FIT_DEG = 13


# ----------------------------------------------------------------------------- 背景場與遮罩
def band_mean(z2d, lat, s, n):
    sel = (lat >= s - 1e-6) & (lat <= n + 1e-6)
    w = np.cos(np.deg2rad(lat[sel]))
    return float(np.sum(z2d[sel].mean(axis=1) * w) / w.sum())


def _bg_month_worker(idx):
    """單一月份：z500、z1000 (z/9.8) 的 0–40°N 全緯圈平均與 WNP 區域平均；地面氣壓 (hPa)"""
    y, m = int(YEARS[0] + idx // 6), int(6 + idx % 6)
    res = {}
    with nc.Dataset(ru.Z_JJAS_FILE if m <= 9 else ru.Z_ON_FILE) as d:
        d.set_auto_mask(False)
        lat = np.array(d.variables['latitude'][:])
        lon = np.array(d.variables['longitude'][:])
        jl = np.where((lat <= 50.0 + 1e-6) & (lat >= -1e-6))[0]
        plev = np.array(d.variables['pressure_level'][:])
        tv = d.variables['valid_time']
        it = [i for i, dt in enumerate(nc.num2date(tv[:], tv.units)) if dt.year == y and dt.month == m]
        assert len(it) == 1, (y, m, it)
        jlat, jlon = ru.wnp_subset_index(lat[jl], lon)
        for lev in (500, 1000):
            k = int(np.where(np.isclose(plev, lev))[0][0])
            z = np.asarray(d.variables['z'][it[0], k, jl[0]:jl[-1] + 1, :], dtype=np.float64) / ru.G0
            res[f'B{lev}'] = band_mean(z, lat[jl], 0, 40)
            res[f'R{lev}'] = float(np.sum(z[jlat][:, jlon] * ru.COSLAT2D) / ru.COSLAT2D.sum())
    with nc.Dataset(SFC_FILE) as d:
        d.set_auto_mask(False)
        lat = np.array(d.variables['latitude'][:])
        lon = np.array(d.variables['longitude'][:])
        jlat, jlon = ru.wnp_subset_index(lat, lon)
        assert np.all(np.diff(jlat) == 1) and np.all(np.diff(jlon) == 1)
        tv = d.variables['valid_time']
        it = (y - 1979) * 12 + m - 1
        dt = nc.num2date(tv[it], tv.units)
        assert dt.year == y and dt.month == m, (y, m, dt)
        sl = (slice(int(jlat[0]), int(jlat[-1]) + 1), slice(int(jlon[0]), int(jlon[-1]) + 1))
        res['sp'] = np.asarray(d.variables['sp'][it][sl], dtype=np.float64) / 100.0
        if idx == 0:
            res['lsm'] = np.asarray(d.variables['lsm'][it][sl], dtype=np.float64)
    return idx, res


def build_background():
    """月平均：B500/B1000 = 0–40°N 全緯圈平均 (gpm, z/9.8)；R500/R1000 = 100–180°E、0–50°N 面積加權平均；
    sp_min/sp_mean = 1979–2024 年 6–11 月地面氣壓的最小值與平均 (hPa)；lsm = ERA5 海陸遮罩"""
    if os.path.exists(BG) and '--rebuild-bg' not in sys.argv:
        with np.load(BG) as z:
            return {k: z[k] for k in z.files}
    print('reading monthly z500, z1000 and surface pressure ...', flush=True)
    C = {k: np.full(NM, np.nan) for k in ('B500', 'B1000', 'R500', 'R1000')}
    sp_min = np.full((201, 321), np.inf)
    sp_sum = np.zeros((201, 321))
    with Pool(N_WORKERS) as pool:
        for idx, res in pool.imap_unordered(_bg_month_worker, range(NM), chunksize=1):
            for k in ('B500', 'B1000', 'R500', 'R1000'):
                C[k][idx] = res[k]
            sp_min = np.minimum(sp_min, res['sp'])
            sp_sum += res['sp']
            if 'lsm' in res:
                C['lsm'] = res['lsm']
    assert all(np.isfinite(C[k]).all() for k in ('B500', 'B1000', 'R500', 'R1000'))
    C['sp_min'] = sp_min
    C['sp_mean'] = sp_sum / NM
    np.savez(BG, **C)
    return C


# ----------------------------------------------------------------------------- 擬合
_TVM = None


def tv_anomaly(start, end=2024, weight=None):
    """區域平均 Tv 距平 (K)，以擬合期間各月份的平均為季節循環（與 Tvbar_polynomial_fit.py 相同）；
    weight = None 用 cos(lat)。長度 (end − start + 1) × 6"""
    global _TVM
    if _TVM is None:
        with nc.Dataset(TV_MONTHLY_FILE) as d:
            _TVM = np.array(d.variables['Tvbar_m'][:])
    i0, i1 = rc.month_index(start, 6), rc.month_index(end, 11) + 1
    ny = end - start + 1
    tv = _TVM[i0:i1].reshape((ny, 6, 201, 321))
    an = (tv - np.nanmean(tv, axis=0)).reshape((ny * 6, 201, 321))
    w = ru.COSLAT2D if weight is None else np.asarray(weight, float)
    return np.sum(an * w[None], axis=(1, 2)) / w.sum()


def legfit(y, deg):
    x = np.linspace(-1.0, 1.0, len(y))
    return leg.legval(x, leg.legfit(x, y, deg))


def best_orders(y, maxdeg=25):
    """月資料 AIC、BIC 最小的階數（1–maxdeg）"""
    n = len(y)
    aic, bic = [], []
    for deg in range(1, maxdeg + 1):
        sse = np.sum((y - legfit(y, deg)) ** 2)
        aic.append(n * np.log(sse / n) + 2 * (deg + 1))
        bic.append(n * np.log(sse / n) + (deg + 1) * np.log(n))
    return int(np.argmin(aic)) + 1, int(np.argmin(bic)) + 1


def offset_from(series, start, fit_deg=None, coef=1.0):
    """series：start 年 6 月起的月距平；fit_deg = None 不平滑。基準 = series 前 6 個月（起始年 6–11 月）的平均。
    回傳 276 個月的扣除量：起始年之前為 0，series 結束之後為 NaN"""
    series = np.asarray(series, float)
    y = legfit(series, fit_deg) if fit_deg else series
    off = np.zeros(NM)
    i0 = rc.month_index(start, 6)
    off[i0:i0 + len(series)] = coef * (y - series[:6].mean())
    off[i0 + len(series):] = np.nan
    return off


def deseason(x):
    x = np.asarray(x, float)
    return x - np.tile(x.reshape(ru.NY, 6).mean(axis=0), ru.NY)


def ref79(x):
    return x - x[:6].mean()


def build_series(C):
    """回傳 (series, extra)：series[name] = dict(off (276,), thr, fam, lab)；extra = 核對與說明用的數值"""
    OFF0, THR0, INFO, DESC = cc.build()
    S, X = {}, {}

    def add(name, off, thr=rc.THRESHOLD, fam='', lab=None):
        S[name] = dict(off=np.asarray(off, float), thr=float(thr), fam=fam, lab=lab or name)

    for c in EXISTING:
        add(c, OFF0[c], THR0[c], 'existing', DESC[c])
    with np.load(cc.EDDY_CACHE) as z:
        B = np.asarray(z['B500'], float) * rc.REVIEW_TO_REV
        T = np.asarray(z['T500'], float) * rc.REVIEW_TO_REV
    X['B500_check'] = float(np.max(np.abs(B - C['B500'])))
    Bd, Td = deseason(B), deseason(T)
    Hd = deseason(C['B500'] - C['B1000'])
    Rd = deseason(C['R500'])
    add('eddy_ds', ref79(Bd), fam='ladder', lab='[Z500] 0–40°N anomaly, ref Jun–Nov 1979')
    add('eddy_ds_refmean', Bd, fam='ladder', lab='[Z500] 0–40°N anomaly, ref = 1979–2024 mean')
    add('eddy_ds_fit13', offset_from(Bd, 1979, FIT_DEG), fam='ladder',
        lab=f'[Z500] 0–40°N anomaly, deg-{FIT_DEG} fit, ref Jun–Nov 1979')
    add('trop_ds', ref79(Td), fam='ladder', lab='[Z500] 20°S–20°N anomaly, ref Jun–Nov 1979')
    add('thick_zonal', ref79(Hd), fam='ladder', lab='[Z500 − Z1000] 0–40°N anomaly (zonal-mean thickness), ref Jun–Nov 1979')
    add('thick_zonal_fit13', offset_from(Hd, 1979, FIT_DEG), fam='ladder',
        lab=f'[Z500 − Z1000] 0–40°N anomaly, deg-{FIT_DEG} fit, ref Jun–Nov 1979')
    add('Z500_regional', ref79(Rd), fam='ladder', lab='WNP-domain mean Z500 anomaly, ref Jun–Nov 1979')
    an79 = tv_anomaly(1979)
    add('Tv_raw', offset_from(an79, 1979, None, rc.COEF_HYPSO), fam='ladder',
        lab='20.3 × WNP-domain mean Tv anomaly (unsmoothed), ref Jun–Nov 1979')
    X['tv_anom_1979'] = an79
    # 核對：這裡的擬合能重現 fit_curve.nc 的調整量
    for c, st in (('adj1979', 1979), ('adj1992', 1992), ('adj2004', 2004)):
        chk = offset_from(tv_anomaly(st), st, INFO[c]['deg'], rc.COEF_HYPSO)
        X[f'refit_check_{c}'] = float(np.max(np.abs(chk - OFF0[c])))
    assert INFO['adj1979']['deg'] == FIT_DEG, INFO['adj1979']['deg']
    X['orders_1979'] = best_orders(an79)
    for d_ in ORDERS:
        add(f'Tv79_deg{d_}', offset_from(an79, 1979, d_, rc.COEF_HYPSO), fam='order',
            lab=f'Tv, 1979–2024 fit, deg {d_}, area-weighted, ref Jun–Nov 1979')
    an92, an04 = tv_anomaly(1992), tv_anomaly(2004)
    X['orders_1992'], X['orders_2004'] = best_orders(an92), best_orders(an04)
    add('Tv92_BIC', offset_from(an92, 1992, X['orders_1992'][1], rc.COEF_HYPSO), fam='alt',
        lab=f"Tv, 1992–2024 fit, deg {X['orders_1992'][1]} (BIC), ref Jun–Nov 1992")
    add('Tv04_AIC', offset_from(an04, 2004, X['orders_2004'][0], rc.COEF_HYPSO), fam='alt',
        lab=f"Tv, 2004–2024 fit, deg {X['orders_2004'][0]} (AIC 1–25), ref Jun–Nov 2004")
    cosw = ru.COSLAT2D
    ocean = C['lsm'] < 0.5
    spok = C['sp_min'] >= 1000.0
    lat40 = ru.LAT2D <= 40.0 + 1e-6
    REG = [('ocean', cosw * ocean, 'ocean cells only (ERA5 lsm < 0.5)'),
           ('sp1000', cosw * spok, 'cells with monthly surface pressure ≥ 1000 hPa in every Jun–Nov month'),
           ('lat0-40', cosw * lat40, '0–40°N'),
           ('lat0-40_ocean', cosw * (lat40 & ocean), '0–40°N, ocean cells only'),
           ('unweighted', np.ones_like(cosw), 'whole domain, unweighted (paper setting)')]
    X['regions'] = {}
    for key, w, txt in REG:
        an = tv_anomaly(1979, weight=w)
        add(f'Tv79_{key}', offset_from(an, 1979, FIT_DEG, rc.COEF_HYPSO), fam='region',
            lab=f'Tv, 1979–2024 fit, deg {FIT_DEG}, {txt}')
        X['regions'][key] = dict(anom=an, orders=best_orders(an), frac=float(np.sum(cosw * (w > 0)) / cosw.sum()))
    an22 = tv_anomaly(1979, end=2022)
    X['orders_1979_2022'] = best_orders(an22)
    add('Tv79_fit2022', offset_from(an22, 1979, FIT_DEG, rc.COEF_HYPSO), fam='refit',
        lab=f'Tv, 1979–2022 fit, deg {FIT_DEG}, area-weighted, ref Jun–Nov 1979')
    for a in RAMPS:
        add(f'ramp_{a:g}', a / 10.0 * (T_DEC - T_DEC[:6].mean()), fam='ramp', lab=f'linear ramp, {a:g} gpm per decade')
    X['INFO'] = INFO
    X['B'], X['T'] = B, T
    return S, X


# ----------------------------------------------------------------------------- 逐時計算
def _track(maxv, lats, thr):
    """review_base.ridge_lat_tracked 的追蹤部分（各經度的最大值 maxv 與所在緯度 lats 已算好）"""
    valid = maxv >= thr
    lats = np.where(valid, lats, np.nan)
    T, nlon = lats.shape
    has = valid.any(axis=1)
    anchor = np.where(valid, maxv, -np.inf).argmax(axis=1)
    keep = np.zeros((T, nlon), dtype=bool)
    keep[np.arange(T), anchor] = has
    lat_anchor = lats[np.arange(T), anchor]
    jj = np.arange(nlon)
    for direction in (1, -1):
        curr = lat_anchor.copy()
        active = has.copy()
        order = jj if direction == 1 else jj[::-1]
        for j in order:
            side = (j > anchor) if direction == 1 else (j < anchor)
            lj = lats[:, j]
            ok = active & side & np.isfinite(lj) & (np.abs(lj - curr) <= 1.0)
            stop = active & side & ~ok
            keep[:, j] |= ok
            curr = np.where(ok, lj, curr)
            active &= ~stop
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        out = np.nanmean(np.where(keep, lats, np.nan), axis=1)
    out[~has] = np.nan
    return out


TODO, OFFS, THRS, CHECK_I = [], {}, {}, 0


def month_worker(idx):
    with nc.Dataset(ru.TV_FILE) as d:
        raw = np.asarray(d.variables['hgt500'][STARTS[idx]:STARTS[idx] + LENGTHS[idx]], dtype=np.float64)
    raw *= ru.HGT_SCALE
    maxv = raw.max(axis=1)
    lats = ru.LAT[raw.argmax(axis=1)].astype(float)
    res = np.full((len(TODO), len(HOURLY_METRICS)), np.nan)
    done = {}
    for i, name in enumerate(TODO):
        off, thr = float(OFFS[name][idx]), float(THRS[name])
        if not np.isfinite(off):
            continue
        key = (round(off, 9), thr)
        if key in done:
            res[i] = res[done[key]]
            continue
        f = raw - off
        acc = np.full((f.shape[0], len(HOURLY_METRICS) - 1), np.nan)
        for k in range(f.shape[0]):
            s = ru.region_stats(f[k], thr)
            acc[k] = [s[STAT_KEY[m]] for m in HOURLY_METRICS[:-1]]
        r = _track(maxv - off, lats, thr)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            res[i, :-1] = np.nanmean(acc, axis=0)
            res[i, -1] = np.nanmean(r) if np.isfinite(r).any() else np.nan
        if i == CHECK_I and idx in (0, 137):
            assert np.allclose(r, ru.ridge_lat_tracked(f, thr), equal_nan=True), 'ridge tracker mismatch'
        done[key] = i
        del f
    return idx, res


def north_monthly(rm, off, thr):
    """北緣（所有 >= 門檻格點中最北者）的月平均；rm = 逐時各緯度最大值 (hours, 201)"""
    sub = np.repeat(np.asarray(off, float), LENGTHS)
    ok = (rm - sub[:, None]) >= thr
    h = np.where(ok.any(axis=1), ru.LAT[ok.argmax(axis=1)], np.nan)
    o = np.full(NM, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for i in range(NM):
            seg = h[STARTS[i]:STARTS[i] + LENGTHS[i]]
            o[i] = np.nanmean(seg) if np.isfinite(seg).any() else np.nan
    return o


def tr(y, y1=2024):
    m = YEARS <= y1
    s, _, p, ci = ru.trend_eff(YEARS[m], np.asarray(y, float)[m])
    return s * 10, ci * 10, p


def ft(y, nd=2, y1=2024):
    s, ci, p = tr(y, y1)
    return f'{s:+.{nd}f}±{ci:.{nd}f}{"*" if p < 0.05 else " "}'


if __name__ == '__main__':
    TEST = '--test' in sys.argv
    C = build_background()
    SER, X = build_series(C)
    NAMES = list(SER)
    OFFS = {n: SER[n]['off'] for n in NAMES}
    THRS = {n: SER[n]['thr'] for n in NAMES}
    M = np.full((NM, len(NAMES), len(METRICS)), np.nan)
    have = np.zeros(len(NAMES), bool)
    if os.path.exists(NPZ) and '--recompute' not in sys.argv and not TEST:
        with np.load(NPZ) as z:
            old = [str(s) for s in z['names']]
            if [str(s) for s in z['metrics']] == METRICS:
                for i, n in enumerate(NAMES):
                    if n in old:
                        j = old.index(n)
                        if (np.allclose(z['off'][j], OFFS[n], atol=1e-9, equal_nan=True)
                                and abs(float(z['thr'][j]) - THRS[n]) < 1e-9):
                            M[:, i] = z['monthly'][:, j]
                            have[i] = True
    TODO = [n for n, h in zip(NAMES, have) if not h]
    print(f'{len(NAMES)} offset series; {int(have.sum())} from cache, {len(TODO)} to compute; {N_WORKERS} processes',
          flush=True)
    if TODO:
        CHECK_I = next((i for i, n in enumerate(TODO) if np.nanmax(np.abs(OFFS[n])) > 0), 0)
        months = [0, 137, 275] if TEST else list(range(NM))
        with Pool(N_WORKERS) as pool:
            for k, (idx, res) in enumerate(pool.imap_unordered(month_worker, months, chunksize=1)):
                for i, n in enumerate(TODO):
                    M[idx, NAMES.index(n), :len(HOURLY_METRICS)] = res[i]
                if (k + 1) % 23 == 0 or TEST:
                    print(f'hourly indices: {k + 1}/{len(months)} months', flush=True)
        rm = np.load(ROWMAX).astype(np.float64) * ru.HGT_SCALE
        for n in TODO:
            M[:, NAMES.index(n), METRICS.index('north')] = north_monthly(rm, OFFS[n], THRS[n])
        del rm
        if not TEST:
            np.savez(NPZ, names=np.array(NAMES), fam=np.array([SER[n]['fam'] for n in NAMES]),
                     lab=np.array([SER[n]['lab'] for n in NAMES]), off=np.stack([OFFS[n] for n in NAMES]),
                     thr=np.array([THRS[n] for n in NAMES]), metrics=np.array(METRICS), monthly=M, years=YEARS,
                     note='monthly (276 Jun-Nov months 1979-2024, series, metric): monthly means of hourly indices; '
                          'WNPSH = Z500 (z/9.8) - off >= thr; areas in km2; north = northernmost cell of all cells')
            print('saved', NPZ, flush=True)

    lines = []

    def out(s=''):
        print(s, flush=True)
        lines.append(s)

    # ---------- 核對 ----------
    import north_edge
    H = np.load(OUT + 'Revision_hourly_configs.npz')
    hcfg, hkeys = [str(c) for c in H['cfg']], [str(k) for k in H['keys']]
    HS = H['S']
    HK = {'area_all': 'area_all', 'area_main': 'area_main', 'cen_lon': 'cen_lon', 'cen_lat': 'cen_lat', 'west': 'west',
          'lon_all': 'lon_all', 'ridge': 'ridge_gph'}
    out('=' * 150)
    out('Offset sensitivity: WNPSH = Z500 (z/9.8, hourly) − c(t) ≥ threshold; c(t) is one number per month, uniform in space')
    out('=' * 150)
    out('0. Checks')
    out(f"   [Z500] 0–40°N recomputed here vs cache_westward_indices.npz: max |diff| = {X['B500_check']:.4f} gpm")
    out('   offsets recomputed here vs fit_curve.nc: ' + ', '.join(
        f"{c} max |diff| = {X['refit_check_' + c]:.2e} gpm" for c in ('adj1979', 'adj1992', 'adj2004')))
    mm = [0, 137, 275] if TEST else slice(None)
    for c in EXISTING:
        i = NAMES.index(c)
        d_ = []
        for k, hk in HK.items():
            a, b = M[mm, i, METRICS.index(k)], HS[mm, hcfg.index(c), hkeys.index(hk)]
            both = np.isfinite(a) & np.isfinite(b)
            d_.append(f'{k} {np.max(np.abs(a[both] - b[both])) if both.any() else np.nan:.2e}'
                      f'{"" if np.array_equal(np.isfinite(a), np.isfinite(b)) else " (NaN mismatch)"}')
        a, b = M[mm, i, METRICS.index('north')], north_edge.monthly(c)[mm]
        both = np.isfinite(a) & np.isfinite(b)
        d_.append(f'north {np.max(np.abs(a[both] - b[both])):.2e}')
        out(f'   {c:<18} monthly values vs Revision_hourly_configs.npz / north_allcells, max |diff|: ' + ', '.join(d_))
    if TEST:
        raise SystemExit('test finished')
    if '--compute-only' in sys.argv:
        raise SystemExit

    # ---------- 年值 ----------
    Y = ru.yearly_mean(M)                                     # (46, series, metric)
    for k in ('area_all', 'area_main'):
        Y[:, :, METRICS.index(k)] *= 1e-6
    OY = {n: ru.yearly_mean(OFFS[n]) for n in NAMES}
    late = ru.is_late(YEARS)

    def yv(n, k):
        return Y[:, NAMES.index(n), METRICS.index(k)]

    # ---------- 1. 背景場的趨勢 ----------
    tv_gpm = rc.COEF_HYPSO * X['tv_anom_1979']
    comp = [('[Z500] 0–40°N (full circle)', X['B']), ('[Z1000] 0–40°N (full circle)', C['B1000']),
            ('[Z500 − Z1000] 0–40°N (full circle)', C['B500'] - C['B1000']), ('[Z500] 20°S–20°N (full circle)', X['T']),
            ('WNP-domain mean Z500', C['R500']), ('WNP-domain mean Z1000', C['R1000']),
            ('WNP-domain mean Z500 − Z1000', C['R500'] - C['R1000']), ('20.3 × WNP-domain mean Tv', tv_gpm)]
    out('')
    out('1. Backgrounds (monthly means, Jun–Nov 1979–2024, gpm): trend per decade ± 95% CI of the Jun–Nov mean; '
        'detrended yearly std; month-to-month std of the deseasonalized series')
    for lab, x in comp:
        y = ru.yearly_mean(x)
        yd = y - np.polyval(np.polyfit(YEARS, y, 1), YEARS)
        out(f'   {lab:<38} {ft(y)}   std {yd.std(ddof=1):5.2f}   monthly anomaly std {deseason(x).std(ddof=1):5.2f}')
    a = deseason(C['R500'] - C['R1000'])
    out(f'   hypsometric check: r(monthly anomalies of WNP Z500 − Z1000, 20.3 × Tv) = {np.corrcoef(a, tv_gpm)[0, 1]:.4f}; '
        f'regression slope = {np.polyfit(tv_gpm, a, 1)[0]:.3f}')
    yz = {lab: ru.yearly_mean(x) - np.polyval(np.polyfit(YEARS, ru.yearly_mean(x), 1), YEARS) for lab, x in comp}
    pairs = [(comp[7][0], comp[0][0]), (comp[7][0], comp[2][0]), (comp[7][0], comp[3][0]), (comp[7][0], comp[4][0]),
             (comp[0][0], comp[2][0]), (comp[0][0], comp[4][0])]
    out('   detrended yearly correlations: ' + '; '.join(f'{a_} ~ {b_}: {np.corrcoef(yz[a_], yz[b_])[0, 1]:+.2f}'
                                                       for a_, b_ in pairs))
    out(f"   domain fractions (cos-weighted): ocean {X['regions']['ocean']['frac'] * 100:.1f}%, "
        f"surface pressure ≥ 1000 hPa in every month {X['regions']['sp1000']['frac'] * 100:.1f}%, "
        f"0–40°N {X['regions']['lat0-40']['frac'] * 100:.1f}%, 0–40°N ocean {X['regions']['lat0-40_ocean']['frac'] * 100:.1f}%")
    out(f"   AIC / BIC orders (monthly, 1–25): 1979–2024 {X['orders_1979']}, 1992–2024 {X['orders_1992']}, "
        f"2004–2024 {X['orders_2004']}, 1979–2022 {X['orders_1979_2022']}; regions "
        + ', '.join(f"{k} {v['orders']}" for k, v in X['regions'].items()))

    # ---------- 2、3. 扣除量與指標趨勢 ----------
    IDX = [('area_all', 'SHAI', 3), ('area_main', 'main area', 3), ('west', 'west edge', 2), ('cen_lon', 'centroid lon', 2),
           ('lon_all', 'plain-mean lon', 2), ('north', 'north edge', 2), ('ridge', 'GPH ridge', 2), ('cen_lat', 'centroid lat', 2)]
    OT = {n: tr(OY[n]) for n in NAMES}
    IT = {n: {k: tr(yv(n, k)) for k in METRICS} for n in NAMES}
    # 未經平滑的扣除量才有意義的取樣不確定性；擬合曲線與線性斜坡是確定性的曲線
    UNSM = {'W&W-type eddy', 'He-type eddy', 'Tropical-relative', 'eddy_ds', 'eddy_ds_refmean', 'trop_ds', 'thick_zonal',
            'Z500_regional', 'Tv_raw'}
    SHORT = 'Tv79_fit2022'                                    # 2023–2024 沒有值，趨勢為 1979–2022

    def ftc(n):
        s, ci, p = OT[n]
        return f'{s:+.2f}±{ci:.2f}{"*" if p < 0.05 else " "}' if n in UNSM else f'{s:+.2f}' + ' ' * 6

    out('')
    out('2. Subtracted amount c(t) (yearly Jun–Nov mean, gpm): trend per decade 1979–2024 (± 95% CI for the unsmoothed series); '
        'late (2002–2024) − early (1979–2001); 2024 − 1979; year-to-year wiggle = std of first differences / √2; '
        'seasonal range of the monthly means')
    out(f"   {'series':<20}{'family':<10}{'thr':>8}{'trend':>14}{'late−early':>12}{'2024−1979':>11}{'wiggle':>8}{'seasonal':>10}   definition")
    for n in NAMES:
        oy, off = OY[n], OFFS[n]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            seas = np.nanmean(off.reshape(ru.NY, 6), axis=0)
            wig = np.nanstd(np.diff(oy), ddof=1) / np.sqrt(2)
        out(f"   {n:<20}{SER[n]['fam']:<10}{THRS[n]:>8.1f}{ftc(n):>14}{np.nanmean(oy[late]) - np.nanmean(oy[~late]):>+12.2f}"
            f"{oy[-1] - oy[0]:>+11.2f}{wig:>8.2f}{seas.max() - seas.min():>10.2f}   {SER[n]['lab']}")
    out('   note: no ± for fitted curves and ramps (deterministic curves). A least-squares polynomial of order ≥ 1 keeps the linear '
        f"trend of the series it is fitted to, so every order of the 1979-start fit has the trend of Tv_raw ({ft(OY['Tv_raw']).strip()}), "
        'whose ± is the sampling uncertainty.')
    out(f'   note: {SHORT} has no values after 2022; its trends here and in section 3 are for 1979–2022 (compare with the '
        '"to 2022" columns of 5c).')
    out('')
    out('3. Index trends per decade, 1979–2024 (± 95% CI, * p_eff < 0.05); areas in 10^6 km², positions in degrees')
    out(f"   {'series':<20}{'c trend':>9}" + ''.join(f'{lab:>17}' for _, lab, _ in IDX))
    for n in NAMES:
        out(f'   {n:<20}{OT[n][0]:>+9.2f}' + ''.join(f'{ft(yv(n, k), nd):>17}' for k, _, nd in IDX))
    out('   mean values 1979–2024:')
    for n in NAMES:
        out(f'   {n:<20}{"":>9}' + ''.join(f'{np.nanmean(yv(n, k)):>17.{nd}f}' for k, _, nd in IDX))

    # ---------- 4. 線性扣除量的參考曲線 ----------
    RN = ['ERA5'] + [f'ramp_{a:g}' for a in RAMPS]
    rx = np.array([OT[n][0] for n in RN])
    out('')
    out('4. Reference curve from the linear ramps (c = a × (t − 1979); ERA5 is a = 0): index trend as a function of a')
    out(f"   {'a (gpm/decade)':<20}" + ''.join(f'{a:>10.1f}' for a in rx))
    CUR = {}
    for k, lab, nd in IDX:
        ry = np.array([IT[n][k][0] for n in RN])
        CUR[k] = ry
        zc = [rx[j] + (rx[j + 1] - rx[j]) * ry[j] / (ry[j] - ry[j + 1]) for j in range(len(rx) - 1)
              if ry[j] * ry[j + 1] < 0]
        out(f'   {lab:<20}' + ''.join(f'{v:>+10.{nd}f}' for v in ry) + f'   slope {np.polyfit(rx, ry, 1)[0]:+.3f} per gpm/decade; '
            + ('zero at a = ' + ', '.join(f'{z:.2f}' for z in zc) if zc else 'no sign change in 0–6'))
    out('   Range of a over which the trend of the linear-ramp version is not significant (|trend| < 95% CI; limits by linear '
        'interpolation between the ramps)')
    for k, lab, nd in IDX:
        g = np.abs(CUR[k]) - np.array([IT[n][k][1] for n in RN])
        xc = [rx[j] + (rx[j + 1] - rx[j]) * g[j] / (g[j] - g[j + 1]) for j in range(len(rx) - 1) if g[j] * g[j + 1] < 0]
        state = 'significant' if g[0] > 0 else 'not significant'
        txt = f'{state} at a = 0'
        for z in xc:
            state = 'not significant' if state == 'significant' else 'significant'
            txt += f'; {state} from a = {z:.2f}'
        out(f'   {lab:<20}{txt}')
    out('   Departure of each version from the reference curve at its own c trend (actual − curve; in units of the 95% CI of the '
        f'version\'s own trend in brackets); {SHORT} is left out because its trends are for 1979–2022')
    OTHERS = [n for n in NAMES if n not in RN and n != SHORT]
    out(f"   {'series':<20}{'c trend':>9}" + ''.join(f'{lab:>20}' for _, lab, _ in IDX[:7]))
    RES = {}
    for n in OTHERS:
        row = ''
        for k, lab, nd in IDX[:7]:
            pred = np.interp(OT[n][0], rx, CUR[k])
            s, ci, p = IT[n][k]
            RES[(n, k)] = (s - pred, (s - pred) / ci if ci > 0 else np.nan)
            row += f'{f"{s - pred:+.{nd}f} [{(s - pred) / ci:+.2f}]":>20}'
        out(f'   {n:<20}{OT[n][0]:>+9.2f}' + row)
    for k, lab, nd in IDX[:7]:
        act = np.array([IT[n][k][0] for n in OTHERS])
        pred = np.array([np.interp(OT[n][0], rx, CUR[k]) for n in OTHERS])
        frac = np.array([abs(RES[(n, k)][1]) for n in OTHERS])
        out(f'   {lab:<16} across {len(OTHERS)} versions: r(actual, curve) = {np.corrcoef(act, pred)[0, 1]:.3f}; '
            f'rms departure {np.sqrt(np.mean((act - pred) ** 2)):.{nd + 1}f}; largest |departure| = '
            f'{np.nanmax(frac):.2f} × the 95% CI ({OTHERS[int(np.nanargmax(frac))]})')

    # ---------- 5. 三組測試 ----------
    out('')
    out('5a. Polynomial order (Tv, 1979–2024 fit, area-weighted, ref Jun–Nov 1979); 13 = adj1979 (AIC), '
        f"BIC order = {X['orders_1979'][1]}")
    ORD = sorted(ORDERS + [FIT_DEG])
    oname = {d_: ('adj1979' if d_ == FIT_DEG else f'Tv79_deg{d_}') for d_ in ORD}
    out(f"   {'order':<8}{'c trend':>9}{'c 2024−1979':>13}" + ''.join(f'{lab:>17}' for _, lab, _ in IDX[:7]))
    for d_ in ORD:
        n = oname[d_]
        out(f'   {d_:<8}{OT[n][0]:>+9.2f}{OY[n][-1] - OY[n][0]:>+13.2f}' + ''.join(f'{ft(yv(n, k), nd):>17}' for k, _, nd in IDX[:7]))
    for n in ('adj1992', 'Tv92_BIC', 'adj2004', 'Tv04_AIC'):
        out(f'   {n:<8}{OT[n][0]:>+9.2f}{OY[n][-1] - OY[n][0]:>+13.2f}' + ''.join(f'{ft(yv(n, k), nd):>17}' for k, _, nd in IDX[:7])
            + f"   ({SER[n]['lab']})")
    out('')
    out(f'5b. Region of the Tv domain mean (1979–2024 fit, deg {FIT_DEG}, ref Jun–Nov 1979); Tv trend of the regional mean in K per decade')
    REGN = [('adj1979', 'whole domain, cos-weighted')] + [(f'Tv79_{k}', k) for k in X['regions']]
    out(f"   {'region':<28}{'Tv trend':>10}{'c trend':>9}{'c 2024−1979':>13}" + ''.join(f'{lab:>17}' for _, lab, _ in IDX[:7]))
    REG_RAW = {}                                              # 未平滑的區域平均 20.3 × Tv′ 的趨勢與信賴區間
    for n, lab_ in REGN:
        an = X['tv_anom_1979'] if n == 'adj1979' else X['regions'][n[5:]]['anom']
        REG_RAW[n] = tr(ru.yearly_mean(rc.COEF_HYPSO * an))
        out(f'   {lab_:<28}{tr(ru.yearly_mean(an))[0]:>+10.3f}{OT[n][0]:>+9.2f}{OY[n][-1] - OY[n][0]:>+13.2f}'
            + ''.join(f'{ft(yv(n, k), nd):>17}' for k, _, nd in IDX[:7]))
    out('   trend of the unsmoothed regional mean 20.3 × Tv anomaly (gpm per decade ± 95% CI): '
        + '; '.join(f'{lab_.split(",")[0]} {REG_RAW[n][0]:+.2f}±{REG_RAW[n][1]:.2f}' for n, lab_ in REGN))
    out('')
    out('5c. End year: trends to 2024, 2022 and 2020 with the same c(t); Tv79_fit2022 = polynomial fitted to 1979–2022 only')
    ENDN = ['ERA5', 'paper', 'adj2004', 'adj1992', 'adj1979', 'Tv79_fit2022', 'W&W-type eddy', 'He-type eddy',
            'Tropical-relative', 'eddy_ds', 'Tv_raw']
    for k, lab, nd in IDX[:7]:
        out(f'   {lab}')
        for n in ENDN:
            out(f'      {n:<20}' + ''.join(
                f'  to {y1}: ' + ('n/a'.ljust(len(ft(yv(n, k), nd, 2022))) if n == SHORT and y1 > 2022 else ft(yv(n, k), nd, y1))
                for y1 in (2024, 2022, 2020))
                + f'   c trend ' + ' / '.join('  n/a' if n == SHORT and y1 > 2022 else f'{tr(OY[n], y1)[0]:+.2f}'
                                              for y1 in (2024, 2022, 2020)))
    d22 = OFFS['Tv79_fit2022'] - OFFS['adj1979']
    out(f'   Tv79_fit2022 − adj1979 offsets over 1979–2022: max |diff| = {np.nanmax(np.abs(d22)):.2f} gpm, '
        f'last fitted year (2022) mean diff = {np.nanmean(d22[rc.month_index(2022, 6):rc.month_index(2022, 11) + 1]):+.2f} gpm; '
        f'2023–2024 observed 20.3 × Tv anomaly minus adj1979 fit = '
        f"{np.mean(rc.COEF_HYPSO * (X['tv_anom_1979'][-12:] - X['tv_anom_1979'][:6].mean()) - OFFS['adj1979'][-12:]):+.2f} gpm")
    WR = OUT + 'Revision_wind_ridge_WNP_maxZ.nc'              # 不設門檻的風場脊線：同樣檢查結束年
    if os.path.exists(WR):
        out('   wind ridge (u500 = 0 with ∂u/∂y > 0, crossing with the highest Z500; 100–180°E; from Revision_wind_ridge_WNP_maxZ.nc)')
        with nc.Dataset(WR) as d:
            wcfg = str(d.configs).split(',')
            for cname in ('no threshold', 'ERA5', 'adj2004', 'adj1979'):
                for v, lab_ in (('ridge_wnp_monthly', 'mean of hourly'), ('ridge_wnp_monthly_field', 'monthly-mean field')):
                    y_ = ru.yearly_mean(np.ma.filled(d.variables[v][wcfg.index(cname)].astype(float), np.nan))
                    out(f'      {cname + ", " + lab_:<34}' + ''.join(f'  to {y1}: {ft(y_, 2, y1)} (p={tr(y_, y1)[2]:.3f})'
                                                                     for y1 in (2024, 2022, 2020)))
    out('   p values of the GPH ridge and north edge: ' + '; '.join(
        f'{n} ridge ' + ' / '.join(f'{tr(yv(n, "ridge"), y1)[2]:.3f}' for y1 in (2024, 2022, 2020))
        + ', north edge ' + ' / '.join(f'{tr(yv(n, "north"), y1)[2]:.3f}' for y1 in (2024, 2022, 2020))
        for n in ('ERA5', 'adj2004', 'adj1979', 'eddy_ds')) + ' (to 2024 / 2022 / 2020)')

    # ---------- 5d. 起始年的參考值 ----------
    out('')
    out('5d. Reference year of each start: unsmoothed 20.3 × WNP-domain mean Tv anomaly, Jun–Nov mean, relative to Jun–Nov 1979 (gpm)')
    tvy = ru.yearly_mean(tv_gpm)
    tvy = tvy - tvy[0]
    lin = np.polyval(np.polyfit(YEARS, tvy, 1), YEARS)
    out('   ' + ' '.join(f'{y}:{v:+.1f}' for y, v in zip(YEARS, tvy)))
    for s in (1979, 1992, 2004):
        i = s - 1979
        prev, nxt = tvy[max(i - 5, 0):i], tvy[i + 1:i + 6]
        out(f'   {s}: value {tvy[i]:+.2f}; mean of the previous 5 years ' + (f'{prev.mean():+.2f}' if len(prev) else 'n/a')
            + f'; mean of the next 5 years {nxt.mean():+.2f}; minus the 1979–2024 linear trend line {tvy[i] - lin[i]:+.2f}; '
            f"minus the deg-{FIT_DEG} curve of the 1979 start {tvy[i] - OY['adj1979'][i]:+.2f}")
    for c_, s in (('adj1992', 1992), ('adj2004', 2004)):
        i = s - 1979
        d_ = OY[c_][i + 1:] - OY['adj1979'][i + 1:]
        out(f'   c({c_}) − c(adj1979) over {s + 1}–2024: mean {d_.mean():+.2f} gpm (min {d_.min():+.2f}, max {d_.max():+.2f}); '
            f"c(adj1979) in {s}: {OY['adj1979'][i]:+.2f} gpm; mean c(adj1979) over 1979–{s - 1}: {OY['adj1979'][:i].mean():+.2f} gpm "
            f'(not removed by {c_}, which is zero before {s})')

    # ---------- 6. eddy → Tv 的階梯 ----------
    out('')
    out('6. From eddy GPH to the Tv adjustment, one change at a time (trend per decade 1979–2024)')
    LAD = [('W&W-type eddy', 'monthly [Z500] 0–40°N, ref = all-month mean (seasonal cycle of the background included)'),
           ('eddy_ds_refmean', '  remove the seasonal cycle of the background'),
           ('eddy_ds', '  reference = Jun–Nov 1979 instead of the 1979–2024 mean'),
           ('thick_zonal', '  thermal part only: [Z500 − Z1000] instead of [Z500]'),
           ('Tv_raw', '  WNP-domain mean instead of the full latitude circle (= unsmoothed Tv adjustment)'),
           ('adj1979', f'  smooth in time with a deg-{FIT_DEG} polynomial (= adj1979)'),
           ('Z500_regional', 'side branch: WNP-domain mean of the full Z500 anomaly'),
           ('eddy_ds_fit13', f'side branch: eddy_ds smoothed with a deg-{FIT_DEG} polynomial'),
           ('thick_zonal_fit13', f'side branch: thick_zonal smoothed with a deg-{FIT_DEG} polynomial'),
           ('trop_ds', 'side branch: [Z500] 20°S–20°N anomaly, ref Jun–Nov 1979')]
    out(f"   {'series':<20}{'c trend':>9}" + ''.join(f'{lab:>17}' for _, lab, _ in IDX[:7]) + '   step')
    for n, txt in LAD:
        out(f'   {n:<20}{OT[n][0]:>+9.2f}' + ''.join(f'{ft(yv(n, k), nd):>17}' for k, _, nd in IDX[:7]) + f'   {txt}')
    out('   interannual agreement with adj1979 (detrended yearly r): '
        + '; '.join(f"{n}: SHAI {ru.corr(yv(n, 'area_all'), yv('adj1979', 'area_all'), detrend=True)[0]:+.2f}, "
                    f"west {ru.corr(yv(n, 'west'), yv('adj1979', 'west'), detrend=True)[0]:+.2f}, "
                    f"ridge {ru.corr(yv(n, 'ridge'), yv('adj1979', 'ridge'), detrend=True)[0]:+.2f}"
                    for n in ('W&W-type eddy', 'eddy_ds', 'thick_zonal', 'Tv_raw', 'Z500_regional')))
    out('=' * 150)
    with open(TXT, 'w') as f:
        f.write('\n'.join(lines) + '\n')

    # ============================== 圖 ==============================
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    STY = {c: (cc.COL[c], cc.MK[c], 11, c) for c in EXISTING}
    STY.update({'eddy_ds': ('limegreen', 'v', 11, 'eddy, deseasonalized (ref 1979)'),
                'eddy_ds_fit13': ('darkgreen', 'v', 9, 'eddy, deseasonalized, deg-13 fit'),
                'trop_ds': ('peru', '>', 9, 'tropical-relative, deseasonalized'),
                'thick_zonal': ('teal', 'h', 11, '[Z500 − Z1000] 0–40°N (zonal thickness)'),
                'Z500_regional': ('magenta', 'X', 11, 'WNP-mean Z500 anomaly'),
                'Tv_raw': ('deepskyblue', 's', 9, '20.3 × Tv, unsmoothed'),
                'Tv92_BIC': ('tab:olive', '*', 14, f"1992 start, BIC order {X['orders_1992'][1]}"),
                'Tv04_AIC': ('darkorange', '*', 14, f"2004 start, AIC order {X['orders_2004'][0]}"),
                'Tv79_fit2022': ('tab:cyan', '*', 14, 'Tv fit to 1979–2022')})
    PAN = [('area_all', 'SHAI (all cells ≥ threshold)', '10$^6$ km$^2$ decade$^{-1}$'),
           ('west', 'West edge (main component)', '° decade$^{-1}$'),
           ('cen_lon', 'Centroid longitude (Eq. 7)', '° decade$^{-1}$'),
           ('north', 'North edge (all cells)', '° decade$^{-1}$'),
           ('ridge', 'GPH ridge latitude', '° decade$^{-1}$')]
    fig, axs = plt.subplots(2, 3, figsize=(25, 14))
    for ax, (k, title, unit) in zip(axs.ravel(), PAN):
        ry = CUR[k]
        rci = np.array([IT[n][k][1] for n in RN])
        ax.fill_between(rx, ry - rci, ry + rci, color='0.88', zorder=0, label='linear ramp ± 95% CI')
        ax.plot(rx, ry, '-', color='0.35', lw=1.6, marker='.', ms=6, zorder=1)
        for d_ in ORDERS:
            n = f'Tv79_deg{d_}'
            s, ci, p = IT[n][k]
            ax.plot(OT[n][0], s, 'o', color='tab:blue', ms=5, mfc='tab:blue' if p < 0.05 else 'white', alpha=0.8, zorder=3,
                    label='Tv, 1979 start, other orders' if d_ == ORDERS[0] else None)
            ax.annotate(str(d_), (OT[n][0], s), fontsize=7, color='tab:blue', xytext=(3, 3), textcoords='offset points')
        for j, key in enumerate(X['regions']):
            n = f'Tv79_{key}'
            s, ci, p = IT[n][k]
            ax.plot(OT[n][0], s, 'x', color='navy', ms=7, mew=1.6, zorder=3,
                    label='Tv, 1979 start, other regions (a–e)' if j == 0 else None)
            ax.annotate('abcde'[j], (OT[n][0], s), fontsize=8, color='navy', xytext=(3, -9), textcoords='offset points')
        for n, (col, mk, ms, lab) in STY.items():
            if n == SHORT:                                    # 趨勢期間不同（1979–2022），只放在測試圖
                continue
            s, ci, p = IT[n][k]
            ax.errorbar(OT[n][0], s, yerr=ci, fmt=mk, color=col, ms=ms, capsize=3, lw=1.1, mew=1.6,
                        mfc=col if p < 0.05 else 'white', zorder=4, label=lab)
        ax.axhline(0, color='k', lw=0.8)
        ax.set_xlabel('Trend of the subtracted amount c(t), 1979–2024 (gpm decade$^{-1}$)', fontsize=11)
        ax.set_ylabel(unit, fontsize=11)
        ax.grid(ls=':', alpha=0.6)
        ax.set_title(f'({"abcde"[[p_[0] for p_ in PAN].index(k)]}) {title}: 1979–2024 trend', fontsize=13, fontweight='bold',
                     loc='left')
    h_, l_ = axs[0, 0].get_legend_handles_labels()
    ax = axs[1, 2]
    for n in ('paper', 'adj2004', 'adj1992', 'adj1979', 'W&W-type eddy', 'Tropical-relative', 'eddy_ds', 'thick_zonal',
              'Z500_regional', 'Tv_raw'):
        col, mk, ms, lab = STY[n]
        ax.plot(YEARS, OY[n] - (OY[n][0] if n in ('W&W-type eddy', 'Tropical-relative') else 0.0), '-', color=col,
                lw=2.2 if n.startswith('adj') or n == 'paper' else 1.2, label=f'{lab} ({OT[n][0]:+.2f})')
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xlim(1979, 2024)
    ax.set_xlabel('Year', fontsize=11)
    ax.set_ylabel('gpm (relative to Jun–Nov 1979)', fontsize=11)
    ax.grid(ls=':', alpha=0.6)
    ax.legend(fontsize=8.5, loc='upper left', title='trend, gpm decade$^{-1}$', title_fontsize=8.5)
    ax.set_title('(f) Subtracted amount c(t), Jun–Nov mean', fontsize=13, fontweight='bold', loc='left')
    fig.legend(h_, l_, loc='lower center', ncol=7, fontsize=9.5, frameon=False)
    fig.suptitle('WNPSH index trends against the trend of the amount subtracted from Z500 (Z500 − c(t) ≥ 5880 gpm; He-type: ≥ B̄). '
                 'Filled symbols: p$_{eff}$ < 0.05; bars: 95% CI.\nRegions: a ocean only, b surface pressure ≥ 1000 hPa, '
                 'c 0–40°N, d 0–40°N ocean, e unweighted. Numbers next to small circles: polynomial order.', fontsize=12)
    plt.tight_layout(rect=(0, 0.075, 1, 0.94))
    plt.savefig(OUT + 'Revision_offset_sensitivity.png', dpi=200, bbox_inches='tight')
    plt.close()

    # 圖 2：三組測試
    COLS = [('c', 'c(t) trend\n(gpm decade$^{-1}$)'), ('area_all', 'SHAI\n(10$^6$ km$^2$ decade$^{-1}$)'),
            ('west', 'West edge\n(° decade$^{-1}$)'), ('north', 'North edge\n(° decade$^{-1}$)'),
            ('ridge', 'GPH ridge\n(° decade$^{-1}$)')]

    def val(n, k, y1=2024):
        if k != 'c':
            return tr(yv(n, k), y1)
        s, ci, p = tr(OY[n], y1)                              # 擬合曲線是確定性的，不畫信賴區間
        return (s, ci, p) if n in UNSM else (s, np.nan, np.nan)

    fig, axs = plt.subplots(3, 5, figsize=(26, 14))
    for j, (k, lab) in enumerate(COLS):
        ax = axs[0, j]
        v = np.array([val(oname[d_], k) for d_ in ORD])
        ax.errorbar(ORD, v[:, 0], yerr=v[:, 1], fmt='-o', color='tab:blue', ms=6, capsize=3, mfc='white', lw=1.3)
        sig = v[:, 2] < 0.05
        ax.plot(np.array(ORD)[sig], v[sig, 0], 'o', color='tab:blue', ms=6)
        ax.axvline(FIT_DEG, color='tab:blue', ls='--', lw=1, label=f'AIC (1–25): {FIT_DEG}')
        ax.axvline(X['orders_1979'][1], color='tab:purple', ls=':', lw=1.5, label=f"BIC: {X['orders_1979'][1]}")
        if k == 'c':
            s_, ci_, _ = OT['Tv_raw']
            ax.axhspan(s_ - ci_, s_ + ci_, color='0.88', zorder=0, label='unsmoothed 20.3 × Tv: trend ± 95% CI')
            ax.set_ylim(0, s_ + ci_ + 1.2)
        ax.set_xlabel('Polynomial order (1979–2024 fit)')
        ax.set_title(lab, fontsize=12, fontweight='bold')
        if j == 0:
            ax.legend(fontsize=9, loc='lower right')
            ax.set_ylabel('(a) polynomial order', fontsize=12, fontweight='bold')
        ax = axs[1, j]
        v = np.array([val(n, k) for n, _ in REGN])
        if k == 'c':                                          # 區域平均：用未平滑序列的信賴區間
            v[:, 1] = [REG_RAW[n][1] for n, _ in REGN]
            v[:, 2] = [REG_RAW[n][2] for n, _ in REGN]
            ax.text(0.03, 0.05, 'bars: 95% CI of the unsmoothed regional series', transform=ax.transAxes, fontsize=8.5)
        xs = np.arange(len(REGN))
        ax.errorbar(xs, v[:, 0], yerr=v[:, 1], fmt='s', color='navy', ms=7, capsize=3, mfc='white', lw=1.3)
        sig = v[:, 2] < 0.05
        ax.plot(xs[sig], v[sig, 0], 's', color='navy', ms=7)
        ax.set_xticks(xs)
        ax.set_xticklabels(['whole\ndomain', 'ocean', 'p$_s$ ≥\n1000 hPa', '0–40°N', '0–40°N\nocean', 'un-\nweighted'], fontsize=9)
        if j == 0:
            ax.set_ylabel('(b) region of the Tv mean', fontsize=12, fontweight='bold')
        ax = axs[2, j]
        for n in ('ERA5', 'paper', 'adj2004', 'adj1992', 'adj1979', 'W&W-type eddy', 'eddy_ds'):
            col, mk, ms, lab_ = STY[n]
            v = np.array([val(n, k, y1) for y1 in (2020, 2022, 2024)])
            dx = (list(STY).index(n) % 8 - 3.5) * 0.09
            ax.errorbar(np.array([2020, 2022, 2024]) + dx, v[:, 0], yerr=v[:, 1], fmt='-' + mk, color=col, ms=7, capsize=3,
                        mfc='white', lw=1.2, label=lab_)
            sig = v[:, 2] < 0.05
            ax.plot(np.array([2020, 2022, 2024])[sig] + dx, v[sig, 0], mk, color=col, ms=7)
        v = val('Tv79_fit2022', k, 2022)
        ax.errorbar(2022.45, v[0], yerr=v[1], fmt='*', color='tab:cyan', ms=13, capsize=3,
                    mfc='tab:cyan' if v[2] < 0.05 else 'white', label='Tv fit to 1979–2022')
        ax.set_xticks([2020, 2022, 2024])
        ax.set_xlabel('Last year of the trend (from 1979)')
        if j == 0:
            ax.set_ylabel('(c) end year', fontsize=12, fontweight='bold')
            ax.legend(fontsize=8, ncol=2)
        for r in range(3):
            axs[r, j].axhline(0, color='k', lw=0.8)
            axs[r, j].grid(ls=':', alpha=0.6)
    fig.suptitle('Sensitivity of the Tv adjustment (1979 start): (a) polynomial order, (b) region of the Tv domain mean, '
                 '(c) end year. Filled: p$_{eff}$ < 0.05; bars: 95% CI '
                 '(c(t) column: fitted curves are deterministic and carry no bar).', fontsize=13)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    plt.savefig(OUT + 'Revision_offset_sensitivity_tests.png', dpi=200, bbox_inches='tight')
    plt.close()
    print('saved', OUT + 'Revision_offset_sensitivity.png', OUT + 'Revision_offset_sensitivity_tests.png')
