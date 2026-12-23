#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[revision] 各版本的逐時 WNPSH 指標、5880 內雲量 / ω500 / ∂u500/∂y、風場脊線、早晚期 5880 範圍 (2026-12-06)
由 AGU_review/Review_adjust_start_anchor.py 修改。

[第二版] (2026-12-06)
  * g0 = 9.8（逐時檔 hgt500 = z/9.8，直接使用）；WNPSH 範圍一律 Z500 − offset >= 門檻（第一版為 >）
  * 版本見 compare_configs.py：ERA5、paper、paper_w、adj2004、adj1992、adj1979、W&W-type eddy、He-type eddy、
    Tropical-relative，全部在這裡逐時計算（不再沿用 AGU_review 以 g0 = 9.80665、> 5880 算的快取）
  * 重心的五種算法（找出論文與修訂版重心經度趨勢不同的原因）：
      cen    Eq. 7：主連通區塊、權重 (Z − thr)·cosφ（修訂版用的定義）
      main   主連通區塊、單純平均
      all    全部 >= thr 格點、單純平均（論文 Figure 4a 程式讀的 Lon_monthly）
      cos    全部格點、cosφ 加權
      w      全部格點、(Z − thr)·cosφ 加權
  * 風場脊線（500 hPa u = 0 且 ∂u/∂y > 0；交點上下兩列格點都 >= 門檻，即在 5880 範圍內）：
      ridge_wnp      整個 WNP（100–180°E、0–50°N），不用替代等值線；每小時先取各經度的脊線緯度
                     （同一經度有多個交點時取 ∂u/∂y 最大者），再做經度平均 → 月平均
      ridge_w110     同上，只取 110–150°E
      ridge_ncc      國家氣候中心的定義：110–150°E、≥10°N，沒有 5880 時改用 5840（第一版用的定義，保留比較）
      *_mf           由月平均場（Z − offset 的月平均、u500 的月平均）求得的逐月脊線
    逐時序列與各經度的月平均脊線另存 compare/Revision_wind_ridge_WNP.nc
  * 雲量只用總雲量 tcc（OLR 受全球變暗影響，不用）

  逐時計算 → 月平均 → 6–11 月年平均：
    SHAI（全部 >= 5880 格點面積 = 原稿定義；主連通區塊面積）、重心（五種）、主區塊西緣、北緣
    （分析時改用所有 >= 5880 格點中最北的格點，Revision_north_allcells.py）
    總雲量 tcc（區域內、邊緣帶 5880–5900 gpm、減去同年 WNP 平均）
    ω500（月平均場）與 ∂u500/∂y（逐時 u500）在區域內的平均與在 Eq. 7 重心的值
    風場脊線（上述各定義）與 GPH 脊線（與 WNPSH_ridge_lat_1979_2024.py 相同的演算法）
    5880 出現頻率（每月中 Z' >= 5880 的時數比例）→ 早期 1979–2001 與晚期 2002–2024 的分布與差異 (R1.4)
  趨勢：OLS + 殘差 lag-1 自相關的有效自由度 (Santer et al. 2000)，95% CI。

用法：REV_NPROC=24 python Revision_hourly_configs.py [--recompute] [--compute-only] [--test=月份索引]
      （--compute-only：只計算並存快取；分析需要 compare/Revision_north_allcells.npz）
輸出：compare/Revision_hourly_configs.npz（快取）、.txt、_SHAI.png、_centroid.png、_cloud.png、_omega_dudy.png、
      _wind_ridge.png、_early_late.png；compare/Revision_wind_ridge_WNP.nc
"""
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import sys  # noqa: E402
import warnings  # noqa: E402
import numpy as np  # noqa: E402
import netCDF4 as nc  # noqa: E402
from multiprocessing import Pool  # noqa: E402

sys.path.insert(0, '/Dellwork4/cwuchiu/AGU_revision/review')
import review_base as ru  # noqa: E402
import compare_configs as cc  # noqa: E402

N_WORKERS = min(int(os.environ.get('REV_NPROC', '24')), 32)
REV = cc.REV
OUT = cc.OUT
os.makedirs(OUT, exist_ok=True)
CACHE = OUT + 'Revision_hourly_configs.npz'
TXT = OUT + 'Revision_hourly_configs.txt'
RIDGE_NC = OUT + 'Revision_wind_ridge_WNP.nc'
SHAI = 'SHAI_km2_HGT_Lon_Lat_1979_2024_monthly_hourly_'
CLOUD_DIR = '/Dellwork4/cwuchiu/tcc_nc/'
EDGE, NCC_FALLBACK = 20.0, 40.0
HGT_SCALE = np.float32(ru.HGT_SCALE)
Y_M = np.deg2rad(ru.LAT) * ru.R_EARTH_KM * 1000.0
HOUR_IN_YEAR = {6: 0, 7: 720, 8: 1464, 9: 2208, 10: 2928, 11: 3672}
STARTS, LENGTHS = ru.hourly_month_starts()
NT = int(LENGTHS.sum())
NLAT, NLON = len(ru.LAT), len(ru.LON)

CFG = cc.CFG
CFG_MAIN = cc.CFG_MAIN
OFF, THR, INFO, DESC = cc.build()
COL, MK = cc.COL, cc.MK
NC_ = len(CFG)
OFF_ARR = np.stack([OFF[c] for c in CFG]).astype(np.float32)
THR_ARR = np.array([THR[c] for c in CFG], dtype=np.float32)

# region_stats 的鍵 → 本程式的鍵
STAT = {'area_all': 'area_all', 'area_main': 'area_main', 'cen_lon': 'centroid_lon', 'cen_lat': 'centroid_lat',
        'main_lon': 'main_lon', 'main_lat': 'main_lat', 'lon_all': 'plain_lon', 'lat_all': 'plain_lat',
        'cos_lon': 'cos_lon', 'cos_lat': 'cos_lat', 'w_lon': 'w_lon', 'w_lat': 'w_lat',
        'west': 'west', 'north': 'north'}
HKEYS = list(STAT) + ['tcc_in', 'tcc_edge', 'w_in', 'w_edge', 'w_cen', 'dudy_in', 'dudy_cen',
                      'ridge_wnp', 'wnp_missing', 'wnp_cover', 'wnp_lt10', 'ridge_w110',
                      'ridge_ncc', 'ncc_fallback', 'ncc_missing', 'ridge_gph']
MKEYS = ['ridge_wnp_mf', 'ridge_w110_mf', 'ridge_ncc_mf']
KEYS = HKEYS + MKEYS
IK = {k: i for i, k in enumerate(KEYS)}
GKEYS = ['ridge_wind_110_150', 'ridge_wind_100_180', 'tcc_dom']
IG = {k: i for i, k in enumerate(GKEYS)}
RKEYS = ['ridge_wnp', 'ridge_w110', 'ridge_ncc']                   # 另存逐時序列
CEN_DEFS = [('cen', 'Eq. 7: main comp.,\n(Z−thr)·cosφ'), ('main', 'main comp.,\nplain mean'),
            ('all', 'all cells, plain mean\n(paper Fig. 4a code)'), ('cos', 'all cells,\ncosφ-weighted'),
            ('w', 'all cells,\n(Z−thr)·cosφ')]
CEN_KEY = {'lon': {'cen': 'cen_lon', 'main': 'main_lon', 'all': 'lon_all', 'cos': 'cos_lon', 'w': 'w_lon'},
           'lat': {'cen': 'cen_lat', 'main': 'main_lat', 'all': 'lat_all', 'cos': 'cos_lat', 'w': 'w_lat'}}
RIDGE_DEFS = [('ridge_wnp', 'wind ridge ≥5880,\n100–180°E (hourly)'),
              ('ridge_wnp_mf', 'wind ridge ≥5880,\n100–180°E (monthly field)'),
              ('ridge_w110', 'wind ridge ≥5880,\n110–150°E (hourly)'),
              ('ridge_w110_mf', 'wind ridge ≥5880,\n110–150°E (monthly field)'),
              ('ridge_ncc', 'NCC: 110–150°E, ≥10°N,\n5840 fallback (hourly)'),
              ('ridge_ncc_mf', 'NCC (monthly field)'),
              ('ridge_gph', 'GPH ridge\n(paper algorithm)')]

# ω500 月平均（逐時資料尚未下載）
W_MON = np.full((ru.NM, NLAT, NLON), np.nan, dtype=np.float32)
with nc.Dataset(ru.W_FILE) as d:
    d.set_auto_mask(False)
    jlat, jlon = ru.wnp_subset_index(np.array(d.variables['latitude'][:]), np.array(d.variables['longitude'][:]))
    k500 = int(np.where(np.isclose(np.array(d.variables['pressure_level'][:]), 500))[0][0])
    tv_ = d.variables['valid_time']
    for it, t in enumerate(nc.num2date(tv_[:], tv_.units)):
        if 6 <= t.month <= 11 and ru.YEARS[0] <= t.year <= ru.YEARS[-1]:
            W_MON[ru.month_index(t.year, t.month)] = d.variables['w'][it, k500, jlat[0]:jlat[-1] + 1,
                                                                       jlon[0]:jlon[-1] + 1]
assert np.isfinite(W_MON).all()

# ============================== 風場脊線 ==============================
LA = ru.LAT[::-1].astype(np.float32)                # 由南往北
LA0, LA1 = LA[:-1], LA[1:]
ROWS_5_45 = (LA0 >= 5.0) & (LA1 <= 45.0)
ROWS_GE10 = LA0 >= 10.0
BAND_110_150 = (ru.LON >= 110.0) & (ru.LON <= 150.0)
BAND_ALL = np.ones(NLON, dtype=bool)


def crossings(U):
    """U (T, nlat, nlon)，緯度由北往南。由南往北相鄰兩列 u 由負轉為非負之處：交點、∂u（上列 − 下列）、交點緯度"""
    uu = U[:, ::-1, :]
    u0, u1 = uu[:, :-1, :], uu[:, 1:, :]
    du = u1 - u0
    cross = (u0 < 0) & (u1 >= 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        latc = LA0[None, :, None] + (-u0) * (LA1 - LA0)[None, :, None] / du
    return cross, du, latc


def inside(F, thr):
    """交點上下兩列都 >= thr（在 WNPSH 範圍內）"""
    Ff = F[:, ::-1, :]
    return (Ff[:, :-1, :] >= thr) & (Ff[:, 1:, :] >= thr)


def pick(ok, du, latc):
    """每個 (時間, 經度)：符合條件的 u = 0 交點中 ∂u/∂y 最大者的緯度；沒有則 NaN"""
    sc = np.where(ok, du, -np.inf)
    k = sc.argmax(axis=1)[:, None, :]
    has = np.isfinite(np.take_along_axis(sc, k, axis=1)[:, 0, :])
    return np.where(has, np.take_along_axis(latc, k, axis=1)[:, 0, :], np.nan)


def band_mean(col, band, min_frac):
    v = col[:, band]
    frac = np.isfinite(v).mean(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        m = np.nanmean(v, axis=1)
    m[frac < max(min_frac, 1e-9)] = np.nan
    return m


def ncc_ridge(F, cross, du, latc, thr):
    ok = cross & inside(F, thr) & ROWS_GE10[None, :, None] & BAND_110_150[None, None, :]
    return band_mean(pick(ok, du, latc), BAND_110_150, 0.0)


def wmean(field, wt):
    s = wt.sum(axis=(1, 2))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(s > 0, (field * wt).sum(axis=(1, 2)) / s, np.nan)


def sample(field, lon, lat):
    out = np.full(len(lon), np.nan)
    ok = np.isfinite(lon) & np.isfinite(lat)
    i = np.clip(np.rint((ru.LAT[0] - lat[ok]) / 0.25).astype(int), 0, NLAT - 1)
    j = np.clip(np.rint((lon[ok] - ru.LON[0]) / 0.25).astype(int), 0, NLON - 1)
    out[ok] = field[np.where(ok)[0], i, j] if field.ndim == 3 else field[i, j]
    return out


# ============================== 逐月計算 ==============================
def month_worker(idx):
    y, mo = int(ru.YEARS[idx // 6]), int(ru.MONTHS[idx % 6])
    s0, nh = int(STARTS[idx]), int(LENGTHS[idx])
    with nc.Dataset(ru.TV_FILE) as d:
        Z = np.asarray(d.variables['hgt500'][s0:s0 + nh], dtype=np.float32) * HGT_SCALE
    with nc.Dataset(ru.UV500_FILE) as d:
        U = np.asarray(d.variables['U'][s0:s0 + nh], dtype=np.float32)
    h0 = HOUR_IN_YEAR[mo]
    with nc.Dataset(CLOUD_DIR + f'tcc_{y}.nc') as d:
        tcc_v = d.variables['tcc']
        assert tcc_v.shape[0] == ru.HOURS_PER_YEAR
        TCC = np.asarray(tcc_v[h0:h0 + nh], dtype=np.float32) * 100.0
        t0 = nc.num2date(d.variables['valid_time'][h0], d.variables['valid_time'].units)
        assert (t0.year, t0.month, t0.day, t0.hour) == (y, mo, 1, 0), t0
    W = W_MON[idx]
    DUDY = np.gradient(U, Y_M, axis=1).astype(np.float32)
    A = ru.AREA.astype(np.float32)
    cross, du, latc = crossings(U)
    Zm, Um = Z.mean(axis=0), U.mean(axis=0)
    cross_m, du_m, latc_m = crossings(Um[None])

    G = np.full(len(GKEYS), np.nan)
    col = pick(cross & ROWS_5_45[None, :, None], du, latc)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        G[IG['ridge_wind_110_150']] = np.nanmean(band_mean(col, BAND_110_150, 0.5))
        G[IG['ridge_wind_100_180']] = np.nanmean(band_mean(col, BAND_ALL, 0.5))
    G[IG['tcc_dom']] = wmean(TCC, np.broadcast_to(A, Z.shape)).mean()

    S = np.full((NC_, len(KEYS)), np.nan)
    freq = np.zeros((NC_, NLAT, NLON), dtype=np.float32)
    RH = np.full((NC_, len(RKEYS), nh), np.nan, dtype=np.float32)
    RL = np.full((NC_, 2, NLON), np.nan, dtype=np.float32)
    for ic in range(NC_):
        thr = float(THR_ARR[ic])
        F = Z - OFF_ARR[ic, idx]
        mask = F >= thr
        freq[ic] = mask.mean(axis=0)
        wt = mask * A
        edge = (mask & (F <= thr + EDGE)) * A
        h = {k: np.full(nh, np.nan) for k in HKEYS}
        for t in range(nh):
            st = ru.region_stats(F[t], thr)
            for k, ks in STAT.items():
                h[k][t] = st[ks]
        h['tcc_in'], h['tcc_edge'] = wmean(TCC, wt), wmean(TCC, edge)
        h['w_in'], h['w_edge'] = wmean(W[None], wt), wmean(W[None], edge)
        h['dudy_in'] = wmean(DUDY, wt)
        h['w_cen'] = sample(W, h['cen_lon'], h['cen_lat'])
        h['dudy_cen'] = sample(DUDY, h['cen_lon'], h['cen_lat'])
        # 風場脊線：整個 WNP、門檻內，無替代等值線
        colw = pick(cross & inside(F, thr), du, latc)               # (nh, nlon)
        valid = np.isfinite(colw)
        nval = valid.sum(axis=1)
        h['ridge_wnp'] = band_mean(colw, BAND_ALL, 0.0)
        h['wnp_missing'] = (nval == 0).astype(float)
        h['wnp_cover'] = nval / NLON
        with np.errstate(invalid='ignore', divide='ignore'):
            h['wnp_lt10'] = np.where(nval > 0, (valid & (colw < 10.0)).sum(axis=1) / nval, np.nan)
        h['ridge_w110'] = band_mean(colw, BAND_110_150, 0.0)
        # 國家氣候中心的定義（110–150°E、≥10°N，沒有時改用 thr − 40）
        r = ncc_ridge(F, cross, du, latc, thr)
        miss = ~np.isfinite(r)
        h['ncc_fallback'] = miss.astype(float)
        if miss.any():
            r[miss] = ncc_ridge(F[miss], cross[miss], du[miss], latc[miss], thr - NCC_FALLBACK)
        h['ncc_missing'] = (~np.isfinite(r)).astype(float)
        h['ridge_ncc'] = r
        h['ridge_gph'] = ru.ridge_lat_tracked(F, thr)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            for k in HKEYS:
                S[ic, IK[k]] = np.nanmean(h[k])
            RL[ic, 0] = np.nanmean(colw, axis=0)
        # 月平均場的脊線
        Fm = (Zm - OFF_ARR[ic, idx])[None]
        colm = pick(cross_m & inside(Fm, thr), du_m, latc_m)
        S[ic, IK['ridge_wnp_mf']] = band_mean(colm, BAND_ALL, 0.0)[0]
        S[ic, IK['ridge_w110_mf']] = band_mean(colm, BAND_110_150, 0.0)[0]
        rm = ncc_ridge(Fm, cross_m, du_m, latc_m, thr)
        if not np.isfinite(rm[0]):
            rm = ncc_ridge(Fm, cross_m, du_m, latc_m, thr - NCC_FALLBACK)
        S[ic, IK['ridge_ncc_mf']] = rm[0]
        RL[ic, 1] = colm[0]
        for j, k in enumerate(RKEYS):
            RH[ic, j] = h[k]
    fields = dict(tcc=TCC.mean(axis=0), z=Zm)
    print(f'  {y}-{mo:02d} done', flush=True)
    return S, G, freq, fields, RH, RL


def run_all():
    with Pool(N_WORKERS) as pool:
        res = pool.map(month_worker, range(ru.NM), chunksize=1)
    S = np.stack([r[0] for r in res])                       # (NM, NC, NK)
    G = np.stack([r[1] for r in res])                       # (NM, NG)
    freq = np.stack([r[2] for r in res])                    # (NM, NC, nlat, nlon)
    fld = {k: np.stack([r[3][k] for r in res]) for k in ('tcc', 'z')}
    RH = np.concatenate([r[4] for r in res], axis=2)        # (NC, 3, NT)
    RL = np.stack([r[5] for r in res], axis=1)              # (NC, NM, 2, nlon)
    assert RH.shape[2] == NT
    return S, G, freq, fld, RH, RL


def time_stamps():
    """逐時檔每個時間的 YYYYMMDDHH（UTC），長度 202032"""
    out = []
    for y in ru.YEARS:
        for m in ru.MONTHS:
            for dd in range(1, ru.DAYS_IN_MONTH[m] + 1):
                for hh in range(24):
                    out.append(((y * 100 + m) * 100 + dd) * 100 + hh)
    return np.array(out, dtype=np.int64)


def save_ridge_nc(S, RH, RL):
    with nc.Dataset(RIDGE_NC, 'w', format='NETCDF4') as d:
        d.createDimension('config', NC_)
        d.createDimension('time', NT)
        d.createDimension('month', ru.NM)
        d.createDimension('lon', NLON)
        v = d.createVariable('time', 'i8', ('time',))
        v[:] = time_stamps()
        v.long_name = 'YYYYMMDDHH (UTC), Jun-Nov 1979-2024'
        d.createVariable('year', 'i4', ('month',))[:] = np.repeat(ru.YEARS, 6)
        d.createVariable('calendar_month', 'i4', ('month',))[:] = np.tile(ru.MONTHS, ru.NY)
        v = d.createVariable('lon', 'f4', ('lon',))
        v[:] = ru.LON
        v.units = 'degrees_east'
        v = d.createVariable('threshold', 'f8', ('config',))
        v[:] = THR_ARR
        v.units = 'gpm'
        v = d.createVariable('offset_gpm', 'f4', ('config', 'month'))
        v[:] = OFF_ARR
        v.description = 'monthly constant subtracted from Z500 (z/9.8) before applying the threshold'
        desc = {'ridge_wnp': 'u500 = 0 with du/dy > 0 inside Z500 - offset >= threshold (both adjacent rows), '
                             '100-180E, 0-50N, no fallback contour; per longitude the crossing with the largest du/dy, '
                             'then the mean over longitudes',
                'ridge_w110': 'as ridge_wnp but averaged over 110-150E only',
                'ridge_ncc': 'NCC definition: 110-150E, north of 10N, inside the threshold contour; threshold - 40 gpm '
                             'when there is none'}
        for j, k in enumerate(RKEYS):
            v = d.createVariable(k + '_hourly', 'f4', ('config', 'time'), zlib=True, complevel=4)
            v[:] = RH[:, j]
            v.units = 'degrees_north'
            v.description = desc[k] + '; NaN when no ridge'
        for k in ('ridge_wnp', 'ridge_w110', 'ridge_ncc'):
            v = d.createVariable(k + '_monthly', 'f4', ('config', 'month'))
            v[:] = S[:, :, IK[k]].T
            v.units = 'degrees_north'
            v.description = 'monthly mean of the hourly series (hours without a ridge excluded)'
        for k in ('ridge_wnp_mf', 'ridge_w110_mf', 'ridge_ncc_mf'):
            v = d.createVariable(k.replace('_mf', '_monthly_field'), 'f4', ('config', 'month'))
            v[:] = S[:, :, IK[k]].T
            v.units = 'degrees_north'
            v.description = 'from the monthly-mean Z500 - offset and monthly-mean u500'
        for k, dsc in (('wnp_missing', 'fraction of hours with no ridge anywhere in 100-180E'),
                       ('wnp_cover', 'mean fraction of 100-180E longitudes with a ridge'),
                       ('ncc_fallback', 'fraction of hours using the fallback contour (NCC)')):
            v = d.createVariable(k + '_monthly', 'f4', ('config', 'month'))
            v[:] = S[:, :, IK[k]].T
            v.description = dsc
        v = d.createVariable('ridge_lon_monthly', 'f4', ('config', 'month', 'lon'))
        v[:] = RL[:, :, 0]
        v.units = 'degrees_north'
        v.description = 'per-longitude ridge_wnp latitude, monthly mean of the hourly values (NaN: no ridge in that month)'
        v = d.createVariable('ridge_lon_monthly_field', 'f4', ('config', 'month', 'lon'))
        v[:] = RL[:, :, 1]
        v.units = 'degrees_north'
        v.description = 'per-longitude ridge latitude from the monthly-mean fields'
        d.configs = ','.join(CFG)
        d.gravity_for_gpm = 9.8
        d.note = ('Hourly ERA5 Z500 (Tvbar_hourly.nc, z/9.8) and u500 (UV_hourly_500.nc), Jun-Nov 1979-2024. '
                  'Configurations: see compare_configs.py')
    print('saved', RIDGE_NC)


def check_case_files(S):
    """與各設定 calc_hourly_WNPSH.py 的逐月指標核對"""
    pairs = (('area_all', 'SHAI_monthly'), ('area_main', 'SHAI_main_monthly'), ('cen_lon', 'centroid_lon_monthly'),
             ('cen_lat', 'centroid_lat_monthly'), ('main_lon', 'main_plain_lon_monthly'), ('lon_all', 'Lon_monthly'),
             ('cos_lon', 'cos_lon_monthly'), ('w_lon', 'weighted_lon_monthly'), ('west', 'west_main_monthly'),
             ('north', 'north_main_monthly'))
    files = {'ERA5': REV + 'adj2004/' + SHAI + 'ERA5.nc'}
    files.update({c: REV + c + '/' + SHAI + 'adjust_mean_2004.nc' for c in cc.TV_CASES})
    for c, fn in files.items():
        if not os.path.exists(fn):
            print('check: missing', fn)
            continue
        with nc.Dataset(fn) as d:
            for k, v in pairs:
                if v not in d.variables:
                    continue
                ref = np.asarray(d.variables[v][:], dtype=float).ravel()
                print(f'check {c:<8} {k:<9} vs {v:<24} max |diff| = '
                      f'{np.nanmax(np.abs(S[:, CFG.index(c), IK[k]] - ref)):.4g}')


# ============================== 統計與輸出 ==============================
def trend_line(y):
    s, b, p, ci = ru.trend_eff(ru.YEARS, y)
    return s * 10, ci * 10, p, b


def fmt(s, ci, p, nd=2):
    return f'{s:+.{nd}f} ± {ci:.{nd}f} (p={p:.2g})'


def analyse(S, G, freq, fld, RH, RL):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    from scipy import stats
    pc = ccrs.PlateCarree()
    late = ru.is_late(ru.YEARS)
    Y = {c: {k: ru.yearly_mean(S[:, ic, IK[k]]) for k in KEYS} for ic, c in enumerate(CFG)}
    for c in CFG:
        for k in ('area_all', 'area_main'):
            Y[c][k] = Y[c][k] / 1e6                         # 10^6 km²
        for k in ('dudy_in', 'dudy_cen'):
            Y[c][k] = Y[c][k] * 1e6                         # 10^-6 s^-1
        for k in ('w_in', 'w_edge', 'w_cen'):
            Y[c][k] = Y[c][k] * 100.0                       # 10^-2 Pa s^-1
    GY = {k: ru.yearly_mean(G[:, IG[k]]) for k in GKEYS}
    for c in CFG:
        Y[c]['tcc_in_rel'] = Y[c]['tcc_in'] - GY['tcc_dom']
        Y[c]['tcc_edge_rel'] = Y[c]['tcc_edge'] - GY['tcc_dom']
    lines = []
    P = lines.append
    P('Versions (offset subtracted uniformly from Z500 = z/9.8 each month; WNPSH = Z500 − offset ≥ threshold):')
    for c in CFG:
        o = ru.yearly_mean(OFF[c])
        P(f'  {c:<18} thr {THR[c]:7.1f}  {DESC[c]:<70} mean offset 1979–2001 {o[~late].mean():+6.2f}, '
          f'2002–2024 {o[late].mean():+6.2f}, 2024 − 1979 {o[-1] - o[0]:+6.2f} gpm')
    for c in cc.TV_CASES:
        ci_ = INFO[c]
        P(f"  {c}: deg {ci_['deg']}, start {ci_['start']}, ref = {ci_['ref']:+.4f} K (fit[0] = {ci_['fit'][0]:+.4f} K)")
    P('')
    P('Trends 1979–2024 per decade (± 95% CI, effective-dof p; * p < 0.05). Hourly indices → monthly → Jun–Nov yearly means.')

    def table(title, keys, unit_note, cfgs=CFG):
        P(f'--- {title} [{unit_note}]')
        P(f"{'version':<19}" + ''.join(f'{k:>34}' for k in keys))
        for c in cfgs:
            row = f'{c:<19}'
            for k in keys:
                s, ci, p, _ = trend_line(Y[c][k])
                row += f'{fmt(s, ci, p, 3) + ("*" if p < 0.05 else " "):>34}'
            P(row)
        for c in cfgs:
            P(f"{'mean ' + c:<23}" + ''.join(f"{np.nanmean(Y[c][k]):>30.3f}" for k in keys))

    table('SHAI', ['area_all', 'area_main'], '10^6 km² per decade; area_all = all ≥5880 cells (paper SHAI)')
    table('centroid longitude, five definitions', [CEN_KEY['lon'][k] for k, _ in CEN_DEFS],
          '° per decade; cen = Eq. 7 (main comp., (Z−thr)cosφ); main = main comp. plain mean; '
          'lon_all = all cells plain mean (paper Fig. 4a code); cos = all cells cosφ; w = all cells (Z−thr)cosφ')
    table('centroid latitude, five definitions', [CEN_KEY['lat'][k] for k, _ in CEN_DEFS], '° per decade')
    table('edges', ['west', 'north'], '° per decade; west = main component, north = northernmost ≥5880 cell')
    table('total cloud cover', ['tcc_in', 'tcc_edge', 'tcc_in_rel', 'tcc_edge_rel'],
          "% per decade; edge = 5880 ≤ Z' ≤ 5900; *_rel = minus the WNP (100–180°E, 0–50°N) mean of the same year")
    table('omega500 (monthly field)', ['w_in', 'w_edge', 'w_cen'], '10^-2 Pa s-1 per decade')
    table('du500/dy (hourly)', ['dudy_in', 'dudy_cen'], '10^-6 s-1 per decade')
    table('wind ridge inside the threshold contour, no fallback', ['ridge_wnp', 'ridge_wnp_mf', 'ridge_w110',
                                                                   'ridge_w110_mf'],
          '° per decade; wnp = 100–180°E, w110 = 110–150°E; _mf = from monthly-mean fields')
    table('other ridges', ['ridge_ncc', 'ridge_ncc_mf', 'ridge_gph'],
          '° per decade; NCC = 110–150°E, ≥10°N, 5840 fallback; GPH = paper algorithm')
    for k, lab in (('ridge_wind_110_150', 'u500 = 0 line (∂u/∂y > 0), 110–150°E, 5–45°N, no 5880 restriction'),
                   ('ridge_wind_100_180', 'u500 = 0 line (∂u/∂y > 0), 100–180°E, 5–45°N, no 5880 restriction')):
        s, ci, p, _ = trend_line(GY[k])
        P(f'  {lab}: {fmt(s, ci, p, 3)}, mean {np.nanmean(GY[k]):.2f}°N')
    P('--- wind-ridge diagnostics (1979–2024 mean): hours with no ridge in 100–180°E, mean fraction of 100–180°E '
      'longitudes with a ridge, share of ridge points south of 10°N, months (of 276) without a monthly-field ridge '
      '(100–180°E / 110–150°E; these months are left out of the Jun–Nov mean); NCC fallback / missing')
    for c in CFG:
        ic = CFG.index(c)
        n_mf = int(np.sum(~np.isfinite(S[:, ic, IK['ridge_wnp_mf']])))
        n_mf110 = int(np.sum(~np.isfinite(S[:, ic, IK['ridge_w110_mf']])))
        P(f"  {c:<18} no ridge {np.nanmean(S[:, ic, IK['wnp_missing']]):.4f}, cover "
          f"{np.nanmean(S[:, ic, IK['wnp_cover']]):.3f}, south of 10°N {np.nanmean(S[:, ic, IK['wnp_lt10']]):.4f}, "
          f"no monthly-field ridge {n_mf} / {n_mf110} months; "
          f"NCC fallback {np.nanmean(S[:, ic, IK['ncc_fallback']]):.3f}, missing {np.nanmean(S[:, ic, IK['ncc_missing']]):.3f}")
    P('--- wind ridge (100–180°E, ≥5880) trend by calendar month, ° per decade: hourly-based / monthly-field (* p < 0.05)')
    P(f"{'version':<19}" + ''.join(f'{m:>20}' for m in ('Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov')))
    for c in CFG_MAIN:
        ic = CFG.index(c)
        row = f'{c:<19}'
        for m in range(6):
            a = trend_line(S[m::6, ic, IK['ridge_wnp']])
            b = trend_line(S[m::6, ic, IK['ridge_wnp_mf']])
            row += f'{a[0]:>+8.2f}{"*" if a[2] < 0.05 else " "}/{b[0]:+.2f}{"*" if b[2] < 0.05 else " ":<4}'
        P(row)
    P('--- yearly correlations among ridge definitions, r (detrended r)')
    for c in CFG_MAIN:
        row = []
        for k in ('ridge_wnp_mf', 'ridge_w110', 'ridge_ncc', 'ridge_gph'):
            r1, _ = ru.corr(Y[c]['ridge_wnp'], Y[c][k])
            r2, _ = ru.corr(Y[c]['ridge_wnp'], Y[c][k], detrend=True)
            row.append(f'wnp~{k.replace("ridge_", "")} {r1:.2f} ({r2:.2f})')
        P(f'  {c:<10} ' + ';  '.join(row))
    s, ci, p, _ = trend_line(GY['tcc_dom'])
    P(f"--- WNP (100–180°E, 0–50°N) mean total cloud cover: {fmt(s, ci, p, 3)} % per decade, "
      f"mean {np.nanmean(GY['tcc_dom']):.1f} %")
    P('--- climatology (1979–2024 mean): total cloud cover inside 5880 and at the edge band')
    for c in CFG:
        P(f"  {c:<18} tcc in {np.nanmean(Y[c]['tcc_in']):5.1f} %, edge {np.nanmean(Y[c]['tcc_edge']):5.1f} %")
    P('--- early (1979–2001) → late (2002–2024) mean positions (Eq. 7 centroid, main-component west edge, '
      'northernmost-cell north edge, wind ridge 100–180°E) and SHAI; Welch t-test p')
    kk = ('cen_lon', 'cen_lat', 'west', 'north', 'ridge_wnp', 'area_all')
    for c in CFG:
        e = {k: np.nanmean(Y[c][k][~late]) for k in kk}
        l_ = {k: np.nanmean(Y[c][k][late]) for k in kk}
        tt = {k: stats.ttest_ind(Y[c][k][late], Y[c][k][~late], equal_var=False, nan_policy='omit').pvalue for k in kk}
        P(f"  {c:<18} centroid {e['cen_lon']:.2f}°E {e['cen_lat']:.2f}°N → {l_['cen_lon']:.2f}°E {l_['cen_lat']:.2f}°N "
          f"(Δlon {l_['cen_lon'] - e['cen_lon']:+.2f}, p={tt['cen_lon']:.2g}; Δlat {l_['cen_lat'] - e['cen_lat']:+.2f}, "
          f"p={tt['cen_lat']:.2g}); west {l_['west'] - e['west']:+.2f}° (p={tt['west']:.2g}); "
          f"north {l_['north'] - e['north']:+.2f}° (p={tt['north']:.2g}); "
          f"wind ridge {l_['ridge_wnp'] - e['ridge_wnp']:+.2f}° (p={tt['ridge_wnp']:.2g}); "
          f"SHAI {l_['area_all'] - e['area_all']:+.3f} (p={tt['area_all']:.2g})")
    txt = '\n'.join(lines)
    print(txt)
    with open(TXT, 'w') as f:
        f.write(txt + '\n')

    # ---------- 共用 ----------
    lab_c = {c: cc.short(c, INFO) for c in CFG}

    def series(ax, key, ylabel, title, cfgs=CFG_MAIN, extra=None, loc='best'):
        for c in cfgs:
            y = Y[c][key]
            s, ci, p, b = trend_line(y)
            ax.plot(ru.YEARS, y, '-o', ms=2.5, lw=1.3, color=COL[c],
                    label=f'{lab_c[c]}: {s:+.2f} ± {ci:.2f} /10 yr (p={p:.2g})')
            ax.plot(ru.YEARS, s / 10 * ru.YEARS + b, '--', lw=1.0, color=COL[c])
        if extra:
            for name, y, col in extra:
                s, ci, p, b = trend_line(y)
                ax.plot(ru.YEARS, y, '-s', ms=2.5, lw=1.3, color=col,
                        label=f'{name}: {s:+.2f} ± {ci:.2f} /10 yr (p={p:.2g})')
                ax.plot(ru.YEARS, s / 10 * ru.YEARS + b, '--', lw=1.0, color=col)
        ax.set_xlim(1979, 2024)
        ax.set_xlabel('Year', fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.grid(ls=':', alpha=0.6)
        ax.legend(fontsize=8, loc=loc)
        ax.set_title(title, fontsize=13, fontweight='bold', loc='left')

    def trend_points(ax, items, cfgs, ylabel, title):
        """items: [(key, 標籤)]；每組內各版本的趨勢 ± 95% CI（實心：p < 0.05）"""
        n = len(cfgs)
        for i, (k, _) in enumerate(items):
            for j, c in enumerate(cfgs):
                s, ci, p, _ = trend_line(Y[c][k])
                x = i + (j - (n - 1) / 2) * 0.8 / n
                ax.errorbar(x, s, yerr=ci, fmt=MK[c], color=COL[c], ms=7, capsize=3, lw=1.5, mew=1.5,
                            mfc=COL[c] if p < 0.05 else 'white', label=lab_c[c] if i == 0 else None)
        ax.axhline(0, color='k', lw=0.8)
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels([t for _, t in items], fontsize=9.5)
        ax.set_xlim(-0.6, len(items) - 0.4)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.grid(axis='y', ls=':', alpha=0.6)
        ax.legend(fontsize=8.5, ncol=2, title='filled: p$_{eff}$ < 0.05', title_fontsize=8)
        ax.set_title(title, fontsize=13, fontweight='bold', loc='left')

    zy = ru.yearly_mean(fld['z'])                           # (46, nlat, nlon)
    z_e, z_l = zy[~late].mean(0), zy[late].mean(0)
    off_y = {c: ru.yearly_mean(OFF[c]) for c in CFG}

    def contours(ax, cfgs=('ERA5', 'adj2004', 'adj1992', 'adj1979')):
        for c in cfgs:
            for zz, o, ls in ((z_e, off_y[c][~late].mean(), '--'), (z_l, off_y[c][late].mean(), '-')):
                ax.contour(ru.LON, ru.LAT, zz - o, levels=[THR[c]], colors=COL[c], linewidths=1.5,
                           linestyles=ls, transform=pc)

    def trend_map(ax, field_y, scale, levels, cmap, label, title):
        s, p = ru.trend_map_eff(field_y, ru.YEARS)
        cf = ax.contourf(ru.LON, ru.LAT, s * 10 * scale, levels=levels, cmap=cmap, extend='both', transform=pc)
        ru.stipple(ax, p)
        ru.setup_map(ax)
        plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.08, shrink=0.92, label=label)
        ax.set_title(title, fontsize=13, fontweight='bold', loc='left')

    dec = ru.YEARS[0] + np.arange(ru.NM) // 6 + (np.arange(ru.NM) % 6 + 6 - 0.5) / 12.0

    # ---------- 圖 1：調整量與 SHAI ----------
    fig, axs = plt.subplots(2, 2, figsize=(18, 11))
    ax = axs[0, 0]
    for c in ('adj1979', 'adj1992', 'adj2004'):
        ci_ = INFO[c]
        i0 = ru.month_index(ci_['start'], 6)
        ax.plot(dec[i0:], ci_['tv'], color=COL[c], lw=0.9, alpha=0.5,
                label=f"Tv anomaly, area-weighted (base {ci_['start']}–2024)")
        ax.plot(dec[i0:], ci_['fit'], color=COL[c], lw=2.2, label=f"deg-{ci_['deg']} fit, {ci_['start']}–2024")
        ax.hlines(ci_['ref'], dec[i0], dec[i0 + 5], color=COL[c], lw=5,
                  label=f"ref: observed Jun–Nov {ci_['start']} mean")
    ax.set_xlim(1979, 2025)
    ax.set_ylabel('Tv anomaly (K)', fontsize=12)
    ax.grid(ls=':', alpha=0.6)
    ax.legend(fontsize=8, loc='upper left', ncol=2)
    ax.set_title('(a) Area-weighted Tv anomaly, polynomial fits and references', fontsize=13, fontweight='bold',
                 loc='left')
    ax = axs[0, 1]
    for c in ('paper', 'paper_w', 'adj2004', 'adj1992', 'adj1979'):
        ax.plot(dec, OFF[c], color=COL[c], lw=1.8, label=f'{c}: {DESC[c]}')
    ax.plot(dec, OFF['W&W-type eddy'], color=COL['W&W-type eddy'], lw=0.9,
            label='eddy background B − B̄ (0–40°N zonal mean; W&W- and He-type)')
    ax.plot(dec, OFF['Tropical-relative'], color=COL['Tropical-relative'], lw=0.9,
            label='eddy background T − T̄ (20°S–20°N zonal mean)')
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xlim(1979, 2025)
    ax.set_ylabel('Offset subtracted from Z500 (gpm)', fontsize=12)
    ax.grid(ls=':', alpha=0.6)
    ax.legend(fontsize=7.5, loc='upper left')
    ax.set_title('(b) Monthly offsets: Tv adjustment 20.3·(fit − ref) and eddy backgrounds', fontsize=13,
                 fontweight='bold', loc='left')
    series(axs[1, 0], 'area_all', 'SHAI (10$^{6}$ km$^{2}$)', '(c) SHAI: all Z500 ≥ 5880 gpm cells (paper definition)',
           loc='upper left')
    series(axs[1, 1], 'area_main', 'Main-component area (10$^{6}$ km$^{2}$)', '(d) Main connected component area',
           loc='upper left')
    plt.tight_layout()
    plt.savefig(OUT + 'Revision_hourly_configs_SHAI.png', dpi=250, bbox_inches='tight')
    plt.close()

    # ---------- 圖 2：重心的定義 ----------
    fig, axs = plt.subplots(2, 2, figsize=(20, 12))
    trend_points(axs[0, 0], [(CEN_KEY['lon'][k], t) for k, t in CEN_DEFS], cc.CFG_TV, '° decade$^{-1}$',
                 '(a) Centroid longitude trend, 1979–2024, by centroid definition')
    trend_points(axs[0, 1], [(CEN_KEY['lat'][k], t) for k, t in CEN_DEFS], cc.CFG_TV, '° decade$^{-1}$',
                 '(b) Centroid latitude trend, 1979–2024, by centroid definition')
    for ax, c, ttl in ((axs[1, 0], 'paper', '(c)'), (axs[1, 1], 'adj2004', '(d)')):
        for (k, t), col in zip(CEN_DEFS, ('k', 'tab:gray', 'tab:red', 'tab:orange', 'tab:cyan')):
            y = Y[c][CEN_KEY['lon'][k]]
            s, ci, p, b = trend_line(y)
            ax.plot(ru.YEARS, y, '-', color=col, lw=1.5, label=f"{t.replace(chr(10), ' ')}: {s:+.2f} ± {ci:.2f} (p={p:.2g})")
            ax.plot(ru.YEARS, s / 10 * ru.YEARS + b, '--', color=col, lw=1.0)
        ax.set_xlim(1979, 2024)
        ax.set_ylabel('Longitude (°E)', fontsize=12)
        ax.grid(ls=':', alpha=0.6)
        ax.legend(fontsize=8.5, loc='best')
        ax.set_title(f'{ttl} Centroid longitude, {lab_c[c]}: five definitions (trend ° decade$^{{-1}}$)', fontsize=13,
                     fontweight='bold', loc='left')
    plt.tight_layout()
    plt.savefig(OUT + 'Revision_hourly_configs_centroid.png', dpi=220, bbox_inches='tight')
    plt.close()

    # ---------- 圖 3：總雲量 ----------
    fig = plt.figure(figsize=(20, 13))
    ax = fig.add_subplot(2, 2, 1, projection=pc)
    trend_map(ax, ru.yearly_mean(fld['tcc']), 1.0, np.linspace(-3, 3, 13), 'BrBG',
              'Total cloud cover trend (% decade$^{-1}$)',
              '(a) Total cloud cover trend; 5880 contours (dashed 1979–2001, solid 2002–2024):\n'
              'black ERA5, orange adj2004, olive adj1992, blue adj1979')
    contours(ax)
    series(fig.add_subplot(2, 2, 2), 'tcc_in', 'Total cloud cover (%)', '(b) Total cloud cover inside 5880')
    series(fig.add_subplot(2, 2, 3), 'tcc_edge', 'Total cloud cover (%)', '(c) Total cloud cover, edge band 5880–5900 gpm')
    series(fig.add_subplot(2, 2, 4), 'tcc_in_rel', 'Cloud cover difference (%)',
           '(d) Inside 5880 minus WNP (100–180°E, 0–50°N) mean')
    plt.tight_layout()
    plt.savefig(OUT + 'Revision_hourly_configs_cloud.png', dpi=220, bbox_inches='tight')
    plt.close()

    # ---------- 圖 4：ω500 與 ∂u500/∂y ----------
    U_mon, _, _ = ru.load_u500_monthly()
    dudy_y = ru.yearly_mean(np.gradient(U_mon, Y_M, axis=1))
    fig = plt.figure(figsize=(24, 13))
    for k_ax, (fy, scale, lev, cmap, lab, ttl) in enumerate([
            (ru.yearly_mean(W_MON), 100.0, np.linspace(-0.6, 0.6, 13), 'RdBu_r',
             'ω500 trend (10$^{-2}$ Pa s$^{-1}$ decade$^{-1}$)', '(a) ω500 trend (monthly fields)'),
            (dudy_y, 1e6, np.linspace(-0.6, 0.6, 13), 'PuOr_r',
             '∂u500/∂y trend (10$^{-6}$ s$^{-1}$ decade$^{-1}$)', '(b) ∂u500/∂y trend (hourly u)')]):
        ax = fig.add_subplot(2, 3, k_ax + 1, projection=pc)
        trend_map(ax, fy, scale, lev, cmap, lab, ttl)
        contours(ax, cfgs=cc.ADJ)
        for c in CFG_MAIN:
            xe, ye = np.nanmean(Y[c]['cen_lon'][~late]), np.nanmean(Y[c]['cen_lat'][~late])
            xl, yl = np.nanmean(Y[c]['cen_lon'][late]), np.nanmean(Y[c]['cen_lat'][late])
            ax.annotate('', xy=(xl, yl), xytext=(xe, ye), arrowprops=dict(arrowstyle='->', color=COL[c], lw=2),
                        transform=pc, zorder=8)
            ax.plot(xe, ye, 'o', color=COL[c], mfc='white', ms=7, mew=1.8, transform=pc, zorder=9)
            ax.plot(xl, yl, 'o', color=COL[c], ms=7, transform=pc, zorder=9, label=c)
        ax.legend(fontsize=8, loc='lower left', title='centroid 1979–2001 → 2002–2024', title_fontsize=8)
    series(fig.add_subplot(2, 3, 3), 'w_cen', 'ω500 (10$^{-2}$ Pa s$^{-1}$)', '(c) ω500 at the WNPSH centroid')
    series(fig.add_subplot(2, 3, 4), 'w_in', 'ω500 (10$^{-2}$ Pa s$^{-1}$)', '(d) ω500 averaged inside 5880')
    series(fig.add_subplot(2, 3, 5), 'dudy_cen', '∂u500/∂y (10$^{-6}$ s$^{-1}$)', '(e) ∂u500/∂y at the WNPSH centroid')
    series(fig.add_subplot(2, 3, 6), 'dudy_in', '∂u500/∂y (10$^{-6}$ s$^{-1}$)', '(f) ∂u500/∂y averaged inside 5880')
    plt.tight_layout()
    plt.savefig(OUT + 'Revision_hourly_configs_omega_dudy.png', dpi=220, bbox_inches='tight')
    plt.close()

    # ---------- 圖 5：風場脊線 ----------
    RLY = {c: ru.yearly_mean(RL[CFG.index(c), :, 0, :]) for c in CFG_MAIN}          # (46, nlon)
    fig = plt.figure(figsize=(26, 14))
    ax = fig.add_subplot(2, 3, 1, projection=pc)
    Uy = ru.yearly_mean(U_mon)
    cf = ax.contourf(ru.LON, ru.LAT, Uy.mean(0), levels=np.arange(-12, 13, 2), cmap='RdBu_r', extend='both',
                     transform=pc)
    for c, lw in (('adj2004', 2.0), ('adj1979', 2.0)):
        for yy_, ls in ((RLY[c][~late], '--'), (RLY[c][late], '-')):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', category=RuntimeWarning)
                ax.plot(ru.LON, np.nanmean(yy_, axis=0), ls, color=COL[c], lw=lw, transform=pc)
    contours(ax, cfgs=('adj2004', 'adj1979'))
    for xv in (110, 150):
        ax.plot([xv, xv], [0, 50], 'k:', lw=1.2, transform=pc)
    ru.setup_map(ax)
    plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.08, shrink=0.9, label='u500 (m s$^{-1}$), Jun–Nov 1979–2024')
    ax.set_title('(a) Wind ridge (u500 = 0, ∂u/∂y > 0, inside 5880) at each longitude\n'
                 'orange adj2004, blue adj1979; dashed 1979–2001, solid 2002–2024; thin: 5880 contours; '
                 'dotted: 110 and 150°E', fontsize=11, fontweight='bold', loc='left')
    ax = fig.add_subplot(2, 3, 2)
    for c in CFG_MAIN:
        sl = np.full(NLON, np.nan)
        cl = np.full(NLON, np.nan)
        pv = np.full(NLON, np.nan)
        for j in range(NLON):
            yj = RLY[c][:, j]
            if np.isfinite(yj).sum() >= 30:
                s_, _, p_, ci_ = ru.trend_eff(ru.YEARS, yj)
                sl[j], cl[j], pv[j] = s_ * 10, ci_ * 10, p_
        ax.plot(ru.LON, sl, '-', color=COL[c], lw=1.6, label=lab_c[c])
        sig = pv < 0.05
        ax.plot(ru.LON[sig], sl[sig], '.', color=COL[c], ms=4)
        if c == 'adj2004':
            ax.fill_between(ru.LON, sl - cl, sl + cl, color=COL[c], alpha=0.15, lw=0)
    ax.axhline(0, color='k', lw=0.8)
    for xv in (110, 150):
        ax.axvline(xv, color='k', ls=':', lw=1.2)
    ax.set_xlim(100, 180)
    ax.set_xlabel('Longitude (°E)', fontsize=12)
    ax.set_ylabel('Ridge-latitude trend (° decade$^{-1}$)', fontsize=12)
    ax.grid(ls=':', alpha=0.6)
    ax.legend(fontsize=8.5, loc='upper right')
    ax2 = ax.twinx()
    cov = np.isfinite(RL[CFG.index('adj2004'), :, 0, :]).mean(axis=0)
    ax2.fill_between(ru.LON, 0, cov, color='gray', alpha=0.15, lw=0)
    ax2.set_ylim(0, 4)
    ax2.set_yticks([0, 0.5, 1.0])
    ax2.set_ylabel('fraction of months with a ridge (adj2004, gray)', fontsize=9)
    ax.set_title('(b) Trend of the wind-ridge latitude at each longitude\n(dots: p < 0.05; shading: 95% CI, adj2004)',
                 fontsize=12, fontweight='bold', loc='left')
    series(fig.add_subplot(2, 3, 3), 'ridge_wnp', 'Latitude (°N)',
           '(c) Wind ridge inside 5880, 100–180°E (hourly → monthly → Jun–Nov)',
           extra=[('u500 = 0, 100–180°E, no 5880', GY['ridge_wind_100_180'], 'tab:gray')], loc='upper left')
    trend_points(fig.add_subplot(2, 3, 4), RIDGE_DEFS, CFG_MAIN, 'Ridge-latitude trend (° decade$^{-1}$)',
                 '(d) Ridge-latitude trends, 1979–2024, by definition')
    ax = fig.add_subplot(2, 3, 5)
    bins = np.arange(5, 45.5, 0.5)
    for c in ('adj2004', 'adj1979'):
        rh = RH[CFG.index(c), RKEYS.index('ridge_wnp')]
        yr = np.repeat(ru.YEARS, [int(LENGTHS[i * 6:(i + 1) * 6].sum()) for i in range(ru.NY)])
        for sel, ls, per in ((yr < ru.SPLIT_YEAR, '--', '1979–2001'), (yr >= ru.SPLIT_YEAR, '-', '2002–2024')):
            v = rh[sel]
            v = v[np.isfinite(v)]
            ax.hist(v, bins=bins, density=True, histtype='step', ls=ls, color=COL[c], lw=1.6,
                    label=f'{lab_c[c]}, {per}: mean {v.mean():.2f}°N')
    ax.set_xlabel('Hourly wind-ridge latitude, 100–180°E mean (°N)', fontsize=12)
    ax.set_ylabel('density', fontsize=12)
    ax.grid(ls=':', alpha=0.6)
    ax.legend(fontsize=8.5)
    ax.set_title('(e) Hourly wind ridge: early vs late distribution', fontsize=12, fontweight='bold', loc='left')
    ax = fig.add_subplot(2, 3, 6)
    for c in ('adj2004', 'adj1979'):
        ic = CFG.index(c)
        a_, b_ = S[:, ic, IK['ridge_wnp']], S[:, ic, IK['ridge_wnp_mf']]
        r_, _ = ru.corr(a_, b_)
        ax.scatter(a_, b_, s=8, color=COL[c], alpha=0.6,
                   label=f'{lab_c[c]}: r = {r_:.2f}, mean diff {np.nanmean(b_ - a_):+.2f}°')
    lim = [10, 40]
    ax.plot(lim, lim, 'k-', lw=0.8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel('monthly mean of the hourly ridge (°N)', fontsize=12)
    ax.set_ylabel('ridge of the monthly-mean field (°N)', fontsize=12)
    ax.grid(ls=':', alpha=0.6)
    ax.legend(fontsize=9, loc='upper left')
    ax.set_title('(f) Monthly wind ridge: hourly-based vs monthly-field (276 months)', fontsize=12,
                 fontweight='bold', loc='left')
    plt.tight_layout()
    plt.savefig(OUT + 'Revision_hourly_configs_wind_ridge.png', dpi=200, bbox_inches='tight')
    plt.close()

    # ---------- 圖 6：早晚期 5880 出現頻率 (R1.4) ----------
    rows = ['paper', 'adj2004', 'adj1992', 'adj1979']
    fig = plt.figure(figsize=(22, 4.6 * len(rows) + 1))
    for r_, c in enumerate(rows):
        fy = ru.yearly_mean(freq[:, CFG.index(c)]) * 100.0          # (46, nlat, nlon) %
        fe, fl = fy[~late].mean(0), fy[late].mean(0)
        pdiff = stats.ttest_ind(fy[late], fy[~late], axis=0, equal_var=False).pvalue
        for k_, (fld_, ttl, lev, cmap) in enumerate((
                (fe, f'{c}: 5880 frequency 1979–2001', np.arange(0, 101, 10), 'YlOrRd'),
                (fl, f'{c}: 5880 frequency 2002–2024', np.arange(0, 101, 10), 'YlOrRd'),
                (fl - fe, f'{c}: late − early (stipple p < 0.05)', np.linspace(-30, 30, 13), 'RdBu_r'))):
            ax = fig.add_subplot(len(rows), 3, r_ * 3 + k_ + 1, projection=pc)
            cf = ax.contourf(ru.LON, ru.LAT, fld_, levels=lev, cmap=cmap, extend='both', transform=pc)
            if k_ == 2:
                ru.stipple(ax, np.where(np.isfinite(pdiff), pdiff, 1.0))
            o = off_y[c]
            ax.contour(ru.LON, ru.LAT, z_e - o[~late].mean(), levels=[THR[c]], colors='k', linewidths=1.4,
                       linestyles='--', transform=pc)
            ax.contour(ru.LON, ru.LAT, z_l - o[late].mean(), levels=[THR[c]], colors='k', linewidths=1.6,
                       linestyles='-', transform=pc)
            xe, ye = np.nanmean(Y[c]['cen_lon'][~late]), np.nanmean(Y[c]['cen_lat'][~late])
            xl, yl = np.nanmean(Y[c]['cen_lon'][late]), np.nanmean(Y[c]['cen_lat'][late])
            ax.annotate('', xy=(xl, yl), xytext=(xe, ye), arrowprops=dict(arrowstyle='->', color='m', lw=2.2),
                        transform=pc, zorder=8)
            ru.setup_map(ax, left=(k_ == 0), bottom=(r_ == len(rows) - 1))
            plt.colorbar(cf, ax=ax, orientation='vertical', pad=0.02, shrink=0.85,
                         label='% of hours' if k_ < 2 else 'percentage points')
            ax.set_title(f'({"abc"[k_]}{r_ + 1}) {ttl}', fontsize=12, fontweight='bold', loc='left')
    fig.suptitle('Hourly frequency of Z500 − offset ≥ 5880 gpm, Jun–Nov. Contours: 5880 gpm of the period-mean field '
                 '(dashed 1979–2001, solid 2002–2024); arrow: Eq. 7 centroid early → late', fontsize=13)
    plt.tight_layout()
    plt.savefig(OUT + 'Revision_hourly_configs_early_late.png', dpi=200, bbox_inches='tight')
    plt.close()
    print('saved figures to', OUT)


if __name__ == '__main__':
    test = [int(a.split('=')[1]) for a in sys.argv if a.startswith('--test=')]
    if test:
        import time
        t0 = time.time()
        S1, G1, f1, fl1, RH1, RL1 = month_worker(test[0])
        print(f'test month {test[0]}: {time.time() - t0:.0f} s')
        print('G', {k: round(float(G1[IG[k]]), 3) for k in GKEYS})
        for ic, c in enumerate(CFG):
            print(c, f'thr={THR_ARR[ic]:.2f} off={OFF_ARR[ic, test[0]]:+.3f}',
                  {k: round(float(S1[ic, IK[k]]), 3) for k in KEYS})
        raise SystemExit
    if os.path.exists(CACHE) and '--recompute' not in sys.argv:
        z = np.load(CACHE)
        assert list(z['cfg']) == CFG and list(z['keys']) == KEYS, 'cache layout changed: use --recompute'
        assert np.allclose(z['off'], OFF_ARR) and np.allclose(z['thr'], THR_ARR), \
            'offsets changed since the cache was written: use --recompute'
        S, G, freq, RH, RL = z['S'], z['G'], z['freq'], z['RH'], z['RL']
        fld = {k: z['fld_' + k] for k in ('tcc', 'z')}
    else:
        S, G, freq, fld, RH, RL = run_all()
        np.savez(CACHE, S=S, G=G, freq=freq.astype(np.float32), cfg=np.array(CFG), keys=np.array(KEYS),
                 gkeys=np.array(GKEYS), off=OFF_ARR, thr=THR_ARR, RH=RH, RL=RL, rkeys=np.array(RKEYS),
                 **{'fld_' + k: v.astype(np.float32) for k, v in fld.items()})
        save_ridge_nc(S, RH, RL)
        check_case_files(S)
    if '--compute-only' in sys.argv:
        raise SystemExit
    # 北緣改用所有 >= 5880 格點中最北的格點（compare/Revision_north_allcells.npz）；
    # 快取中的 'north' 仍是 region_stats 的主區塊北緣，只在這裡替換
    import north_edge  # noqa: E402
    S = S.copy()
    for _c in CFG:
        S[:, CFG.index(_c), IK['north']] = north_edge.monthly(_c)
    analyse(S, G, freq, fld, RH, RL)
