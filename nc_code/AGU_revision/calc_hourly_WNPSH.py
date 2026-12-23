#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 27 10:40:15 2026

@author: cwuchiu

[review] AGU_review 版修改 (2026-12)
 1. SHAI 面積：原本 = (>5880 格點數) × 111×111×cos30°，等於把 0.25° 格點當成 1° 格點，面積放大約 16 倍。
    改為每個 0.25° 格點的真實球面面積 R²·Δλ·(sinφ_N − sinφ_S)；格點中心落在區域邊界上的格點只算區域內那一半，
    全部格點加總 = 100–180°E、0–50°N 的面積（約 4.34×10^7 km²）。
 2. Tv 調整從 year >= 2004 開始（原本 year > 2004，2004 年沒有調整，與脊線、分群腳本不一致）。
 3. hgt500 由 z/9.8 換算成 z/g0（USE_G0，g0 = 9.80665 m s^-2）。
 4. 新增 Eq. 7 重心：只用「主連通區塊」（與 Cluster4_WNPSH_centroid_Ridge_SHAI_noET_34kt.py 相同定義：
    包含最強脊線點的 8-連通 >5880 區塊），權重 (Z−5880)·cosφ；並輸出主區塊的面積與東西南北邊界。
    原本的變數（所有 >5880 格點的 Lon/Lat、weighted_lon/lat、west/east/north/south）照舊保留，方便比較。
 5. 一次迴圈同時輸出調整後與未調整 (ERA5) 兩個檔案（取代 Hourly_WNPSH_check.py 產生 ERA5 檔的部分）。
 6. 整月一次讀取；fit 檔只讀一次（原本每小時開檔一次）。

[revision] 修訂版 (2026-12-06)
 * 設定與輸出位置由 revision_config.py 決定（REV_CASE = adj2004 / adj1979）
 * 每月調整量直接讀 fit_curve.nc 的 offset_gpm（= 20.3 × (fit[m] − ref)，起始年之前為 0）
 * 輸出檔名沿用原本名稱（含 "adjust_mean_2004"），實際調整方式記在檔案屬性 case / adjust_start_year

[revision 第二版] (2026-12-06)
 * g0 = 9.8：逐時檔 hgt500 (z/9.8) 直接使用（rc.HGT_SCALE = 1）
 * WNPSH 範圍改為 Z500 − offset >= 5880（原本 > 5880）
 * 新增重心的比較版本：所有 >=5880 格點的 cosφ 加權平均 (cos_lon/cos_lat)、
   主區塊的單純平均 (main_plain_lon/lat)
"""
import numpy as np
import netCDF4 as nc
from scipy.ndimage import label
from tqdm import trange
import revision_config as rc

# ============================== 設定 ==============================
OUT_DIR = rc.OUT_DIR
TV_FILE = '/Dellwork4/cwuchiu/Tvbar_hourly.nc'
FIT_FILE = rc.FIT_FILE                             # 由 AGU_revision/Tvbar_polynomial_fit.py 產生
OUT_FILES = {
    'adjust': OUT_DIR + 'SHAI_km2_HGT_Lon_Lat_1979_2024_monthly_hourly_adjust_mean_2004.nc',
    'ERA5': OUT_DIR + 'SHAI_km2_HGT_Lon_Lat_1979_2024_monthly_hourly_ERA5.nc',
}
THRESHOLD = rc.THRESHOLD                           # >= 5880 gpm
ADJ_START_YEAR = rc.ADJ_START_YEAR
COEF_HYPSO = rc.COEF_HYPSO
HGT_SCALE = rc.HGT_SCALE                           # Tvbar_hourly.nc 的 hgt500 = z/9.8；g0 = 9.8 時為 1
R_EARTH = 6371.0                                   # km
CONNECTIVITY = np.ones((3, 3), dtype=int)          # 8-neighbor，與分群腳本相同

DAYS_IN_MONTH = {6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30}
NT = 202032
NM = 276


# ============================== 網格與格點面積 ==============================
lon1d = np.linspace(100, 180, 321)
lat1d = np.linspace(50, 0, 201)
lon, lat = np.meshgrid(lon1d, lat1d)
cos_lat = np.cos(np.deg2rad(lat))


def cell_area_km2(lat1d, lon1d):
    """每個格點的球面面積 (km²)；邊界格點只算區域內的半格"""
    dlat = abs(lat1d[1] - lat1d[0])
    dlon = abs(lon1d[1] - lon1d[0])
    lat_n = np.minimum(lat1d + dlat / 2, lat1d.max())
    lat_s = np.maximum(lat1d - dlat / 2, lat1d.min())
    lon_e = np.minimum(lon1d + dlon / 2, lon1d.max())
    lon_w = np.maximum(lon1d - dlon / 2, lon1d.min())
    band = np.sin(np.deg2rad(lat_n)) - np.sin(np.deg2rad(lat_s))
    width = np.deg2rad(lon_e - lon_w)
    return R_EARTH ** 2 * band[:, None] * width[None, :]


AREA = cell_area_km2(lat1d, lon1d)
print(f'Domain area = {AREA.sum():.4e} km2')


# ============================== 每個時間的指標 ==============================
HOURLY_VARS = ['SHAI', 'SHAI_ncell', 'Lat', 'Lon', 'weighted_lat', 'weighted_lon', 'cos_lat', 'cos_lon',
               'west', 'east', 'north', 'south',
               'SHAI_main', 'centroid_lon', 'centroid_lat', 'main_plain_lon', 'main_plain_lat',
               'west_main', 'east_main', 'north_main', 'south_main']
ZERO_WHEN_EMPTY = {'SHAI', 'SHAI_ncell', 'SHAI_main'}   # 其餘無 >=5880 時為 NaN


def main_component(field, sh_mask):
    """與 Cluster4_WNPSH_centroid_Ridge_SHAI_noET_34kt.py 相同：
    錨點 = 各經度最大 HGT 中最高的經度、該經度 HGT 最大的緯度；主區塊 = 包含錨點的 8-連通 >=5880 區塊"""
    max_val = field.max(axis=0)
    valid = np.where(max_val >= THRESHOLD)[0]
    if len(valid) == 0:
        return None
    anchor_j = valid[np.argmax(max_val[valid])]
    anchor_i = np.argmax(field[:, anchor_j])
    labeled, _ = label(sh_mask, structure=CONNECTIVITY)
    comp = labeled[anchor_i, anchor_j]
    if comp <= 0:
        return None
    return labeled == comp


def field_stats(field, store, i):
    sh_mask = field >= THRESHOLD
    store['SHAI'][i] = AREA[sh_mask].sum()
    store['SHAI_ncell'][i] = sh_mask.sum()
    if not sh_mask.any():
        return
    # --- 所有 >=5880 格點（原本的定義，保留比較用）---
    lat_m, lon_m = lat[sh_mask], lon[sh_mask]
    w = (field[sh_mask] - THRESHOLD) * cos_lat[sh_mask]
    if w.sum() > 0:
        store['weighted_lat'][i] = np.average(lat_m, weights=w)
        store['weighted_lon'][i] = np.average(lon_m, weights=w)
    wc = cos_lat[sh_mask]
    store['cos_lat'][i] = np.average(lat_m, weights=wc)
    store['cos_lon'][i] = np.average(lon_m, weights=wc)
    store['Lat'][i] = np.round(lat_m.mean(), 2)
    store['Lon'][i] = np.round(lon_m.mean(), 2)
    store['west'][i] = lon_m.min()
    store['east'][i] = lon_m.max()
    store['north'][i] = lat_m.max()
    store['south'][i] = lat_m.min()
    # --- 主連通區塊（Eq. 7，與分群一致）---
    main = main_component(field, sh_mask)
    if main is None:
        return
    lat_m, lon_m = lat[main], lon[main]
    w = (field[main] - THRESHOLD) * cos_lat[main]
    store['SHAI_main'][i] = AREA[main].sum()
    if np.sum(w) > 0:
        store['centroid_lon'][i] = np.sum(lon_m * w) / np.sum(w)
        store['centroid_lat'][i] = np.sum(lat_m * w) / np.sum(w)
    store['main_plain_lon'][i] = lon_m.mean()
    store['main_plain_lat'][i] = lat_m.mean()
    store['west_main'][i] = lon_m.min()
    store['east_main'][i] = lon_m.max()
    store['north_main'][i] = lat_m.max()
    store['south_main'][i] = lat_m.min()


def new_store():
    s = {}
    for v in HOURLY_VARS:
        s[v] = np.zeros(NT) if v in ZERO_WHEN_EMPTY else np.full(NT, np.nan)
    return s


hourly = {'adjust': new_store(), 'ERA5': new_store()}
HGT_monthly = {'adjust': np.zeros((NM, 201, 321)), 'ERA5': np.zeros((NM, 201, 321))}
offset_monthly = np.zeros(NM)   # 每月的調整量 (gpm)，紀錄用

# ============================== 主迴圈 ==============================
ncfile = nc.Dataset(TV_FILE)
hgt500 = ncfile.variables['hgt500']

i0 = 0
iii = 0
for year in trange(1979, 2025):
    for month in range(6, 12):
        nh = DAYS_IN_MONTH[month] * 24
        raw = np.array(hgt500[i0:i0 + nh], dtype=np.float64) * HGT_SCALE
        offset = rc.offset_gpm(year, month)       # [revision] 起始年之前為 0
        offset_monthly[iii] = offset

        for k in range(nh):
            field_stats(raw[k], hourly['ERA5'], i0 + k)
        if offset == 0.0:
            for v in HOURLY_VARS:
                hourly['adjust'][v][i0:i0 + nh] = hourly['ERA5'][v][i0:i0 + nh]
        else:
            for k in range(nh):
                field_stats(raw[k] - offset, hourly['adjust'], i0 + k)

        HGT_monthly['ERA5'][iii] = raw.mean(axis=0)
        HGT_monthly['adjust'][iii] = HGT_monthly['ERA5'][iii] - offset
        i0 += nh
        iii += 1
ncfile.close()


# ============================== 月平均與輸出 ==============================
def monthly_mean(x):
    out = np.zeros(NM)
    i0 = 0
    for iii in range(NM):
        nh = DAYS_IN_MONTH[6 + iii % 6] * 24
        seg = x[i0:i0 + nh]
        out[iii] = np.nanmean(seg) if np.any(np.isfinite(seg)) else np.nan
        i0 += nh
    return out


# 輸出變數名稱：沿用原本的名稱 (SHAI/Lat/Lon 首字大寫) 並加上新變數
NAME = {k: k for k in HOURLY_VARS}
DESC = {
    'SHAI': 'Area of all grid cells with Z500 >= 5880 gpm (km2, true spherical cell area)',
    'SHAI_ncell': 'Number of 0.25-deg grid cells with Z500 >= 5880 gpm',
    'Lat': 'Plain mean latitude of all Z500 >= 5880 cells',
    'Lon': 'Plain mean longitude of all Z500 >= 5880 cells',
    'weighted_lat': 'Latitude weighted by (Z-5880)cos(lat), all Z500 >= 5880 cells',
    'weighted_lon': 'Longitude weighted by (Z-5880)cos(lat), all Z500 >= 5880 cells',
    'cos_lat': 'Latitude weighted by cos(lat) (area weight only), all Z500 >= 5880 cells',
    'cos_lon': 'Longitude weighted by cos(lat) (area weight only), all Z500 >= 5880 cells',
    'west': 'Westernmost longitude of all Z500 >= 5880 cells',
    'east': 'Easternmost longitude of all Z500 >= 5880 cells',
    'north': 'Northernmost latitude of all Z500 >= 5880 cells',
    'south': 'Southernmost latitude of all Z500 >= 5880 cells',
    'SHAI_main': 'Area of the main 8-connected Z500 >= 5880 component (km2)',
    'centroid_lon': 'Eq. 7 centroid longitude: main component, weights (Z-5880)cos(lat)',
    'centroid_lat': 'Eq. 7 centroid latitude: main component, weights (Z-5880)cos(lat)',
    'main_plain_lon': 'Plain mean longitude of the main component (no weights)',
    'main_plain_lat': 'Plain mean latitude of the main component (no weights)',
    'west_main': 'Westernmost longitude of the main component',
    'east_main': 'Easternmost longitude of the main component',
    'north_main': 'Northernmost latitude of the main component',
    'south_main': 'Southernmost latitude of the main component',
}

for mode, path in OUT_FILES.items():
    with nc.Dataset(path, 'w', format='NETCDF4') as ds:
        ds.createDimension('time', NT)
        ds.createDimension('month', NM)
        ds.createDimension('latitude', 201)
        ds.createDimension('longitude', 321)
        ds.createVariable('longitude', np.float32, ('longitude',))[:] = lon1d
        ds.createVariable('latitude', np.float32, ('latitude',))[:] = lat1d
        v = ds.createVariable('cell_area', np.float32, ('latitude', 'longitude'))
        v[:] = AREA
        v.units = 'km2'
        for key in HOURLY_VARS:
            for suffix, data in (('_hourly', hourly[mode][key]), ('_monthly', monthly_mean(hourly[mode][key]))):
                v = ds.createVariable(NAME[key] + suffix, np.float32,
                                      ('time',) if suffix == '_hourly' else ('month',))
                v[:] = data
                v.description = DESC[key]
                if key.startswith('SHAI') and key != 'SHAI_ncell':
                    v.units = 'km2'
        v = ds.createVariable('HGT_monthly', np.float32, ('month', 'latitude', 'longitude'))
        v[:] = HGT_monthly[mode]
        v.units = 'gpm'
        v = ds.createVariable('offset_monthly', np.float32, ('month',))
        v[:] = offset_monthly if mode == 'adjust' else np.zeros(NM)
        v.description = ('Tv adjustment subtracted from Z500 (gpm) = 20.3*(fit[m]-ref), '
                         + ('ref = fit[0]' if rc.REF_MODE == 'fit0' else f'ref = observed Jun-Nov {ADJ_START_YEAR} mean')
                         + f', from June {ADJ_START_YEAR} on, zero before')
        ds.threshold_gpm = THRESHOLD
        ds.threshold_rule = 'Z500 - offset >= threshold'
        ds.gravity_for_gpm = rc.G0
        ds.adjust_start_year = ADJ_START_YEAR if mode == 'adjust' else -1
        ds.fit_file = FIT_FILE
        ds.case = rc.CASE if mode == 'adjust' else 'ERA5'
    print('Saved', path)
