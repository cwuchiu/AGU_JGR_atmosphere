#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[review] R3.2：以 1979–2024 全期擬合的 Tv 調整，檢查 WNPSH 位置指標的穩健性 (2026-12-04)

  正文的調整只從 2004 年開始：offset = 20.3·(fit[m] − fit[0])，fit 只擬合 2004–2024。
  R3.2 指出 1979–2003 也在暖化，且空間均勻扣除等於讓 5880 門檻隨時間改變。這裡改成：
    * Tv 距平（100–180°E、0–50°N 區域平均，扣 1979–2024 平均季節循環）用 1979–2024 全部 276 個月擬合
    * 階數 1–10，以 AIC 選擇（同時列出 BIC、AICc，以及用年平均 46 點時的 AIC/BIC）
    * 每個月都調整：offset[m] = 20.3·(fit[m] − ref)，ref = 基準
        mean：全期平均（調整後 Z500 的 46 年平均 = 原始 ERA5，5880 保有氣候上的意義）← 主要設定
        1979：1979–1983 年 6–11 月的觀測 Tv 距平平均（「以 1980 年前後的 5880 為準」）
        2004：2004 年 6–11 月的觀測 Tv 距平平均（與正文「以 2004 年為準」的精神相同）
      因為調整在空間上均勻，基準只是讓所有年份的門檻一起平移，等同固定的門檻敏感度
    * 面積加權 (W) 與未加權 (U) 的區域平均都做
  另外放入：ERA5（不調整）、正文設定（4 階未加權、2004 起，P4u）、5 階未加權（P5u），作為對照。

  指標（與 calc_hourly_WNPSH.py、Cluster4 相同定義；逐時計算 → 月平均 → 6–11 月年平均）：
    area_main（主連通區塊面積）、Lon_all/Lat_all（所有 >5880 格點的簡單平均經緯度，原稿的重心）、
    centroid_lon/lat（Eq. 7，主區塊、(Z−5880)cosφ 加權）、west/east/north/south（主區塊邊界）、ridge（脊線緯度）
  趨勢：OLS + 有效自由度 (Santer et al. 2000)。
  另存逐時的分群特徵（ridge、centroid_lon、shai_cos…），給 Review_WNPSH_attribution.py 使用。

  計算精度與 TC_time_WNPSH_noET_34kt.py 相同（float32：hgt500 × 9.8/g0 − offset），
  P4u 應重現 AGU_review_deg4_unw/ 的結果（程式會印出比對）。

輸出：review_analyses/Review_fullrecord_fit.nc（快取）、.png、.txt
"""
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import sys  # noqa: E402
import warnings  # noqa: E402
import numpy as np  # noqa: E402
import netCDF4 as nc  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from scipy.ndimage import label  # noqa: E402

import review_utils as ru  # noqa: E402

N_WORKERS = 24
OUT = ru.OUT_DIR
CACHE = OUT + 'Review_fullrecord_fit.nc'
TV_MONTHLY = '/Dellwork4/cwuchiu/Tvbar_hgt_monthly.nc'
B = '/Dellwork4/cwuchiu/'
THR = 5880.0
MAX_DEG = 10
HGT_SCALE = np.float32(ru.HGT_SCALE)

# ----------------------------------------------------------------------------- Tv 距平與擬合
with nc.Dataset(TV_MONTHLY) as _d:
    _tv = np.asarray(_d.variables['Tvbar_m'][:], dtype=float)
_a = _tv.reshape(ru.NY, 6, len(ru.LAT), len(ru.LON))
_anom = (_a - _a.mean(axis=0)).reshape(ru.NM, len(ru.LAT), len(ru.LON))
del _tv, _a


def domain_mean(weighted):
    w = ru.COSLAT2D if weighted else np.ones_like(ru.COSLAT2D)
    valid = np.isfinite(_anom)
    return np.nansum(_anom * w, axis=(1, 2)) / np.sum(w[None] * valid, axis=(1, 2))


TV = {'W': domain_mean(True), 'U': domain_mean(False)}
del _anom
_n = np.arange(ru.NM)
X = (_n - _n.mean()) / _n.std()
DEC = ru.YEARS[0] + _n // 6 + (_n % 6 + 6 - 0.5) / 12.0
_ny = np.arange(ru.NY)
XY = (_ny - _ny.mean()) / _ny.std()


def info_criteria(y, x, deg):
    p = np.polyval(np.polyfit(x, y, deg), x)
    n, k = len(y), deg + 1
    sse = np.sum((y - p) ** 2)
    aic = n * np.log(sse / n) + 2 * k
    bic = n * np.log(sse / n) + k * np.log(n)
    aicc = aic + 2 * k * (k + 1) / (n - k - 1)
    return aic, bic, aicc


IC = {}
for wkey, s in TV.items():
    m = np.array([info_criteria(s, X, d) for d in range(1, MAX_DEG + 1)])
    y = np.array([info_criteria(s.reshape(ru.NY, 6).mean(1), XY, d) for d in range(1, 9)])
    IC[wkey] = dict(monthly=m, yearly=y,
                    aic=int(np.argmin(m[:, 0])) + 1, bic=int(np.argmin(m[:, 1])) + 1,
                    aicc=int(np.argmin(m[:, 2])) + 1,
                    aic_y=int(np.argmin(y[:, 0])) + 1, bic_y=int(np.argmin(y[:, 1])) + 1)


def full_fit(wkey, deg):
    return np.polyval(np.polyfit(X, TV[wkey], deg), X)


def full_offset(wkey, deg, anchor):
    fit = full_fit(wkey, deg)
    if anchor == 'mean':
        ref = fit.mean()
    elif anchor == '1979':
        ref = TV[wkey][:30].mean()                       # 1979–1983 年 6–11 月觀測
    elif anchor == '2004':
        i = ru.month_index(2004, 6)
        ref = TV[wkey][i:i + 6].mean()                   # 2004 年 6–11 月觀測
    else:
        raise ValueError(anchor)
    return ru.COEF_HYPSO * (fit - ref)


# ----------------------------------------------------------------------------- 設定
DEG_AIC = IC['U']['aic']            # 月資料 AIC（加權與未加權相同，見輸出）
DEG_ALT = IC['U']['bic']            # 月資料 BIC = 年平均 AIC
assert IC['W']['aic'] == DEG_AIC and IC['W']['bic'] == DEG_ALT, (IC['W'], IC['U'])

CONFIGS = [('ERA5', 'ERA5 (no adjustment)', np.zeros(ru.NM)),
           ('P4u', 'paper: deg 4, unweighted, from 2004',
            ru.monthly_offsets(B + 'AGU_review_deg4_unw/fit_curve_deg4_2004.nc')),
           ('P5u', 'deg 5, unweighted, from 2004',
            ru.monthly_offsets(B + 'AGU_review_deg5_unw/fit_curve_deg4_2004.nc'))]
for deg in (1, DEG_ALT, DEG_AIC):
    for w in ('U', 'W'):
        CONFIGS.append((f'F{deg}{w}', f'full record, deg {deg}, {"unweighted" if w == "U" else "weighted"}, ref = mean',
                        full_offset(w, deg, 'mean')))
for anchor in ('1979', '2004'):
    for w in ('U', 'W'):
        CONFIGS.append((f'F{DEG_ALT}{w}-{anchor}',
                        f'full record, deg {DEG_ALT}, {"unweighted" if w == "U" else "weighted"}, ref = {anchor}',
                        full_offset(w, DEG_ALT, anchor)))
CFG_KEYS = [c[0] for c in CONFIGS]
CFG_DESC = [c[1] for c in CONFIGS]
OFF = np.stack([c[2] for c in CONFIGS])
NCFG = len(CONFIGS)

MET = ['area_all', 'area_main', 'Lon_all', 'Lat_all', 'centroid_lon', 'centroid_lat',
       'west', 'east', 'north', 'south', 'ridge', 'shai_cos']
IM = {k: i for i, k in enumerate(MET)}
FEAT = ['ridge', 'centroid_lon', 'centroid_lat', 'shai_cos', 'west', 'north', 'area_main']
STARTS, LENGTHS = ru.hourly_month_starts()
NT = int(LENGTHS.sum())


def hour_metrics(f):
    """單一時間：所有 >5880 格點與主連通區塊的指標（ridge 另外向量化計算）"""
    v = np.full(len(MET), np.nan)
    v[IM['area_all']] = v[IM['area_main']] = v[IM['shai_cos']] = 0.0
    mask = f > THR
    if not mask.any():
        return v
    v[IM['area_all']] = ru.AREA[mask].sum()
    v[IM['Lon_all']] = ru.LON2D[mask].mean()
    v[IM['Lat_all']] = ru.LAT2D[mask].mean()
    maxv = f.max(axis=0)
    j = int(np.argmax(maxv))
    i = int(np.argmax(f[:, j]))
    lab, _ = label(mask, structure=ru.CONNECTIVITY)
    main = lab == lab[i, j]
    w = (f[main] - THR) * ru.COSLAT2D[main]
    lon_m, lat_m = ru.LON2D[main], ru.LAT2D[main]
    v[IM['area_main']] = ru.AREA[main].sum()
    v[IM['centroid_lon']] = np.sum(lon_m * w) / np.sum(w)
    v[IM['centroid_lat']] = np.sum(lat_m * w) / np.sum(w)
    v[IM['west']], v[IM['east']] = lon_m.min(), lon_m.max()
    v[IM['north']], v[IM['south']] = lat_m.max(), lat_m.min()
    v[IM['shai_cos']] = ru.COSLAT2D[main].sum()
    return v


def month_worker(idx):
    i0, nh = int(STARTS[idx]), int(LENGTHS[idx])
    with nc.Dataset(ru.TV_FILE) as d:
        raw = np.asarray(d.variables['hgt500'][i0:i0 + nh]).astype(np.float32) * HGT_SCALE
    monthly = np.full((NCFG, len(MET)), np.nan)
    feats = np.full((NCFG, len(FEAT), nh), np.nan, dtype=np.float32)
    done = {}
    for c in range(NCFG):
        o = float(OFF[c, idx])
        key = round(o, 6)
        if key not in done:
            f = raw - o if o != 0.0 else raw                       # float32，與 TC_time_WNPSH 相同
            hm = np.stack([hour_metrics(f[k]) for k in range(nh)])
            hm[:, IM['ridge']] = ru.ridge_lat_tracked(f, THR)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', category=RuntimeWarning)
                mon = np.nanmean(hm, axis=0)
            ft = hm[:, [IM[k] for k in FEAT]].T.astype(np.float32)
            empty = hm[:, IM['area_main']] <= 0
            ft[:, empty] = np.nan                                  # 無 WNPSH → 分群的 Cluster 0
            done[key] = (mon, ft)
        monthly[c], feats[c] = done[key]
    return idx, monthly, feats


def compute():
    monthly = np.full((ru.NM, NCFG, len(MET)), np.nan)
    feats = np.full((NCFG, len(FEAT), NT), np.nan, dtype=np.float32)
    with Pool(N_WORKERS) as pool:
        for k, (idx, mon, ft) in enumerate(pool.imap_unordered(month_worker, range(ru.NM))):
            monthly[idx] = mon
            feats[:, :, STARTS[idx]:STARTS[idx] + LENGTHS[idx]] = ft
            if k % 12 == 0:
                print(f'month {k + 1}/{ru.NM}', flush=True)
    with nc.Dataset(CACHE, 'w') as d:
        d.createDimension('month', ru.NM)
        d.createDimension('config', NCFG)
        d.createDimension('metric', len(MET))
        d.createDimension('feature', len(FEAT))
        d.createDimension('time', NT)
        d.createVariable('monthly', 'f8', ('month', 'config', 'metric'))[:] = monthly
        v = d.createVariable('hourly_features', 'f4', ('config', 'feature', 'time'), zlib=True, complevel=1)
        v[:] = feats
        d.createVariable('offset', 'f8', ('config', 'month'))[:] = OFF
        d.configs = ','.join(CFG_KEYS)
        d.config_descriptions = ' | '.join(CFG_DESC)
        d.metrics = ','.join(MET)
        d.features = ','.join(FEAT)
        d.threshold_gpm = THR
    return monthly, feats


def load_cache():
    with nc.Dataset(CACHE) as d:
        assert d.configs.split(',') == CFG_KEYS, (d.configs, CFG_KEYS)
        assert np.allclose(np.asarray(d.variables['offset'][:], float), OFF), 'offsets changed; delete the cache'
        monthly = np.asarray(d.variables['monthly'][:], dtype=float)
        feats = np.asarray(d.variables['hourly_features'][:], dtype=np.float32)
    return monthly, feats


def load_features(keys=None):
    """給其他腳本使用：回傳 {config: {feature: (202032,) float32}} 與年平均指標 {config: {metric: (46,)}}"""
    monthly, feats = load_cache()
    keys = CFG_KEYS if keys is None else keys
    hourly = {k: {f: feats[CFG_KEYS.index(k), j] for j, f in enumerate(FEAT)} for k in keys}
    yearly = {k: {m: ru.yearly_mean(monthly[:, CFG_KEYS.index(k), IM[m]]) for m in MET} for k in keys}
    return hourly, yearly


# ----------------------------------------------------------------------------- 主程式
if __name__ == '__main__':
    lines = []

    def out(s=''):
        print(s, flush=True)
        lines.append(s)

    out('Tv anomaly fit over 1979–2024 JJASON (276 months), standardized time index')
    for wkey in ('U', 'W'):
        ic = IC[wkey]
        out(f'--- {"unweighted" if wkey == "U" else "area-weighted"} domain mean')
        out(f'{"deg":>4}{"AIC":>10}{"BIC":>10}{"AICc":>10}   (monthly, n=276)   {"AIC_y":>8}{"BIC_y":>8} (yearly, n=46)')
        for d in range(1, MAX_DEG + 1):
            yy = ic['yearly'][d - 1] if d <= 8 else (np.nan, np.nan, np.nan)
            out(f'{d:>4}{ic["monthly"][d - 1, 0]:>10.2f}{ic["monthly"][d - 1, 1]:>10.2f}{ic["monthly"][d - 1, 2]:>10.2f}'
                f'{"":>22}{yy[0]:>8.2f}{yy[1]:>8.2f}')
        out(f'best: AIC {ic["aic"]}, BIC {ic["bic"]}, AICc {ic["aicc"]}; yearly AIC {ic["aic_y"]}, yearly BIC {ic["bic_y"]}')
    out()
    out('Configurations (offset = gpm subtracted from Z500):')
    for k, dsc, o in CONFIGS:
        e, l_ = o[:ru.month_index(2002, 6)].mean(), o[ru.month_index(2002, 6):].mean()
        out(f'  {k:<11}{dsc:<58} mean offset 1979–2001 {e:+6.2f}, 2002–2024 {l_:+6.2f}, '
            f'last−first year {o[-6:].mean() - o[:6].mean():+6.2f}')

    if os.path.exists(CACHE) and '--recompute' not in sys.argv:
        monthly, feats = load_cache()
    else:
        monthly, feats = compute()

    # ---- 驗證：ERA5 與 P4u 應與既有的 SHAI 檔一致
    out()
    checks = [('ERA5', B + 'AGU_review_deg4_unw/SHAI_km2_HGT_Lon_Lat_1979_2024_monthly_hourly_ERA5.nc'),
              ('P4u', B + 'AGU_review_deg4_unw/SHAI_km2_HGT_Lon_Lat_1979_2024_monthly_hourly_adjust_mean_2004.nc')]
    for key, path in checks:
        c = CFG_KEYS.index(key)
        with nc.Dataset(path) as d:
            for mine, theirs, sc in [('area_main', 'SHAI_main_monthly', 1e-6), ('centroid_lon', 'centroid_lon_monthly', 1),
                                     ('Lon_all', 'Lon_monthly', 1), ('west', 'west_main_monthly', 1),
                                     ('north', 'north_main_monthly', 1)]:
                ref = np.asarray(d.variables[theirs][:], dtype=float)
                diff = np.nanmax(np.abs(monthly[:, c, IM[mine]] - ref)) * sc
                out(f'check {key:<5}{mine:<14} vs {theirs:<22} max |monthly diff| = {diff:.4f}')
    with nc.Dataset(B + 'AGU_review_deg4_unw/WNPSH_ridge_lat_1979_2024.nc') as d:
        ref = np.asarray(d.variables['ridge_lat_yearly'][:], dtype=float)
    r = ru.yearly_mean(monthly[:, CFG_KEYS.index('P4u'), IM['ridge']])
    out(f'check P4u  ridge (yearly mean of monthly means) vs ridge_lat_yearly: max |diff| = {np.nanmax(np.abs(r - ref)):.3f}°'
        f' (different averaging of 30/31-day months), r = {np.corrcoef(r, ref)[0, 1]:.4f}')

    # ---- 趨勢
    SHOW = ['area_main', 'Lon_all', 'centroid_lon', 'centroid_lat', 'west', 'east', 'north', 'ridge']
    SCALE = {'area_main': 1e-6}
    UNIT = {'area_main': '10^6 km2', 'Lon_all': '°', 'centroid_lon': '°', 'centroid_lat': '°',
            'west': '°', 'east': '°', 'north': '°', 'ridge': '°'}
    yearly = np.array([[ru.yearly_mean(monthly[:, c, IM[m]]) * SCALE.get(m, 1.0) for m in SHOW] for c in range(NCFG)])
    trend = np.full((NCFG, len(SHOW), 3), np.nan)
    for c in range(NCFG):
        for j in range(len(SHOW)):
            s, b, p, ci = ru.trend_eff(ru.YEARS, yearly[c, j])
            trend[c, j] = s * 10, ci * 10, p
    out()
    out('1979–2024 trends per decade (± 95% CI, effective-dof p); * p < 0.05')
    out(f'{"config":<12}' + ''.join(f'{m:>22}' for m in SHOW))
    for c in range(NCFG):
        cells = [f'{trend[c, j, 0]:+.3f}±{trend[c, j, 1]:.3f}{"*" if trend[c, j, 2] < 0.05 else " "}(p={trend[c, j, 2]:.2f})'
                 for j in range(len(SHOW))]
        out(f'{CFG_KEYS[c]:<12}' + ''.join(f'{x:>22}' for x in cells))
    out('(area in 10^6 km2/decade; Lon_all = plain mean of all >5880 cells (original manuscript centroid); '
        'centroid_lon/lat = Eq. 7 main component)')
    # 早晚期平均差（1979–2001 vs 2002–2024）
    late = ru.is_late(ru.YEARS)
    out()
    out('Late (2002–2024) minus early (1979–2001) mean')
    out(f'{"config":<12}' + ''.join(f'{m:>14}' for m in SHOW))
    for c in range(NCFG):
        out(f'{CFG_KEYS[c]:<12}' + ''.join(f'{np.nanmean(yearly[c, j, late]) - np.nanmean(yearly[c, j, ~late]):>+14.3f}'
                                          for j in range(len(SHOW))))
    with open(OUT + 'Review_fullrecord_fit.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')

    # ---- 圖
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    COL = {'ERA5': '0.45', 'P4u': 'tab:green', 'P5u': 'tab:orange'}
    fam_col = {1: 'tab:purple', DEG_ALT: 'tab:blue', DEG_AIC: 'tab:red'}
    for k in CFG_KEYS[3:]:
        deg = int(k[1:].split('U')[0].split('W')[0])
        COL[k] = 'tab:cyan' if k.endswith('-1979') else 'navy' if k.endswith('-2004') else fam_col[deg]
    MK = {k: ('s' if k.endswith('W') or 'W-' in k else 'o') for k in CFG_KEYS}
    MK.update({'ERA5': 'D', 'P4u': 'o', 'P5u': 'o'})

    fig, axs = plt.subplots(3, 3, figsize=(24, 17))
    ax = axs[0, 0]
    for wkey, ls in (('U', '-'), ('W', '--')):
        ax.plot(ru.YEARS, TV[wkey].reshape(ru.NY, 6).mean(1), color='0.5', ls=ls, lw=1,
                label=f'Tv anomaly, yearly mean ({"unweighted" if wkey == "U" else "weighted"})')
    for deg in (1, DEG_ALT, DEG_AIC):
        ax.plot(DEC, full_fit('U', deg), color=fam_col[deg], lw=1.8,
                label=f'full-record fit, deg {deg}' + (' (monthly AIC)' if deg == DEG_AIC else
                                                       ' (monthly BIC, yearly AIC)' if deg == DEG_ALT else ' (linear)'))
    with nc.Dataset(B + 'AGU_review_deg4_unw/fit_curve_deg4_2004.nc') as f:
        pf = np.asarray(f.variables['fit_curve'][:], float).ravel()
    i04 = ru.month_index(2004, 6)
    # 正文的距平以 2004–2024 的季節循環為基準（平均為 0）；平移到全期距平的基準才能比較
    ax.plot(DEC[i04:], pf + TV['U'][i04:].mean(), color='tab:green', lw=2.5,
            label='paper fit (2004–2024, deg 4), shifted to the 1979–2024 baseline')
    ax.set_xlabel('Year')
    ax.set_ylabel('K')
    ax.grid(ls=':', alpha=0.6)
    ax.legend(fontsize=9)
    ax.set_title('(a) Domain-mean Tv anomaly (1000–500 hPa) and fits\n(fits shown for the unweighted mean)',
                 fontsize=13, fontweight='bold')

    ax = axs[0, 1]
    for c, k in enumerate(CFG_KEYS):
        if k == 'ERA5':
            continue
        ax.plot(ru.YEARS, ru.yearly_mean(OFF[c]), color=COL[k], lw=1.6 if k[0] == 'P' else 1.2,
                ls='--' if MK[k] == 's' else '-', marker=None, label=k)
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xlabel('Year')
    ax.set_ylabel('gpm')
    ax.grid(ls=':', alpha=0.6)
    ax.legend(fontsize=8, ncol=3)
    ax.set_title('(b) Adjustment subtracted from Z500 (JJASON mean)\nsolid: unweighted, dashed: weighted',
                 fontsize=13, fontweight='bold')

    titles = {'area_main': '(c) Main-component area', 'Lon_all': '(d) Plain-mean longitude, all >5880 cells\n(manuscript centroid)',
              'centroid_lon': '(e) Centroid longitude (Eq. 7)', 'centroid_lat': '(f) Centroid latitude (Eq. 7)',
              'west': '(g) Western edge (main component)', 'north': '(h) Northern edge (main component)',
              'ridge': '(i) Ridge latitude'}
    xs = np.arange(NCFG)
    for ax, m in zip([axs[0, 2], axs[1, 0], axs[1, 1], axs[1, 2], axs[2, 0], axs[2, 1], axs[2, 2]], titles):
        j = SHOW.index(m)
        for c, k in enumerate(CFG_KEYS):
            s, ci, p = trend[c, j]
            ax.errorbar(xs[c], s, yerr=ci, color=COL[k], marker=MK[k], ms=8, capsize=4,
                        mfc=COL[k] if p < 0.05 else 'white')
        ax.axhline(0, color='k', lw=0.8)
        for x0 in (0.5, 2.5, 8.5):
            ax.axvline(x0, color='0.7', lw=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(CFG_KEYS, rotation=60, fontsize=9)
        ax.set_ylabel(UNIT[m] + ' decade$^{-1}$')
        ax.grid(axis='y', ls=':', alpha=0.6)
        ax.set_title(f'{titles[m]}: 1979–2024 trend', fontsize=13, fontweight='bold')
    handles = [Line2D([], [], color='0.3', marker='o', mfc='0.3', ls='', label='filled: p$_{eff}$ < 0.05'),
               Line2D([], [], color='0.3', marker='o', mfc='white', ls='', label='open: not significant'),
               Line2D([], [], color='0.3', marker='o', mfc='white', ls='', label='circle: unweighted Tv mean'),
               Line2D([], [], color='0.3', marker='s', mfc='white', ls='', label='square: area-weighted Tv mean')]
    axs[0, 2].legend(handles=handles, fontsize=9, loc='best')
    fig.text(0.5, 0.005, f'ERA5 = no adjustment; P4u = manuscript (deg 4, 2004–2024 fit, from 2004); P5u = deg 5; '
             f'F<deg><U/W> = 1979–2024 fit applied to all years, reference = 46-yr mean; '
             f'-1979 / -2004 = reference = observed Tv in 1979–83 / 2004. Error bars: 95% CI.',
             ha='center', fontsize=11)
    plt.tight_layout(rect=(0, 0.015, 1, 1))
    plt.savefig(OUT + 'Review_fullrecord_fit.png', dpi=220, bbox_inches='tight')
    plt.close()
    print('saved', OUT + 'Review_fullrecord_fit.png')
