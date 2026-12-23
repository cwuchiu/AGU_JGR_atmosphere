#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[revision] 脊線與季風槽軸線（原始演算法）的先後與相關：逐時、逐日、逐月、年值 (2026-12-07)

季風槽 (MT) 軸線：compare/Revision_MT_original_hourly.nc（review/Revision_MT_original_hourly.py；原始程式的
    get_monsoon_trough_center_out，search_lat_max = 45、max_jump = 10.0，每個小時的 u850）
    MT axis            每個小時軸線緯度對有值的經度取平均（np.nanmean，Figure9.py 的做法）
    MT axis 120–150°E  只取 120–150°E 中有值的經度（固定經度範圍，排除軸線長度改變的影響）
    MT east end        軸線最東端的經度
脊線：<版本>/WNPSH_ridge_lat_1979_2024.nc 的逐時 GPH 脊線（adj1979bic 為主、adj2004）；不設門檻的風場脊線
    （compare/Revision_wind_ridge_WNP_maxZ.nc）

  A. 逐時：距平 = 扣掉（日 × 時）氣候值（沿日期做 15 天平滑，保留日夜變化的氣候值）與各年平均；超前落後 −480 … +480 小時；
           Granger（24 與 120 小時）
  B. 逐日：逐時指標的日平均；距平 = 扣掉 15 天平滑的逐日氣候與各年平均；超前落後 −20 … +20 天；Granger（5 天）；
           脊線上 / 下三分位的合成；另列「日平均 u850 → 軸線」
  C. 逐月：逐時指標的月平均；距平 = 扣掉各月氣候值與各月的線性趨勢（另列再扣掉各年 6–11 月平均）；
           同年內落後 −2 … +2 個月；另列「月平均 u850 → 軸線」
  D. 年值（6–11 月平均，去趨勢）：相關；生成緯度對脊線、季風槽軸的單獨與合併迴歸（Revision_genesis_shares.py 的做法）
  corr(X(t), Y(t + lag))，正的 lag = X（脊線）領先。區間：以年為單位的 bootstrap。

輸出：compare/Revision_ridge_MT_original_leadlag.txt、.npz
用法：taskset -c 0-7 python Revision_ridge_MT_original_leadlag.py
"""
import os
import sys
import warnings
import datetime as dt

os.environ.setdefault('OMP_NUM_THREADS', '8')

import numpy as np  # noqa: E402
import netCDF4 as nc  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.ndimage import uniform_filter1d  # noqa: E402
from numpy.lib.stride_tricks import sliding_window_view  # noqa: E402

sys.path.insert(0, '/Dellwork4/cwuchiu/AGU_revision/review')
import review_base as ru  # noqa: E402
import compare_configs as cc  # noqa: E402

OUT = cc.OUT
RA = '/Dellwork4/cwuchiu/AGU_review/review_analyses/'
YEARS, NY = ru.YEARS, ru.NY
YF = YEARS.astype(float)
LON = ru.LON
MAIN = cc.MAIN
NHY, NDY = 4392, 183
NH, ND = NY * NHY, NY * NDY
STARTS, LENGTHS = ru.hourly_month_starts()
rng = np.random.default_rng(2026)
NB = 1000
BOOT = rng.integers(0, NY, size=(NB, NY))
lines = []
SAVE = {}


def out(s=''):
    print(s, flush=True)
    lines.append(s)


def nanmean(a, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a, axis=axis)


def key(s):
    return s.replace(' ', '_')


# ============================================================================= 資料
with nc.Dataset(OUT + 'Revision_MT_original_hourly.nc') as d:
    A = np.ma.filled(d.variables['mt_lat_hourly'][:], np.nan).astype(np.float32)
    MT_DAYFIELD = np.ma.filled(d.variables['mt_mean_daily_field'][:], np.nan).astype(float)
    MT_MONFIELD = np.ma.filled(d.variables['mt_mean_monthly_field'][:], np.nan).astype(float).reshape(NY, 6)
    EAST_H = np.ma.filled(d.variables['mt_east_hourly'][:], np.nan).astype(float)
assert A.shape == (NH, len(LON))
BAND = (LON >= 120) & (LON <= 150)
MT_H = {'MT axis': nanmean(A, axis=1).astype(float), 'MT axis 120–150°E': nanmean(A[:, BAND], axis=1).astype(float),
        'MT east end': EAST_H}
NLON_H = np.isfinite(A).sum(axis=1)

RID_H = {}
for c in (MAIN, 'adj2004'):
    with nc.Dataset(cc.REV + c + '/WNPSH_ridge_lat_1979_2024.nc') as d:
        RID_H[f'GPH ridge [{c}]'] = np.ma.filled(np.ma.asarray(d.variables['ridge_lat_hourly'][:], dtype=float), np.nan)
with nc.Dataset(OUT + 'Revision_wind_ridge_WNP_maxZ.nc') as d:
    cfgs = d.configs.split(',')
    RID_H['wind ridge (no threshold)'] = np.ma.filled(np.ma.asarray(
        d.variables['ridge_wnp_hourly'][cfgs.index('no threshold')], dtype=float), np.nan)
MAIN_R = f'GPH ridge [{MAIN}]'
ALL_H = {**RID_H, **MT_H}
MT_NAMES = list(MT_H)

# TC 時間的 MT（Figure9.py 的年值：每個 TC 時間的經度平均，再對該年的 TC 時間平均）
with nc.Dataset(ru.TC_TIME_FILE) as d:
    tt = np.array(d.variables['time']).astype(np.int64)
ty, tm, td, th = tt // 1000000, tt // 10000 % 100, tt // 100 % 100, tt % 100
HIDX = np.array([(int(a) - 1979) * NHY + (dt.date(int(a), int(b), int(c)) - dt.date(int(a), 6, 1)).days * 24 + int(e)
                 for a, b, c, e in zip(ty, tm, td, th)])
MT_TC_Y = np.array([nanmean(MT_H['MT axis'][HIDX[ty == y]]) for y in YEARS])

# TC 位置與軸線：TC 中心所在經度的軸線緯度是否就在 TC 中心（TC 環流南側西風、北側東風，u850 = 0 的線會通過 TC 中心）
with nc.Dataset(ru.TC_POINT_FILE) as d:
    p_t = np.array(d.variables['time']).astype(np.int64)
    p_lon = np.array(d.variables['lon']).astype(float)
    p_lat = np.array(d.variables['lat']).astype(float)
p_in = (p_lon >= 100) & (p_lon <= 180)
p_t, p_lon, p_lat = p_t[p_in], p_lon[p_in], p_lat[p_in]
p_y = p_t // 1000000
p_h = np.array([(dt.date(int(a), int(b), int(c)) - dt.date(int(a), 6, 1)).days * 24 + int(e)
                for a, b, c, e in zip(p_y, p_t // 10000 % 100, p_t // 100 % 100, p_t % 100)])
p_j = np.rint((p_lon - 100.0) / 0.25).astype(int)
TC_AX = A[(p_y - 1979) * NHY + p_h, p_j].astype(float)                       # 同一時間
TC_AX_OTHER = A[((p_y - 1979 + 1) % NY) * NHY + p_h, p_j].astype(float)      # 對照：下一年的同一日期、時刻
TC_HOURS = np.zeros(NH, dtype=bool)
for k in range(3):
    TC_HOURS[np.minimum(HIDX + k, NH - 1)] = True
del A

mt_simple = np.load(RA + 'cache_daily_MT.npz')
MT_SIMPLE_D = np.asarray(mt_simple['mt_lat'], float)
M = np.load(OUT + 'Revision_ridge_MT_mechanism.npz')
GEN_LAT, NINO, MT_SIMPLE_Y = M['gen_lat'].astype(float), M['nino'].astype(float), M['mt_lat'].astype(float)


# ============================================================================= 距平與統計
def daily_from_hourly(x):
    return nanmean(x.reshape(ND, 24), axis=1)


def monthly_from_hourly(x):
    return np.array([nanmean(x[s:s + n]) for s, n in zip(STARTS, LENGTHS)]).reshape(NY, 6)


def anom_hourly(x):
    X = x.reshape(NY, NDY, 24)
    c = uniform_filter1d(nanmean(X, axis=0), 15, axis=0, mode='nearest')
    a = X - c[None]
    a = a - nanmean(a.reshape(NY, -1), axis=1)[:, None, None]
    return a.reshape(-1)


DOY = np.tile(np.arange(NDY), NY)
DYEAR = np.repeat(YEARS, NDY)


def anom_daily(x):
    c = uniform_filter1d(nanmean(x.reshape(NY, NDY), axis=0), 15, mode='nearest')
    a = (x.reshape(NY, NDY) - c[None])
    a = a - nanmean(a, axis=1)[:, None]
    return a.reshape(-1)


def slope(v, t):
    tm_ = t - t.mean()
    return float(np.sum(tm_ * (v - v.mean())) / np.sum(tm_ ** 2))


def detr(v, t=YF):
    ok = np.isfinite(v)
    tm_ = t - t[ok].mean()
    s = np.sum(tm_[ok] * (v[ok] - v[ok].mean())) / np.sum(tm_[ok] ** 2)
    return v - v[ok].mean() - s * tm_


def anom_monthly(m, remove_year):
    a = np.column_stack([detr(m[:, j]) for j in range(6)])
    if remove_year:
        a = a - nanmean(a, axis=1)[:, None]
    return a


def lag_stats(x, y, lags, n):
    """每年、每個落後的 (n, Σx, Σy, Σxx, Σyy, Σxy)：corr(x(t), y(t + lag))，正的 lag = x 領先"""
    S = np.zeros((NY, len(lags), 6))
    for iy in range(NY):
        a, b = x[iy * n:(iy + 1) * n], y[iy * n:(iy + 1) * n]
        fa, fb = np.isfinite(a), np.isfinite(b)
        a0, b0 = np.where(fa, a, 0.0), np.where(fb, b, 0.0)
        for il, L in enumerate(lags):
            su, sv = (slice(0, n - L), slice(L, n)) if L >= 0 else (slice(-L, n), slice(0, n + L))
            ok = fa[su] & fb[sv]
            u, v = a0[su] * ok, b0[sv] * ok
            S[iy, il] = (ok.sum(), u.sum(), v.sum(), (u * u).sum(), (v * v).sum(), (u * v).sum())
    return S


def corr_from(S):
    n, sx, sy, sxx, syy, sxy = (S[..., i] for i in range(6))
    return (n * sxy - sx * sy) / np.sqrt((n * sxx - sx ** 2) * (n * syy - sy ** 2))


def granger(cause, effect, p, n):
    """effect(t) ~ effect(t−1…t−p) [+ cause(t−1…t−p)]；回傳 F、p、樣本數、多解釋的變異比例"""
    Yv, O, Cc = [], [], []
    for iy in range(NY):
        e, c = effect[iy * n:(iy + 1) * n], cause[iy * n:(iy + 1) * n]
        we, wc = sliding_window_view(e, p + 1), sliding_window_view(c, p + 1)
        Yv.append(we[:, p])
        O.append(we[:, :p])
        Cc.append(wc[:, :p])
    Yv, O, Cc = np.concatenate(Yv), np.concatenate(O), np.concatenate(Cc)
    ok = np.isfinite(Yv) & np.all(np.isfinite(O), 1) & np.all(np.isfinite(Cc), 1)
    Yv, O, Cc = Yv[ok], O[ok], Cc[ok]
    Xr = np.column_stack([np.ones(len(Yv)), O])
    Xf = np.column_stack([Xr, Cc])
    rss_r = np.sum((Yv - Xr @ np.linalg.lstsq(Xr, Yv, rcond=None)[0]) ** 2)
    rss_f = np.sum((Yv - Xf @ np.linalg.lstsq(Xf, Yv, rcond=None)[0]) ** 2)
    df2 = len(Yv) - Xf.shape[1]
    F = ((rss_r - rss_f) / p) / (rss_f / df2)
    return F, stats.f.sf(F, p, df2), len(Yv), 1 - rss_f / rss_r


def lead_lag_report(AN, pairs, lags, n, unit, w_lead, w_lag, gr_p, tag):
    """超前落後相關、bootstrap、Granger 的輸出；回傳 {(a, b): (r, ci)}"""
    res = {}
    ia = (lags >= w_lead[0]) & (lags <= w_lead[1])
    ib = (lags >= w_lag[0]) & (lags <= w_lag[1])
    for a, b in pairs:
        S = lag_stats(AN[a], AN[b], lags, n)
        r = corr_from(S.sum(axis=0))
        bs = np.array([corr_from(S[idx].sum(axis=0)) for idx in BOOT])
        ci = np.percentile(bs, [2.5, 97.5], axis=0)
        asym = bs[:, ia].mean(axis=1) - bs[:, ib].mean(axis=1)
        j = int(np.argmax(np.abs(r)))
        j0 = int(np.where(lags == 0)[0][0])
        res[(a, b)] = (r, ci)
        SAVE[f'{tag}_r__{key(a)}__{key(b)}'] = r
        SAVE[f'{tag}_ci__{key(a)}__{key(b)}'] = ci
        out(f'   {a:<26} → {b:<18} lag 0: {r[j0]:+.3f} [{ci[0, j0]:+.3f}, {ci[1, j0]:+.3f}]; max |r| at lag {lags[j]:+d} {unit} '
            f'({r[j]:+.3f} [{ci[0, j]:+.3f}, {ci[1, j]:+.3f}]); mean r, ridge leading {w_lead[0]}…{w_lead[1]} {unit}: {r[ia].mean():+.3f}, '
            f'ridge lagging: {r[ib].mean():+.3f}; lead − lag = {r[ia].mean() - r[ib].mean():+.3f} '
            f'[{np.percentile(asym, 2.5):+.3f}, {np.percentile(asym, 97.5):+.3f}]')
        for p in gr_p:
            F1, p1, n1, g1 = granger(AN[a], AN[b], p, n)
            F2, p2, _, g2 = granger(AN[b], AN[a], p, n)
            out(f'   {"":<26}   Granger ({p} {unit}): ridge → {b}: F = {F1:.2f}, p = {p1:.2g} ({100 * g1:.2f}% extra variance); '
                f'{b} → ridge: F = {F2:.2f}, p = {p2:.2g} ({100 * g2:.2f}%); n = {n1}')
    return res


out('=' * 160)
out('WNPSH ridge and monsoon-trough (MT) axis from the original tracking algorithm: lead–lag and correlation at hourly, daily, monthly and '
    'yearly scales. Jun–Nov 1979–2024')
out('corr(X(t), Y(t + lag)); positive lag = X (ridge) leads. Brackets: 95% from a bootstrap over years (1000). ENSO not removed unless stated')
out('=' * 160)

# ============================================================================= 0. 各序列
ALL_D = {k: daily_from_hourly(v) for k, v in ALL_H.items()}
ALL_M = {k: monthly_from_hourly(v) for k, v in ALL_H.items()}
ALL_D['MT axis (daily-mean u850)'] = MT_DAYFIELD
ALL_M['MT axis (monthly-mean u850)'] = MT_MONFIELD
ALL_D['MT axis (simplified, 120–150°E mean profile)'] = MT_SIMPLE_D
AN_H = {k: anom_hourly(v) for k, v in ALL_H.items()}
AN_D = {k: anom_daily(v) for k, v in ALL_D.items()}
out('0. Series (anomaly std: hourly = day × hour climatology (15-day smoothed) and yearly mean removed; daily = 15-day smoothed daily '
    'climatology and yearly mean removed)')
out(f'   {"":<46}{"mean":>8}{"valid hours":>13}{"hourly anom std":>17}{"valid days":>12}{"daily anom std":>16}')
for k in ALL_H:
    out(f'   {k:<46}{np.nanmean(ALL_H[k]):>8.2f}{100 * np.isfinite(ALL_H[k]).mean():>12.1f}%{np.nanstd(AN_H[k]):>17.2f}'
        f'{100 * np.isfinite(ALL_D[k]).mean():>11.1f}%{np.nanstd(AN_D[k]):>16.2f}')
for k in ('MT axis (daily-mean u850)', 'MT axis (simplified, 120–150°E mean profile)'):
    out(f'   {k:<46}{np.nanmean(ALL_D[k]):>8.2f}{"":>13}{"":>17}{100 * np.isfinite(ALL_D[k]).mean():>11.1f}%{np.nanstd(AN_D[k]):>16.2f}')
out(f'   MT axis length (longitudes with a value × 0.25°): mean {0.25 * NLON_H.mean():.1f}°, 10th–90th percentile '
    f'{0.25 * np.percentile(NLON_H, 10):.1f}–{0.25 * np.percentile(NLON_H, 90):.1f}°')


def rr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[ok], b[ok])[0, 1], int(ok.sum())


out('   relations among the MT indices (daily anomalies):')
for a, b in (('MT axis', 'MT axis 120–150°E'), ('MT axis', 'MT east end'), ('MT axis', 'MT axis (daily-mean u850)'),
             ('MT axis', 'MT axis (simplified, 120–150°E mean profile)'),
             ('MT axis 120–150°E', 'MT axis (simplified, 120–150°E mean profile)')):
    r_, n_ = rr(AN_D[a], AN_D[b])
    out(f'      r({a}, {b}) = {r_:+.2f} (n = {n_})')
r_, n_ = rr(AN_H['MT axis'], (NLON_H - NLON_H.mean()).astype(float))
out(f'      r(MT axis hourly anomaly, axis length) = {r_:+.2f}: the longitude mean depends on how far the axis extends')

# ============================================================================= A. 逐時
out('-' * 160)
out('A. Hourly anomalies; lags −480 … +480 h (±20 days)')
LAGS_H = np.arange(-480, 481)
SAVE['lags_h'] = LAGS_H
PAIRS = [(r, t) for r in RID_H for t in MT_NAMES]
RES_H = lead_lag_report(AN_H, PAIRS, LAGS_H, NHY, 'h', (24, 240), (-240, -24), (24, 120), 'hourly')
out('   autocorrelation of the hourly anomalies at 1 h / 24 h / 120 h: ' + '; '.join(
    f'{k}: ' + ' / '.join(f'{corr_from(lag_stats(AN_H[k], AN_H[k], np.array([L]), NHY).sum(axis=0))[0]:.2f}' for L in (1, 24, 120))
    for k in (MAIN_R, 'wind ridge (no threshold)', 'MT axis', 'MT axis 120–150°E')))

# ============================================================================= B. 逐日
out('-' * 160)
out('B. Daily anomalies (daily means of the hourly indices); lags −20 … +20 d')
LAGS_D = np.arange(-20, 21)
SAVE['lags_d'] = LAGS_D
PAIRS_D = PAIRS + [(r, 'MT axis (daily-mean u850)') for r in RID_H] + [(MAIN_R, 'MT axis (simplified, 120–150°E mean profile)')]
RES_D = lead_lag_report(AN_D, PAIRS_D, LAGS_D, NDY, 'd', (1, 10), (-10, -1), (5,), 'daily')
RLAGS = np.arange(-10, 21)
SAVE['rlags'] = RLAGS
for rname in (MAIN_R, 'wind ridge (no threshold)'):
    ra = AN_D[rname]
    q33, q67 = np.nanpercentile(ra, [33.3, 66.7])

    def at_lag(sel, L):
        t = np.where(sel)[0]
        t2 = t + L
        ok = (t2 >= 0) & (t2 < ND)
        t, t2 = t[ok], t2[ok]
        return t2[DYEAR[t2] == DYEAR[t]]
    targets = (rname, 'MT axis', 'MT axis 120–150°E', 'MT east end')
    resp = {t: np.array([nanmean(AN_D[t][at_lag(ra >= q67, L)]) - nanmean(AN_D[t][at_lag(ra <= q33, L)]) for L in RLAGS])
            for t in targets}
    for t in targets:
        SAVE[f'resp__{key(rname)}__{key(t)}'] = resp[t]
    out(f'   composite on {rname} terciles (north ≥ {q67:+.2f}°, south ≤ {q33:+.2f}°): north − south difference at lag L days')
    out('   ' + f'{"lag":>8}' + ''.join(f'{t[:20]:>22}' for t in ('ridge', 'MT axis', 'MT axis 120–150°E', 'MT east end (°E)')))
    for L in (-5, -2, 0, 2, 5, 7, 10, 15):
        j = int(np.where(RLAGS == L)[0][0])
        out('   ' + f'{L:>+8d}' + ''.join(f'{resp[t][j]:>+22.2f}' for t in targets))

# ============================================================================= C. 逐月
out('-' * 160)
out('C. Monthly (monthly means of the hourly indices; calendar-month climatology and the linear trend of each calendar month removed); '
    'r(ridge(m), MT(m + k)) within the same year')
KS = np.arange(-2, 3)
SAVE['lags_m'] = KS


def mon_lag(xm, ym, k):
    u, v = (xm[:, :6 - k], ym[:, k:]) if k >= 0 else (xm[:, -k:], ym[:, :6 + k])
    return u, v


def mon_corr(xm, ym, k, idx=None):
    u, v = mon_lag(xm, ym, k)
    if idx is not None:
        u, v = u[idx], v[idx]
    u, v = u.ravel(), v.ravel()
    ok = np.isfinite(u) & np.isfinite(v)
    return np.corrcoef(u[ok], v[ok])[0, 1]


for remove_year, label in ((False, 'interannual part kept'), (True, 'each year\'s Jun–Nov mean also removed (within-season only)')):
    out(f'   --- {label}; n = 46 × (6 − |k|) month pairs')
    out(f'   {"":<28}{"":<30}' + ''.join(f'{"k = " + format(k, "+d"):>24}' for k in KS))
    AM = {k_: anom_monthly(v, remove_year) for k_, v in ALL_M.items()}
    for rname in RID_H:
        for t in MT_NAMES + ['MT axis (monthly-mean u850)']:
            cells = []
            vals, cis = [], []
            for k in KS:
                r_ = mon_corr(AM[rname], AM[t], k)
                bs = np.array([mon_corr(AM[rname], AM[t], k, idx) for idx in BOOT])
                lo, hi = np.percentile(bs, [2.5, 97.5])
                vals.append(r_)
                cis.append((lo, hi))
                cells.append(f'{r_:+.2f} [{lo:+.2f}, {hi:+.2f}]{"*" if lo * hi > 0 else " "}')
            SAVE[f'monthly{"_within" if remove_year else ""}_r__{key(rname)}__{key(t)}'] = np.array(vals)
            SAVE[f'monthly{"_within" if remove_year else ""}_ci__{key(rname)}__{key(t)}'] = np.array(cis).T
            out(f'   {rname:<28}{t:<30}' + ''.join(f'{c:>24}' for c in cells))
out('   * = bootstrap 95% interval excludes 0. k = +1: ridge of month m with MT of month m + 1 (ridge leads)')

# ============================================================================= D. 年值
out('-' * 160)
out('D. Yearly (Jun–Nov mean of the monthly means); linear trend removed for the correlations')


def trd(v):
    s, _, p, ci = ru.trend_eff(YF, v)
    return f'{10 * s:+.2f} ± {10 * ci:.2f} (p = {p:.3f})'


def pcorr(a, b, k=0):
    r = float(np.corrcoef(a, b)[0, 1])
    df = len(a) - 3 - k
    t = r * np.sqrt(df / max(1.0 - r * r, 1e-12))
    return r, float(2 * stats.t.sf(abs(t), df))


def resid(v, z):
    z = np.atleast_2d(z.T).T
    Am = np.column_stack([np.ones(len(v)), z])
    return v - Am @ np.linalg.lstsq(Am, v, rcond=None)[0]


def ols(y, X):
    X = np.atleast_2d(X.T).T
    Am = np.column_stack([np.ones(len(y)), X])
    coef = np.linalg.lstsq(Am, y, rcond=None)[0]
    res = y - Am @ coef
    return coef[1:], 1.0 - np.sum(res ** 2) / np.sum((y - y.mean()) ** 2)


def shares(y, xs, enso=None, idx=None):
    """去趨勢迴歸 y ~ xs；回傳 (b, R², 各因子趨勢中一致的部分 b·trend(x)（每 10 年），y 的趨勢)"""
    t = YF if idx is None else YF[idx]
    yy = y if idx is None else y[idx]
    X = [x if idx is None else x[idx] for x in xs]
    yd = detr(yy, t)
    Xd = np.column_stack([detr(x, t) for x in X])
    if enso is not None:
        e = detr(enso if idx is None else enso[idx], t)
        yd = resid(yd, e)
        Xd = np.column_stack([resid(Xd[:, j], e) for j in range(Xd.shape[1])])
    b, r2 = ols(yd, Xd)
    cong = np.array([b[j] * slope(X[j], t) * 10 for j in range(len(X))])
    return b, r2, cong, slope(yy, t) * 10


BOOT5 = rng.integers(0, NY, size=(5000, NY))


def boot_shares(y, xs, enso=None):
    bs, sh = [], []
    for idx in BOOT5:
        b, _, cong, ty_ = shares(y, xs, enso, idx)
        bs.append(b)
        sh.append(100 * np.append(cong, cong.sum()) / ty_)
    q = lambda a: np.percentile(np.array(a), [2.5, 97.5], axis=0)  # noqa: E731
    return q(bs), q(sh)


YR = {k: nanmean(v, axis=1) for k, v in ALL_M.items()}
for k in RID_H:                         # 脊線年值沿用 Revision_ridge_MT_mechanism.npz（Revision_genesis_shares.py 用的同一組）
    YR[k] = M['ridge_' + k.replace(' ', '_')].astype(float)
YR['MT axis at TC times (Figure 9)'] = MT_TC_Y
YR['MT axis (simplified, 120–150°E mean profile)'] = MT_SIMPLE_Y
for k, v in YR.items():
    assert np.isfinite(v).all(), k
    SAVE[f'yearly__{key(k)}'] = v
SAVE['gen_lat'] = GEN_LAT
MT_Y_NAMES = ['MT axis', 'MT axis 120–150°E', 'MT axis (monthly-mean u850)', 'MT axis at TC times (Figure 9)',
              'MT axis (simplified, 120–150°E mean profile)', 'MT east end']
out('   trends per decade: ' + '; '.join(f'{k}: {trd(YR[k])}' for k in list(RID_H) + MT_Y_NAMES) + f'; genesis latitude: {trd(GEN_LAT)}')
out('   detrended r between the yearly MT indices: ' + '; '.join(
    f'{a} vs {b}: {pcorr(detr(YR[a]), detr(YR[b]))[0]:+.2f}' for a, b in (
        ('MT axis', 'MT axis at TC times (Figure 9)'), ('MT axis', 'MT axis 120–150°E'),
        ('MT axis', 'MT axis (simplified, 120–150°E mean profile)'), ('MT axis', 'MT axis (monthly-mean u850)'),
        ('MT axis at TC times (Figure 9)', 'MT axis (simplified, 120–150°E mean profile)'))))
out(f'   {"detrended r (p); ENSO removed r (p)":<30}' + ''.join(f'{t[:30]:>34}' for t in MT_Y_NAMES))
en = detr(NINO)
for rname in RID_H:
    cells = []
    for t in MT_Y_NAMES:
        a, b = detr(YR[rname]), detr(YR[t])
        r1, p1 = pcorr(a, b)
        r2, p2 = pcorr(resid(a, en), resid(b, en), 1)
        cells.append(f'{r1:+.2f} ({p1:.3f}); {r2:+.2f} ({p2:.3f})')
    out(f'   {rname:<30}' + ''.join(f'{c:>34}' for c in cells))
out('   year-to-year lag (detrended): r(ridge(y), MT axis(y + k)): ' + '; '.join(
    f'k = {k:+d}: {np.corrcoef(detr(YR[MAIN_R])[max(0, -k):NY - max(0, k)], detr(YR["MT axis"])[max(0, k):NY - max(0, -k)])[0, 1]:+.2f}'
    for k in (-1, 0, 1)))

out('   genesis latitude ~ ridge and MT axis (detrended coefficients; share = b × trend(factor) / trend(genesis latitude))')
for rname in (MAIN_R, 'wind ridge (no threshold)'):
    for t in ('MT axis', 'MT axis at TC times (Figure 9)', 'MT axis 120–150°E', 'MT axis (simplified, 120–150°E mean profile)'):
        x, m = YR[rname], YR[t]
        for enso, lab in ((None, 'ENSO retained'), (NINO, 'ENSO removed ')):
            b1, r2x, c1, ty_ = shares(GEN_LAT, [x], enso)
            b2, r2m, c2, _ = shares(GEN_LAT, [m], enso)
            b, r2, cong, _ = shares(GEN_LAT, [x, m], enso)
            qb, qs = boot_shares(GEN_LAT, [x, m], enso)
            _, qs1 = boot_shares(GEN_LAT, [x], enso)
            _, qs2 = boot_shares(GEN_LAT, [m], enso)
            rxm = pcorr(detr(x), detr(m))[0] if enso is None else pcorr(resid(detr(x), en), resid(detr(m), en), 1)[0]
            out(f'   {rname} + {t} ({lab}); r(ridge, MT) = {rxm:+.2f}')
            out(f'      alone: ridge b = {b1[0]:+.3f}, R² = {100 * r2x:.0f}%, share {100 * c1[0] / ty_:.0f}% [{qs1[0, 0]:.0f}, {qs1[1, 0]:.0f}]; '
                f'MT b = {b2[0]:+.3f}, R² = {100 * r2m:.0f}%, share {100 * c2[0] / ty_:.0f}% [{qs2[0, 0]:.0f}, {qs2[1, 0]:.0f}]')
            out(f'      together: ridge b = {b[0]:+.3f} [{qb[0, 0]:+.2f}, {qb[1, 0]:+.2f}], MT b = {b[1]:+.3f} [{qb[0, 1]:+.2f}, {qb[1, 1]:+.2f}]; '
                f'R² = {100 * r2:.0f}%; variance unique to ridge {100 * (r2 - r2m):.0f}%, unique to MT {100 * (r2 - r2x):.0f}%, '
                f'shared {100 * (r2x + r2m - r2):.0f}%; trend share: ridge {100 * cong[0] / ty_:.0f}% [{qs[0, 0]:.0f}, {qs[1, 0]:.0f}], '
                f'MT {100 * cong[1] / ty_:.0f}% [{qs[0, 1]:.0f}, {qs[1, 1]:.0f}], together {100 * cong.sum() / ty_:.0f}% '
                f'[{qs[0, 2]:.0f}, {qs[1, 2]:.0f}]')

# ============================================================================= E. TC 與軸線
out('-' * 160)
out('E. TC centres and the u850 = 0 axis (a TC has westerlies to its south and easterlies to its north, so the zero line passes through it)')
for lab, ax_ in (('same time', TC_AX), ('same date and hour in the next year (reference)', TC_AX_OTHER)):
    ok = np.isfinite(ax_)
    dd = np.abs(ax_[ok] - p_lat[ok])
    out(f'   {lab:<48} TC points {len(ax_)}; axis has a value at the TC longitude: {100 * ok.mean():.1f}%; of these, |axis − TC latitude| '
        f'≤ 0.5°: {100 * (dd <= 0.5).mean():.1f}%, ≤ 1°: {100 * (dd <= 1).mean():.1f}%, ≤ 2°: {100 * (dd <= 2).mean():.1f}%; '
        f'r(axis latitude, TC latitude) = {np.corrcoef(ax_[ok], p_lat[ok])[0, 1]:+.2f}')
out(f'   hours with at least one TC (34 kt, no ET; 3-hourly TC times each counted as 3 h): {100 * TC_HOURS.mean():.1f}% of all Jun–Nov hours')
x_ = MT_H['MT axis']
out(f'   MT axis (longitude mean): mean at TC hours {np.nanmean(x_[TC_HOURS]):.2f}°N, other hours {np.nanmean(x_[~TC_HOURS]):.2f}°N; '
    f'hourly anomaly std at TC hours {np.nanstd(AN_H["MT axis"][TC_HOURS]):.2f}°, other hours {np.nanstd(AN_H["MT axis"][~TC_HOURS]):.2f}°')
out('=' * 160)

with open(OUT + 'Revision_ridge_MT_original_leadlag.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines) + '\n')
np.savez_compressed(OUT + 'Revision_ridge_MT_original_leadlag.npz', years=YEARS, **SAVE)
print('saved')
