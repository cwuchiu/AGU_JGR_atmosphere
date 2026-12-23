#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[review] R2.3：WNPSH 脊線、季風槽 (MT) 與低層渦度三者的關係（逐時資料 → 日平均）(2026-12-05)

資料（全部由逐時資料做日平均）
  * 脊線緯度：WNPSH_ridge_lat_1979_2024.nc（P4u 5880 主區塊的脊線，與正文相同）
  * u850、v850：/Dellwork5/cwuchiu/SH/UV_hourly_850.nc；u500：/Dellwork5/cwuchiu/SH/UV_hourly_500.nc
  * Z500：/Dellwork4/cwuchiu/Tvbar_hourly.nc 的 hgt500（ERA5；距平分析扣掉了逐日氣候與各年季節平均）
  * 颱風：與 Figure 8 相同的 IBTrACS 篩選（Review_WNPSH_attribution.load_ibtracs），生成 = 第一個點
120–150°E 平均的經向剖面上的指標（與 Review_genesis_mediation 的 MT 軸相同經度）
  * MT 軸：u850 由南側西風轉北側東風、3–30°N 間最北的零線（與 Review_genesis_mediation 相同）
  * 渦度帶軸：ζ850（球面差分）剖面 1.25° 滑動平均後，5–30°N 的最大值緯度；渦度帶強度 = 該最大值
  * 不用門檻的脊線：Z500 剖面 10–45°N 的最大值緯度；u500 由南側東風轉北側西風、轉變最強的零線
分析
  1. 氣候剖面與早期 / 晚期的位置
  2. 年值：各指標趨勢、彼此距離的趨勢（是否一起北移）、去趨勢相關
  3. 逐日距平（扣逐日氣候、各年季節平均）：超前落後相關、雙向 Granger、條件 Granger（控制第三個變數）
  4. 合成：脊線日距平上 / 下三分位（偏北 / 偏南）之後各落後天數的指標差，與 0、+5 天的 ζ850、850 風、Z500 距平差
  5. 逐颱風：生成前 7–3 天脊線距平 → 生成前 2–1 天 MT 軸 / 渦度帶軸距平 → 生成緯度（平行中介，bootstrap）；
     依生成前脊線距平三分位的生成緯度
輸出：review_analyses/Review_ridge_MT_vorticity.txt、.png、cache_daily_profiles.npz
"""
import calendar
import datetime as dt
import os
import warnings

os.environ['OMP_NUM_THREADS'] = '1'
from multiprocessing import Pool  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import cartopy.crs as ccrs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import netCDF4 as nc  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.ndimage import uniform_filter, uniform_filter1d  # noqa: E402

import review_utils as ru  # noqa: E402
import Review_WNPSH_attribution as A  # noqa: E402

OUT = ru.OUT_DIR
UV850 = '/Dellwork5/cwuchiu/SH/UV_hourly_850.nc'
RIDGE = ru.AGU_DIR + 'WNPSH_ridge_lat_1979_2024.nc'
CACHE = OUT + 'cache_daily_profiles.npz'
NPROC = 8
YEARS, NY = ru.YEARS, ru.NY
LATE_Y = ru.is_late(YEARS)
STARTS, LENGTHS = ru.hourly_month_starts()
JJASON = [(y, m) for y in YEARS for m in ru.MONTHS]
LAT, LON = ru.LAT, ru.LON                       # 50 → 0、100 → 180（0.25°）
LATN = LAT[::-1]                                # 0 → 50
LAT1, LON1 = LAT[::4], LON[::4]                 # 1°
A_E = 6.371e6
PHI = np.deg2rad(LAT)[:, None]
LAM = np.deg2rad(LON)
BOX = (LON >= 120) & (LON <= 150)
rng = np.random.default_rng(2026)
lines = []


def out(s=''):
    print(s, flush=True)
    lines.append(s)


DATES = []
for y, m in JJASON:
    for d in range(1, calendar.monthrange(y, m)[1] + 1):
        DATES.append(dt.date(y, m, d))
DAY_INDEX = {d: i for i, d in enumerate(DATES)}
ND = len(DATES)
DYEAR = np.array([d.year for d in DATES])
DOY = np.array([(d - dt.date(d.year, 6, 1)).days for d in DATES])
LATE_D = DYEAR >= ru.SPLIT_YEAR


# ============================================================================= 1. 逐日場（快取）
def rel_vort(u, v):
    dvdx = np.gradient(v, LAM, axis=-1) / (A_E * np.cos(PHI))
    dudy = np.gradient(u * np.cos(PHI), np.deg2rad(LAT), axis=-2) / (A_E * np.cos(PHI))
    return dvdx - dudy


def daily(var, f, s, n, scale=1.0):
    with nc.Dataset(f) as d:
        d.set_auto_mask(False)
        x = np.asarray(d.variables[var][s:s + n], dtype=np.float32)
    return (x.reshape(n // 24, 24, x.shape[1], x.shape[2]).mean(axis=1) * scale).astype(np.float64)


def coarse(a):
    """5×5（1.25°）平滑後取 1° 格點"""
    return uniform_filter(a, size=(1, 5, 5), mode='nearest')[:, ::4, ::4].astype(np.float32)


def month_worker(i):
    s, n = int(STARTS[i]), int(LENGTHS[i])
    u = daily('U', UV850, s, n)
    v = daily('V', UV850, s, n)
    u5 = daily('U', ru.UV500_FILE, s, n)
    z5 = daily('hgt500', ru.TV_FILE, s, n, ru.HGT_SCALE)
    vo = rel_vort(u, v)
    o = {'u850_prof': u[:, :, BOX].mean(2), 'vor_prof': vo[:, :, BOX].mean(2),
         'u500_prof': u5[:, :, BOX].mean(2), 'z500_prof': z5[:, :, BOX].mean(2),
         'u850': coarse(u), 'v850': coarse(v), 'vor850': coarse(vo), 'z500': coarse(z5)}
    return {k: v.astype(np.float32) for k, v in o.items()}


if os.path.exists(CACHE):
    C = dict(np.load(CACHE))
    print('loaded', CACHE, flush=True)
else:
    print('daily fields from hourly u850, v850, u500, Z500 ...', flush=True)
    with Pool(NPROC) as pool:
        r = pool.map(month_worker, range(len(JJASON)), chunksize=1)
    C = {k: np.concatenate([a[k] for a in r]) for k in r[0]}
    np.savez(CACHE, **C)
    print('saved', CACHE, flush=True)


# ============================================================================= 2. 剖面指標
def mt_axis(p):
    lat, prof = LATN[LATN <= 30], p[::-1][LATN <= 30]
    ok = np.where((lat[:-1] >= 3) & (prof[:-1] >= 0) & (prof[1:] < 0))[0]
    if not len(ok):
        return np.nan
    j = ok[-1]
    return lat[j] + (0 - prof[j]) * (lat[j + 1] - lat[j]) / (prof[j + 1] - prof[j])


def vort_axis(p):
    prof = uniform_filter1d(p[::-1].astype(np.float64), 5, mode='nearest')
    sel = np.where((LATN >= 5) & (LATN <= 30))[0]
    j = sel[np.argmax(prof[sel])]
    return LATN[j], prof[j]


def z_ridge(p):
    prof = uniform_filter1d(p[::-1].astype(np.float64), 5, mode='nearest')
    sel = np.where((LATN >= 10) & (LATN <= 45))[0]
    return LATN[sel[np.argmax(prof[sel])]]


def u500_zero(p):
    prof = p[::-1].astype(np.float64)
    ok = np.where((LATN[:-1] >= 10) & (LATN[1:] <= 45) & (prof[:-1] < 0) & (prof[1:] >= 0))[0]
    if not len(ok):
        return np.nan
    strength = [prof[min(j + 8, len(prof) - 1)] - prof[max(j - 8, 0)] for j in ok]   # ±2° 的 u 差
    j = ok[int(np.argmax(strength))]
    return LATN[j] + (0 - prof[j]) * (LATN[j + 1] - LATN[j]) / (prof[j + 1] - prof[j])


with nc.Dataset(RIDGE) as d:
    rh = np.asarray(d.variables['ridge_lat_hourly'][:], dtype=np.float64).reshape(ND, 24)
with warnings.catch_warnings():
    warnings.simplefilter('ignore', RuntimeWarning)
    IDX = {'ridge': np.nanmean(rh, axis=1)}
IDX['MT axis'] = np.array([mt_axis(p) for p in C['u850_prof']])
va = np.array([vort_axis(p) for p in C['vor_prof']])
IDX['vorticity axis'], VMAX = va[:, 0], va[:, 1]
IDX['Z500 ridge (120–150°E, no threshold)'] = np.array([z_ridge(p) for p in C['z500_prof']])
IDX['u500 = 0 line'] = np.array([u500_zero(p) for p in C['u500_prof']])
mt_cache = np.load(OUT + 'cache_daily_MT.npz')
same = np.isfinite(mt_cache['mt_lat']) & np.isfinite(IDX['MT axis'])
out('Daily indices (120–150°E mean profiles; daily means of hourly data)')
out(f'  check: MT axis vs cache_daily_MT.npz max |diff| = {np.max(np.abs(mt_cache["mt_lat"][same] - IDX["MT axis"][same])):.3g}°')
for k, x in IDX.items():
    out(f'  {k:<38} mean {np.nanmean(x):6.2f}°N  valid days {100 * np.isfinite(x).mean():5.1f}%  '
        f'early {np.nanmean(x[~LATE_D]):6.2f}  late {np.nanmean(x[LATE_D]):6.2f}  late−early {np.nanmean(x[LATE_D]) - np.nanmean(x[~LATE_D]):+.2f}°')
out(f'  vorticity axis at the 5°N / 30°N search limits on {100 * np.mean(np.isin(IDX["vorticity axis"], [5.0, 30.0])):.1f}% of days')
out(f'  max ζ850 of the profile: mean {1e5 * VMAX.mean():.2f}×10⁻⁵ s⁻¹, late−early {1e5 * (VMAX[LATE_D].mean() - VMAX[~LATE_D].mean()):+.3f}×10⁻⁵ s⁻¹')
mtd = IDX['vorticity axis'] - IDX['MT axis']
out(f'  vorticity axis − MT axis: mean {np.nanmean(mtd):+.2f}°, |diff| < 2° on {100 * np.nanmean(np.abs(mtd) < 2):.0f}% of days with an MT')


# ============================================================================= 3. 年值
def yearly(x):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.array([np.nanmean(x[DYEAR == y]) for y in YEARS])


gd = np.load(OUT + 'Review_genesis_drivers.npz')
YR = {k: yearly(x) for k, x in IDX.items()}
YR['vorticity max (×10⁻⁵ s⁻¹)'] = yearly(1e5 * VMAX)
YR['genesis lat'] = gd['gen_lat']
YR['GPI-vorticity centroid lat (monthly)'] = gd['cen_vort'][:, 1]
out('')
out('Yearly (JJASON mean of daily values): trend per decade (95% CI, effective-d.o.f. p)')
for k, y in YR.items():
    s, _, p, ci = ru.trend_eff(YEARS, y)
    out(f'  {k:<40} mean {np.nanmean(y):7.2f}  trend {s * 10:+.3f} ± {ci * 10:.3f} (p={p:.3f})')
out('  distances (does the system shift as a whole?)')
for a, b in (('ridge', 'MT axis'), ('ridge', 'vorticity axis'), ('MT axis', 'vorticity axis'),
             ('vorticity axis', 'genesis lat'), ('MT axis', 'genesis lat'), ('ridge', 'genesis lat')):
    y = YR[a] - YR[b]
    s, _, p, ci = ru.trend_eff(YEARS, y)
    out(f'    {a} − {b:<16} mean {np.nanmean(y):+6.2f}°  trend {s * 10:+.3f} ± {ci * 10:.3f}/dec (p={p:.3f})')
keys = ['ridge', 'Z500 ridge (120–150°E, no threshold)', 'u500 = 0 line', 'MT axis', 'vorticity axis',
        'vorticity max (×10⁻⁵ s⁻¹)', 'genesis lat']
out('  detrended correlations of yearly values (|r| > 0.29 is p < 0.05 for n = 46)')
out('    ' + ''.join(f'{k[:14]:>16}' for k in keys))
for a in keys:
    out(f'    {a[:14]:<14}' + ''.join(f'{ru.corr(YR[a], YR[b], detrend=True)[0]:>16.2f}' for b in keys))


# ============================================================================= 4. 逐日距平：超前落後與 Granger
def anom(x):
    c = np.array([np.nanmean(x[DOY == k]) for k in range(183)])
    c = uniform_filter1d(c, 15, mode='nearest')
    a = x - c[DOY]
    for y in YEARS:
        s = DYEAR == y
        a[s] -= np.nanmean(a[s])
    return a


AN = {k: anom(x) for k, x in IDX.items()}
AN['vorticity max'] = anom(1e5 * VMAX)


def lagcorr(x, y, lag):
    xs, ys = [], []
    for yr in YEARS:
        idx = np.where(DYEAR == yr)[0]
        if lag >= 0:
            a, b = x[idx[:len(idx) - lag]], y[idx[lag:]]
        else:
            a, b = x[idx[-lag:]], y[idx[:len(idx) + lag]]
        xs.append(a)
        ys.append(b)
    a, b = np.concatenate(xs), np.concatenate(ys)
    ok = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[ok], b[ok])[0, 1]


def granger(cause, effect, p=5, control=None):
    Yv, O, Cc, K = [], [], [], []
    for yr in YEARS:
        idx = np.where(DYEAR == yr)[0]
        e, c = effect[idx], cause[idx]
        k = control[idx] if control is not None else None
        for t in range(p, len(idx)):
            Yv.append(e[t])
            O.append(e[t - p:t][::-1])
            Cc.append(c[t - p:t][::-1])
            K.append(k[t - p:t][::-1] if k is not None else np.zeros(0))
    Yv, O, Cc, K = np.array(Yv), np.array(O), np.array(Cc), np.array(K)
    ok = np.isfinite(Yv) & np.all(np.isfinite(O), 1) & np.all(np.isfinite(Cc), 1) & np.all(np.isfinite(K), 1)
    Yv, O, Cc, K = Yv[ok], O[ok], Cc[ok], K[ok]
    Xr = np.column_stack([np.ones(len(Yv)), O, K])
    Xf = np.column_stack([Xr, Cc])
    rss_r = np.sum((Yv - Xr @ np.linalg.lstsq(Xr, Yv, rcond=None)[0]) ** 2)
    rss_f = np.sum((Yv - Xf @ np.linalg.lstsq(Xf, Yv, rcond=None)[0]) ** 2)
    df2 = len(Yv) - Xf.shape[1]
    F = ((rss_r - rss_f) / p) / (rss_f / df2)
    return F, stats.f.sf(F, p, df2), len(Yv), 1 - rss_f / rss_r


LAGS = np.arange(-15, 16)
PAIRS = [('ridge', 'MT axis'), ('ridge', 'vorticity axis'), ('MT axis', 'vorticity axis'),
         ('Z500 ridge (120–150°E, no threshold)', 'MT axis'), ('u500 = 0 line', 'MT axis'), ('ridge', 'vorticity max')]
LC = {pr: np.array([lagcorr(AN[pr[0]], AN[pr[1]], L) for L in LAGS]) for pr in PAIRS}
out('')
out('Daily anomalies: corr(X(t), Y(t + lag)); positive lag = X leads')
for (a, b), cc in LC.items():
    j = int(np.argmax(np.abs(cc)))
    out(f'  {a[:24]:<24} → {b:<15} lag 0: {cc[LAGS == 0][0]:+.2f}  max |r| at lag {LAGS[j]:+d} ({cc[j]:+.2f})  '
        f'mean r lags +1…+10 {cc[(LAGS >= 1) & (LAGS <= 10)].mean():+.3f}, −10…−1 {cc[(LAGS <= -1) & (LAGS >= -10)].mean():+.3f}')
out('  Granger (5-day lags; F, p, extra variance explained)')
for a, b in PAIRS[:5]:
    F1, p1, n1, g1 = granger(AN[a], AN[b])
    F2, p2, _, g2 = granger(AN[b], AN[a])
    out(f'    {a[:24]:<24} → {b:<15} F = {F1:6.2f} (p = {p1:.2g}, {100 * g1:.2f}%)   reverse F = {F2:5.2f} (p = {p2:.2g}, {100 * g2:.2f}%)   n = {n1}')
out('  conditional Granger (5-day lags of the third variable added to both models)')
for cause, eff, ctl in (('ridge', 'vorticity axis', 'MT axis'), ('ridge', 'MT axis', 'vorticity axis'),
                        ('MT axis', 'vorticity axis', 'ridge'), ('vorticity axis', 'MT axis', 'ridge')):
    F1, p1, n1, g1 = granger(AN[cause], AN[eff], control=AN[ctl])
    out(f'    {cause} → {eff} | {ctl}: F = {F1:6.2f} (p = {p1:.2g}, {100 * g1:.2f}%)')


# ============================================================================= 5. 合成：脊線偏北 vs 偏南
ra = AN['ridge']
q33, q67 = np.nanpercentile(ra, [33.3, 66.7])
NORTH, SOUTH = ra >= q67, ra <= q33
r1 = lagcorr(ra, ra, 1)
TAU = (1 + r1) / (1 - r1)


def at_lag(sel, L):
    t = np.where(sel)[0]
    t2 = t + L
    ok = (t2 >= 0) & (t2 < ND)
    t, t2 = t[ok], t2[ok]
    return t2[DYEAR[t2] == DYEAR[t]]


RLAGS = np.arange(-10, 21)
RESP = {}
for k in ('ridge', 'Z500 ridge (120–150°E, no threshold)', 'u500 = 0 line', 'MT axis', 'vorticity axis', 'vorticity max'):
    RESP[k] = np.array([np.nanmean(AN[k][at_lag(NORTH, L)]) - np.nanmean(AN[k][at_lag(SOUTH, L)]) for L in RLAGS])
out('')
out(f'Composites on ridge anomaly terciles (north: ≥ {q67:+.2f}°, south: ≤ {q33:+.2f}°; lag-1 autocorrelation {r1:.2f}, '
    f'decorrelation factor {TAU:.1f})')
out('  north − south difference of each index at lag L (days after the ridge anomaly)')
out('  ' + f'{"lag":>6}' + ''.join(f'{k[:18]:>20}' for k in RESP))
for L in (-5, 0, 2, 5, 7, 10, 15):
    j = int(np.where(RLAGS == L)[0][0])
    out('  ' + f'{L:>+6d}' + ''.join(f'{RESP[k][j]:>+20.2f}' for k in RESP))


def map_anom(X):
    X = X.astype(np.float32)
    clim = np.stack([X[DOY == k].mean(0) for k in range(183)])
    clim = uniform_filter1d(clim, 15, axis=0, mode='nearest')
    a = X - clim[DOY]
    for y in YEARS:
        s = DYEAR == y
        a[s] -= a[s].mean(0)
    return a


MA = {k: map_anom(C[k]) for k in ('u850', 'v850', 'vor850', 'z500')}


def comp_diff(X, L):
    iN, iS = at_lag(NORTH, L), at_lag(SOUTH, L)
    a, b = X[iN], X[iS]
    d = a.mean(0) - b.mean(0)
    nN, nS = len(iN) / TAU, len(iS) / TAU
    se = np.sqrt(a.var(0, ddof=1) / nN + b.var(0, ddof=1) / nS)
    p = 2 * stats.t.sf(np.abs(d / se), nN + nS - 2)
    return d, p


MAPS = {L: {k: comp_diff(MA[k], L) for k in MA} for L in (0, 5)}
PROF = {}
for L in (0, 5):
    for nm, sel in (('north', NORTH), ('south', SOUTH)):
        i = at_lag(sel, L)
        PROF[(L, nm)] = {k: C[k][i].mean(0) for k in ('u850_prof', 'vor_prof', 'u500_prof')}
for L in (0, 5):
    for k, lab in (('u850_prof', 'MT axis'), ('vor_prof', 'vorticity axis')):
        f = mt_axis if k == 'u850_prof' else (lambda p: vort_axis(p)[0])
        out(f'  composite-mean profile at lag {L:+d}: {lab} north-ridge {f(PROF[(L, "north")][k]):.2f}°N, '
            f'south-ridge {f(PROF[(L, "south")][k]):.2f}°N')


# ============================================================================= 6. 逐颱風
def detr(x):
    t = np.arange(len(x), dtype=float)
    ok = np.isfinite(x)
    return x - np.polyval(np.polyfit(t[ok], x[ok], 1), t)


def z(x):
    return (x - np.nanmean(x)) / np.nanstd(x)


def ols(Y, Xs):
    X = np.column_stack([np.ones(len(Y))] + list(Xs))
    b, *_ = np.linalg.lstsq(X, Y, rcond=None)
    e = Y - X @ b
    dof = len(Y) - X.shape[1]
    se = np.sqrt(np.diag(np.sum(e * e) / dof * np.linalg.inv(X.T @ X)))
    return b[1:], 2 * stats.t.sf(np.abs(b[1:] / se[1:]), dof)


def parallel_mediation(X, Ms, Y, nboot=3000):
    X, Y = z(X), z(Y)
    Ms = [z(m) for m in Ms]

    def core(i):
        a = [ols(m[i], [X[i]])[0][0] for m in Ms]
        bb = ols(Y[i], [X[i]] + [m[i] for m in Ms])[0]
        c = ols(Y[i], [X[i]])[0][0]
        ind = [a[k] * bb[1 + k] for k in range(len(Ms))]
        return [c, bb[0]] + a + list(bb[1:]) + ind + [sum(ind)]
    est = np.array(core(np.arange(len(X))))
    bs = np.array([core(rng.choice(len(X), len(X))) for _ in range(nboot)])
    return est, np.percentile(bs, [2.5, 97.5], axis=0)


tracks = A.load_ibtracs()
rows = []
for (yi, lo, la, tt) in tracks:
    s = tt[0].decode() if isinstance(tt[0], bytes) else str(tt[0])
    d0 = dt.date(int(s[:4]), int(s[5:7]), int(s[8:10]))
    if d0 not in DAY_INDEX:
        continue
    i0 = DAY_INDEX[d0]
    w7 = [i0 - k for k in range(3, 8)]
    w2 = [i0 - 2, i0 - 1]
    if min(w7) < 0 or DATES[min(w7)].year != d0.year:
        continue
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        rows.append([d0.month, lo[0], la[0]] + [np.nanmean(AN[k][w7]) for k in ('ridge', 'MT axis', 'vorticity axis')]
                    + [np.nanmean(AN[k][w2]) for k in ('ridge', 'MT axis', 'vorticity axis')])
T = np.array(rows, dtype=float)
mo_t, glon_t, glat_t = T[:, 0], T[:, 1], T[:, 2]
r7, m7, v7, r2, m2, v2 = T[:, 3:].T
gl_a = glat_t.copy()
for m in ru.MONTHS:
    gl_a[mo_t == m] -= np.nanmean(glat_t[mo_t == m])
out('')
out(f'Per-TC analysis ({len(T)} TCs; genesis-latitude anomaly from the monthly mean; predictors = daily anomalies)')
ok = np.isfinite(gl_a) & np.isfinite(r7) & np.isfinite(m2) & np.isfinite(v2)
for lab, Xs in (('ridge(−7…−3)', [r7]), ('MT axis(−2…−1)', [m2]), ('vorticity axis(−2…−1)', [v2]),
                ('ridge(−7…−3) + MT(−2…−1) + vort(−2…−1)', [r7, m2, v2])):
    b, p = ols(z(gl_a[ok]), [z(x[ok]) for x in Xs])
    out(f'  genesis lat ~ {lab:<42}: β = ' + ', '.join(f'{bb:+.2f} (p={pv:.2g})' for bb, pv in zip(b, p)) + f'  n = {ok.sum()}')
est, ci = parallel_mediation(r7[ok], [m2[ok], v2[ok]], gl_a[ok])
names = ['total c', "direct c'", 'a (ridge→MT)', 'a (ridge→vort)', 'b (MT→gen|·)', 'b (vort→gen|·)',
         'indirect via MT', 'indirect via vort', 'indirect total']
out('  parallel mediation ridge(−7…−3) → [MT axis(−2…−1), vorticity axis(−2…−1)] → genesis lat (standardized, 95% bootstrap CI)')
for nm, e, lo_, hi_ in zip(names, est, ci[0], ci[1]):
    out(f'    {nm:<20} {e:+.3f} [{lo_:+.3f}, {hi_:+.3f}]')
out(f'    share of the total effect carried through MT / vorticity axis: {100 * est[8] / est[0]:.0f}%')
okr = np.isfinite(r7) & np.isfinite(gl_a)
qa, qb = np.nanpercentile(r7[okr], [33.3, 66.7])
TERC = []
for lab, sel in (('ridge south (lower third)', r7 <= qa), ('middle', (r7 > qa) & (r7 < qb)), ('ridge north (upper third)', r7 >= qb)):
    x = gl_a[okr & sel]
    TERC.append((lab, x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x)), len(x)))
    out(f'  genesis-lat anomaly when the ridge 7–3 days before is in the {lab:<26}: {x.mean():+.2f}° ± {TERC[-1][2]:.2f} (n = {len(x)})')
tt_ = stats.ttest_ind(gl_a[okr & (r7 >= qb)], gl_a[okr & (r7 <= qa)], equal_var=False)
out(f'  north − south third: {TERC[2][1] - TERC[0][1]:+.2f}° (Welch p = {tt_.pvalue:.2g})')

with open(OUT + 'Review_ridge_MT_vorticity.txt', 'w') as fh:
    fh.write('\n'.join(lines) + '\n')

# ============================================================================= 圖（配色沿用正文圖）
COL = {'ridge': 'navy', 'MT axis': 'firebrick', 'vorticity axis': 'darkgreen', 'genesis lat': 'dimgray',
       'Z500 ridge (120–150°E, no threshold)': 'royalblue', 'u500 = 0 line': 'darkblue', 'vorticity max': 'crimson'}
fig = plt.figure(figsize=(23, 19))
gs = fig.add_gridspec(3, 3)

ax = fig.add_subplot(gs[0, 0])
early, late = ~LATE_D, LATE_D
for sel, c, lab in ((early, '#0072B2', '1979–2001'), (late, '#D55E00', '2002–2024')):
    ax.plot(LAT, C['u850_prof'][sel].mean(0), '-', color=c, lw=2.2, label=f'u850 {lab}')
    ax.plot(LAT, C['u500_prof'][sel].mean(0), ':', color=c, lw=2.2, label=f'u500 {lab}')
ax.axhline(0, color='gray', lw=0.8)
ax.set_xlim(0, 45)
ax.set_xlabel('latitude (°N)')
ax.set_ylabel('u (m s$^{-1}$), 120–150°E mean')
ax2 = ax.twinx()
for sel, c in ((early, '#0072B2'), (late, '#D55E00')):
    ax2.plot(LAT, 1e5 * C['vor_prof'][sel].mean(0), '--', color=c, lw=1.6)
ax2.set_ylabel('ζ850 (10$^{-5}$ s$^{-1}$, dashed)')
for k in ('ridge', 'MT axis', 'vorticity axis'):
    ax.axvline(np.nanmean(IDX[k]), color=COL[k], lw=1.5, alpha=0.8)
    ax.text(np.nanmean(IDX[k]) + 0.3, ax.get_ylim()[1] * 0.9, k, color=COL[k], rotation=90, va='top', fontsize=9)
ax.legend(fontsize=8, loc='lower left')
ax.set_title('(a) JJASON mean profiles, 120–150°E', fontweight='bold')
ax.grid(ls=':')

ax = fig.add_subplot(gs[0, 1])
for k in ('ridge', 'MT axis', 'vorticity axis', 'genesis lat'):
    y = YR[k] - np.nanmean(YR[k])
    ax.plot(YEARS, y, 'o-', color=COL[k], lw=1.6, ms=3.5, label=k)
    s_, b_, p_, _ = ru.trend_eff(YEARS, y)
    ax.plot(YEARS, s_ * YEARS + b_, '--', color=COL[k], lw=1.2)
    ax.text(0.02, 0.97 - 0.06 * list(COL).index(k), f'{k}: {10 * s_:+.2f}°/dec (p={p_:.2f})', transform=ax.transAxes,
            color=COL[k], fontsize=9, va='top')
ax.set_ylabel('anomaly (°)')
ax.set_title('(b) Yearly latitude anomalies', fontweight='bold')
ax.grid(ls=':')

ax = fig.add_subplot(gs[0, 2])
for (a, b), cc in LC.items():
    if (a, b) in PAIRS[:3]:
        c = {'MT axis': 'navy', 'vorticity axis': 'darkgreen'}[b] if a == 'ridge' else 'firebrick'
        ax.plot(LAGS, cc, 'o-', color=c, lw=1.8, ms=3.5, label=f'{a} → {b}')
ax.axhline(0, color='gray', lw=0.8)
ax.axvline(0, color='gray', lw=0.8)
ax.set_xlabel('lag (days); positive = first variable leads')
ax.set_ylabel('r (daily anomalies)')
ax.legend(fontsize=9)
ax.set_title('(c) Lead–lag correlation', fontweight='bold')
ax.grid(ls=':')

ax = fig.add_subplot(gs[1, 0])
for k in ('ridge', 'Z500 ridge (120–150°E, no threshold)', 'MT axis', 'vorticity axis'):
    ax.plot(RLAGS, RESP[k], 'o-', color=COL[k], lw=1.8, ms=3.5, label=k)
ax.axhline(0, color='gray', lw=0.8)
ax.axvline(0, color='gray', lw=0.8)
ax.set_xlabel('days after the ridge anomaly')
ax.set_ylabel('north − south composite (°)')
ax.legend(fontsize=9)
ax.set_title('(d) Response after north vs south ridge days', fontweight='bold')
ax.grid(ls=':')

ax = fig.add_subplot(gs[1, 1])
for nm, c in (('north', '#D55E00'), ('south', '#0072B2')):
    ax.plot(LAT, PROF[(5, nm)]['u850_prof'], '-', color=c, lw=2.2, label=f'u850, {nm}-ridge days')
ax.axhline(0, color='gray', lw=0.8)
ax.set_xlim(0, 45)
ax.set_xlabel('latitude (°N)')
ax.set_ylabel('u850 (m s$^{-1}$)')
ax2 = ax.twinx()
for nm, c in (('north', '#D55E00'), ('south', '#0072B2')):
    ax2.plot(LAT, 1e5 * PROF[(5, nm)]['vor_prof'], '--', color=c, lw=1.6, label=f'ζ850, {nm}-ridge days')
ax2.set_ylabel('ζ850 (10$^{-5}$ s$^{-1}$, dashed)')
ax.legend(fontsize=9, loc='lower left')
ax2.legend(fontsize=9, loc='lower right')
ax.set_title('(e) Profiles 5 days after north / south ridge days', fontweight='bold')
ax.grid(ls=':')

ax = fig.add_subplot(gs[1, 2])
labs = [t[0] for t in TERC]
ax.errorbar(range(3), [t[1] for t in TERC], yerr=[t[2] for t in TERC], fmt='o', color='crimson', capsize=5, ms=8)
ax.axhline(0, color='gray', lw=0.8)
ax.set_xticks(range(3))
ax.set_xticklabels(labs, fontsize=9)
ax.set_ylabel('genesis-latitude anomaly (°)')
ax.set_title(f'(f) Genesis latitude by ridge position 7–3 days before\nindirect via MT + vorticity axis: '
             f'{100 * est[8] / est[0]:.0f}% of the total effect', fontweight='bold')
ax.grid(ls=':')

pc = ccrs.PlateCarree()
for col, L in enumerate((0, 5)):
    ax = fig.add_subplot(gs[2, col], projection=pc)
    dv, pv = MAPS[L]['vor850']
    cf = ax.contourf(LON1, LAT1, 1e5 * dv, levels=np.linspace(-1.2, 1.2, 13), cmap='RdBu_r', extend='both', transform=pc)
    ru.stipple(ax, pv, step=2, lon=LON1, lat=LAT1, size=0.4)
    dz = MAPS[L]['z500'][0]
    ax.contour(LON1, LAT1, dz, levels=[x for x in np.arange(-20, 21, 4) if x != 0], colors='dimgray', linewidths=1.0,
               transform=pc)
    du, dvv = MAPS[L]['u850'][0], MAPS[L]['v850'][0]
    q = ax.quiver(LON1[::3], LAT1[::3], du[::3, ::3], dvv[::3, ::3], scale=25, width=0.0025, color='k', transform=pc)
    ax.quiverkey(q, 0.9, 1.03, 1, '1 m s$^{-1}$', labelpos='E')
    for nm, c in (('north', '#D55E00'), ('south', '#0072B2')):
        i = at_lag(NORTH if nm == 'north' else SOUTH, L)
        ax.contour(LON1, LAT1, C['z500'][i].mean(0), levels=[5880], colors=c, linewidths=2.0, transform=pc)
    ru.setup_map(ax, labelsize=10, coast_color='gray')
    cb = plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.07, shrink=0.85)
    cb.set_label('ζ850 north − south (10$^{-5}$ s$^{-1}$); contours: Z500 difference (4 gpm; dashed < 0)', fontsize=9)
    ax.set_title(f'({"gh"[col]}) Lag {L:+d} days: north − south ridge days\n5880 gpm: north-ridge (orange), south-ridge (blue)',
                 fontsize=11, fontweight='bold')
ax = fig.add_subplot(gs[2, 2])
ax.axis('off')
txt = ['Daily anomalies, 1979–2024 JJASON', '']
for a, b in PAIRS[:3]:
    F1, p1, _, _ = granger(AN[a], AN[b])
    F2, p2, _, _ = granger(AN[b], AN[a])
    txt.append(f'Granger {a} → {b}: p = {p1:.1g}')
    txt.append(f'          reverse: p = {p2:.1g}')
txt += ['', 'Per-TC parallel mediation (standardized):']
for nm, e, lo_, hi_ in zip(names, est, ci[0], ci[1]):
    txt.append(f'  {nm:<18} {e:+.2f} [{lo_:+.2f}, {hi_:+.2f}]')
ax.text(0, 1, '\n'.join(txt), va='top', family='monospace', fontsize=10)
plt.tight_layout()
plt.savefig(OUT + 'Review_ridge_MT_vorticity.png', dpi=220, bbox_inches='tight')
print('saved', OUT + 'Review_ridge_MT_vorticity.png')
