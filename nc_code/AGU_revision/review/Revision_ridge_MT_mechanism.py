#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[revision 第三版] 脊線與季風槽的先後關係、垂直風切與 ω500 的機制、季風槽東端 (2026-12-07)

主要版本 = adj1979bic（1979 起、AIC 在 1–8 階中選階）；另列 adj2004 與不用門檻的風場脊線（Revision_wind_ridge_WNP_maxZ.nc）。
不去除 ENSO（只去線性趨勢）；另列去除 ENSO 的結果供比較。

  A. 逐日（逐時 → 日平均，1979–2024 年 6–11 月，共 8418 天；距平 = 扣掉 15 天平滑的逐日氣候與各年平均）
       脊線緯度（WNPSH_ridge_lat_1979_2024.nc 的逐時脊線）、季風槽 (MT) 軸緯度與東端經度
       （AGU_review/review_analyses/cache_daily_MT.npz）、ζ850 最大值的緯度（cache_daily_profiles.npz，120–150°E）
       1. 超前落後相關（−20 … +20 天）；超前與落後的差以年為單位 bootstrap（1000 次）
       2. 雙向 Granger 檢定（5 天）
       3. 合成：脊線距平在上 / 下三分位的日子之後，MT 軸緯度的差
  B. 年值（6–11 月平均；去趨勢）：MT 軸緯度、MT 東端經度、生成緯度、生成經度對脊線的迴歸
  C. 迴歸場（每 1° 脊線北移；去趨勢、不去 ENSO）：u200、u850、緯向風切 u200 − u850、|V200 − V850|、ω500、
       ∂u500/∂y、η850；120–160°E 平均的緯度剖面與氣候值
  D. 季風槽東端：趨勢、前後期差異、與 Niño3.4、赤道 850 hPa 緯向風、東南象限環境場的關係；東南象限環境場的趨勢

輸出：compare/Revision_ridge_MT_mechanism.txt、.npz、.png
"""
import os
import sys
import warnings

os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np  # noqa: E402
import netCDF4 as nc  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.ndimage import uniform_filter1d  # noqa: E402

sys.path.insert(0, '/Dellwork4/cwuchiu/AGU_revision/review')
import review_base as ru  # noqa: E402
import compare_configs as cc  # noqa: E402

OUT = cc.OUT
RA = '/Dellwork4/cwuchiu/AGU_review/review_analyses/'
YEARS, NY, NM = ru.YEARS, ru.NY, ru.NM
ND = NY * 183
DYEAR = np.repeat(YEARS, 183)
DOY = np.tile(np.arange(183), NY)
LAT, LON = ru.LAT, ru.LON
LATN = LAT[::-1]
rng = np.random.default_rng(2026)
lines = []
MAIN = cc.MAIN


def out(s=''):
    print(s, flush=True)
    lines.append(s)


# ============================================================================= A. 逐日指標
def daily_from_hourly(x):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(np.ma.filled(np.ma.asarray(x, dtype=float), np.nan).reshape(ND, 24), axis=1)


RID = {}
for c in (MAIN, 'adj2004'):
    with nc.Dataset(cc.REV + c + '/WNPSH_ridge_lat_1979_2024.nc') as d:
        RID[f'GPH ridge [{c}]'] = daily_from_hourly(d.variables['ridge_lat_hourly'][:])
with nc.Dataset(OUT + 'Revision_wind_ridge_WNP_maxZ.nc') as d:
    cfgs = d.configs.split(',')
    RID['wind ridge (no threshold)'] = daily_from_hourly(d.variables['ridge_wnp_hourly'][cfgs.index('no threshold')])
MAIN_R = f'GPH ridge [{MAIN}]'
mt = np.load(RA + 'cache_daily_MT.npz')
MT_LAT, MT_LON = np.asarray(mt['mt_lat'], float), np.asarray(mt['mt_lon'], float)
with np.load(RA + 'cache_daily_profiles.npz') as z:
    VOR_PROF = np.asarray(z['vor_prof'], float)


def vort_axis(p):
    prof = uniform_filter1d(p[::-1].astype(np.float64), 5, mode='nearest')
    sel = np.where((LATN >= 5) & (LATN <= 30))[0]
    return LATN[sel[np.argmax(prof[sel])]]


VAX = np.array([vort_axis(p) for p in VOR_PROF])
del VOR_PROF


def anom(x):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        c = np.array([np.nanmean(x[DOY == k]) for k in range(183)])
    c = uniform_filter1d(c, 15, mode='nearest')
    a = x - c[DOY]
    for y in YEARS:
        s = DYEAR == y
        a[s] -= np.nanmean(a[s])
    return a


AN = {k: anom(v) for k, v in RID.items()}
AN['MT axis'] = anom(MT_LAT)
AN['MT east end'] = anom(MT_LON)
AN['vorticity axis'] = anom(VAX)
LAGS = np.arange(-20, 21)


def lag_stats(x, y):
    """每年、每個落後天數的 (n, Σx, Σy, Σxx, Σyy, Σxy)：corr(x(t), y(t + lag))，正的 lag = x 領先"""
    S = np.zeros((NY, len(LAGS), 6))
    for iy in range(NY):
        a, b = x[iy * 183:(iy + 1) * 183], y[iy * 183:(iy + 1) * 183]
        for il, L in enumerate(LAGS):
            u, v = (a[:183 - L], b[L:]) if L >= 0 else (a[-L:], b[:183 + L])
            ok = np.isfinite(u) & np.isfinite(v)
            u, v = u[ok], v[ok]
            S[iy, il] = (len(u), u.sum(), v.sum(), (u * u).sum(), (v * v).sum(), (u * v).sum())
    return S


def corr_from(S):
    n, sx, sy, sxx, syy, sxy = (S[..., i] for i in range(6))
    return (n * sxy - sx * sy) / np.sqrt((n * sxx - sx ** 2) * (n * syy - sy ** 2))


def granger(cause, effect, p=5):
    Yv, O, Cc = [], [], []
    for iy in range(NY):
        e, c = effect[iy * 183:(iy + 1) * 183], cause[iy * 183:(iy + 1) * 183]
        for t in range(p, 183):
            Yv.append(e[t])
            O.append(e[t - p:t][::-1])
            Cc.append(c[t - p:t][::-1])
    Yv, O, Cc = np.array(Yv), np.array(O), np.array(Cc)
    ok = np.isfinite(Yv) & np.all(np.isfinite(O), 1) & np.all(np.isfinite(Cc), 1)
    Yv, O, Cc = Yv[ok], O[ok], Cc[ok]
    Xr = np.column_stack([np.ones(len(Yv)), O])
    Xf = np.column_stack([Xr, Cc])
    rss_r = np.sum((Yv - Xr @ np.linalg.lstsq(Xr, Yv, rcond=None)[0]) ** 2)
    rss_f = np.sum((Yv - Xf @ np.linalg.lstsq(Xf, Yv, rcond=None)[0]) ** 2)
    df2 = len(Yv) - Xf.shape[1]
    F = ((rss_r - rss_f) / p) / (rss_f / df2)
    return F, stats.f.sf(F, p, df2), len(Yv), 1 - rss_f / rss_r


out('=' * 150)
out('Ridge and monsoon trough (MT): lead–lag, shear / ω500 mechanism, MT east end. Jun–Nov 1979–2024; ENSO not removed unless stated')
out('=' * 150)
out('A. Daily anomalies (15-day smoothed daily climatology and each year\'s mean removed); corr(X(t), Y(t + lag)), positive lag = X leads')
for k, v in list(RID.items()) + [('MT axis', MT_LAT), ('MT east end', MT_LON), ('vorticity axis', VAX)]:
    out(f'   {k:<28} mean {np.nanmean(v):7.2f}   valid days {100 * np.isfinite(v).mean():5.1f}%   '
        f'daily anomaly std {np.nanstd(AN[k]):.2f}')
LC, LCI = {}, {}
PAIRS = [(r, t) for r in RID for t in ('MT axis', 'vorticity axis', 'MT east end')]
ia = (LAGS >= 1) & (LAGS <= 10)
ib = (LAGS <= -1) & (LAGS >= -10)
for a, b in PAIRS:
    S = lag_stats(AN[a], AN[b])
    cc_ = corr_from(S.sum(axis=0))
    bs = np.array([corr_from(S[rng.integers(0, NY, NY)].sum(axis=0)) for _ in range(1000)])
    asym = bs[:, ia].mean(axis=1) - bs[:, ib].mean(axis=1)
    LC[(a, b)], LCI[(a, b)] = cc_, np.percentile(bs, [2.5, 97.5], axis=0)
    j = int(np.argmax(np.abs(cc_)))
    F1, p1, n1, g1 = granger(AN[a], AN[b])
    F2, p2, _, g2 = granger(AN[b], AN[a])
    out(f'   {a:<28} → {b:<15} lag 0: {cc_[LAGS == 0][0]:+.3f}; max |r| at lag {LAGS[j]:+d} d ({cc_[j]:+.3f}); '
        f'mean r lags +1…+10: {cc_[ia].mean():+.3f}, −10…−1: {cc_[ib].mean():+.3f}; lead − lag = '
        f'{cc_[ia].mean() - cc_[ib].mean():+.3f} [{np.percentile(asym, 2.5):+.3f}, {np.percentile(asym, 97.5):+.3f}]')
    out(f'   {"":<28}   Granger (5 d): ridge → {b}: F = {F1:.2f}, p = {p1:.2g} ({100 * g1:.2f}% extra variance); '
        f'{b} → ridge: F = {F2:.2f}, p = {p2:.2g} ({100 * g2:.2f}%); n = {n1}')
RLAGS = np.arange(-10, 21)
RESP = {}
for rname in RID:
    ra = AN[rname]
    q33, q67 = np.nanpercentile(ra, [33.3, 66.7])

    def at_lag(sel, L):
        t = np.where(sel)[0]
        t2 = t + L
        ok = (t2 >= 0) & (t2 < ND)
        t, t2 = t[ok], t2[ok]
        return t2[DYEAR[t2] == DYEAR[t]]
    for tname in (rname, 'MT axis', 'vorticity axis', 'MT east end'):
        RESP[(rname, tname)] = np.array([np.nanmean(AN[tname][at_lag(ra >= q67, L)]) - np.nanmean(AN[tname][at_lag(ra <= q33, L)])
                                         for L in RLAGS])
    out(f'   composite on {rname} terciles (north ≥ {q67:+.2f}°, south ≤ {q33:+.2f}°): north − south difference at lag L days')
    out('   ' + f'{"lag":>8}' + ''.join(f'{t[:18]:>20}' for t in ('ridge', 'MT axis', 'vorticity axis', 'MT east end (°E)')))
    for L in (-5, 0, 2, 5, 7, 10, 15):
        j = int(np.where(RLAGS == L)[0][0])
        out('   ' + f'{L:>+8d}' + ''.join(f'{RESP[(rname, t)][j]:>+20.2f}' for t in (rname, 'MT axis', 'vorticity axis', 'MT east end')))

# 月距平（去季節循環、去各年平均）的同月與前後一個月相關
out('   monthly anomalies (monthly means of the daily anomalies): r(ridge(m), MT axis(m + k)) within the same year')
MONTH_OF_DAY = np.concatenate([np.full(n, i) for i, n in enumerate((30, 31, 31, 30, 31, 30))])


def monthly_of(a):
    o = np.full((NY, 6), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for iy in range(NY):
            seg = a[iy * 183:(iy + 1) * 183]
            for m in range(6):
                o[iy, m] = np.nanmean(seg[MONTH_OF_DAY == m])
    return o


for rname in RID:
    xm, ym = monthly_of(AN[rname]), monthly_of(AN['MT axis'])
    res = []
    for k in (-1, 0, 1):
        u, v = (xm[:, :6 - k], ym[:, k:]) if k >= 0 else (xm[:, -k:], ym[:, :6 + k])
        ok = np.isfinite(u) & np.isfinite(v)
        res.append(f'k = {k:+d}: {np.corrcoef(u[ok], v[ok])[0, 1]:+.2f} (n = {int(ok.sum())})')
    out(f'   {rname:<28} ' + '; '.join(res))

# ============================================================================= B. 年值
with nc.Dataset(ru.TC_POINT_FILE) as d:
    t_pt = np.array(d.variables['time']).astype(np.int64)
    lon_pt = np.array(d.variables['lon']).astype(float)
    lat_pt = np.array(d.variables['lat']).astype(float)
    life = np.array(d.variables['lifetime'])
yr_pt = t_pt // 1000000
gen = life == 0
GEN_LAT = np.array([lat_pt[gen & (yr_pt == y)].mean() for y in YEARS])
GEN_LON = np.array([lon_pt[gen & (yr_pt == y)].mean() for y in YEARS])
GEN_N = np.array([np.sum(gen & (yr_pt == y)) for y in YEARS])
with warnings.catch_warnings():
    warnings.simplefilter('ignore', RuntimeWarning)
    MT_LAT_Y = np.nanmean(MT_LAT.reshape(NY, 183), axis=1)
    MT_LON_Y = np.nanmean(MT_LON.reshape(NY, 183), axis=1)
    MT_DAYS = np.isfinite(MT_LAT.reshape(NY, 183)).mean(axis=1) * 100
z = np.load(RA + 'cache_genesis_drivers.npz')
u850, v850, u200, v200, rh, t2, trop, nino = (np.asarray(z[k], float) for k in ('u850', 'v850', 'u200', 'v200', 'rh', 't2',
                                                                               'trop', 'nino'))
NINO = ru.yearly_mean(nino)
RY = {}
for c in (MAIN, 'adj2004'):
    with nc.Dataset(cc.REV + c + '/WNPSH_ridge_lat_1979_2024.nc') as d:
        RY[f'GPH ridge [{c}]'] = np.asarray(d.variables['ridge_lat_yearly'][:], float)
with nc.Dataset(OUT + 'Revision_wind_ridge_WNP_maxZ.nc') as d:
    RY['wind ridge (no threshold)'] = ru.yearly_mean(np.ma.filled(np.ma.asarray(
        d.variables['ridge_wnp_monthly'][cfgs.index('no threshold')], dtype=float), np.nan))
TT = YEARS - YEARS.mean()


def detr(x):
    x = np.asarray(x, float)
    return x - np.polyval(np.polyfit(TT, x, 1), TT)


N_D = detr(NINO)


def reg(y, x, enso=False, nboot=2000):
    yd, xd = detr(y), detr(x)
    if enso:
        yd = yd - np.sum(yd * N_D) / np.sum(N_D ** 2) * N_D
        xd = xd - np.sum(xd * N_D) / np.sum(N_D ** 2) * N_D
    dof = NY - (4 if enso else 3)
    b = np.sum(xd * yd) / np.sum(xd * xd)
    r = np.corrcoef(xd, yd)[0, 1]
    p = 2 * stats.t.sf(abs(r) * np.sqrt(dof / max(1 - r * r, 1e-12)), dof)
    bb = []
    for _ in range(nboot):
        i = rng.integers(0, NY, NY)
        bb.append(np.sum(xd[i] * yd[i]) / np.sum(xd[i] ** 2))
    return b, r, p, np.percentile(bb, [2.5, 97.5])


def trd(y):
    s, _, p, ci = ru.trend_eff(YEARS, np.asarray(y, float))
    return s * 10, ci * 10, p


TARGETS = [('genesis latitude', GEN_LAT), ('genesis longitude', GEN_LON), ('MT axis latitude', MT_LAT_Y),
           ('MT east end longitude', MT_LON_Y)]
out('')
out('B. Yearly Jun–Nov means, detrended: target per 1° northward shift of the ridge (b, r, p; bootstrap 95%); '
    'second entry: ENSO removed (partial regression on detrended Niño3.4)')
for rname, rx in RY.items():
    s, ci, p = trd(rx)
    out(f'--- {rname}: trend {s:+.3f} ± {ci:.3f} °/decade (p = {p:.3g}); r with Niño3.4 {np.corrcoef(detr(rx), N_D)[0, 1]:+.2f}')
    for tname, ty in TARGETS:
        b, r, p_, ci_ = reg(ty, rx)
        b2, r2, p2, _ = reg(ty, rx, enso=True)
        out(f'   {tname:<24} b = {b:+.3f} [{ci_[0]:+.3f}, {ci_[1]:+.3f}] (r = {r:+.2f}, p = {p_:.2g}); '
            f'ENSO removed: b = {b2:+.3f} (r = {r2:+.2f}, p = {p2:.2g})')
out('   trends (per decade ± 95% CI, p_eff) and regression on Niño3.4 alone (per K):')
for tname, ty in TARGETS + [('Niño3.4 (t2m, K)', NINO), ('number of geneses', GEN_N), ('days with an MT (%)', MT_DAYS)]:
    s, ci, p = trd(ty)
    bn = np.sum(N_D * detr(ty)) / np.sum(N_D ** 2)
    rn = np.corrcoef(N_D, detr(ty))[0, 1]
    late = ru.is_late(YEARS)
    tt_ = stats.ttest_ind(np.asarray(ty)[late], np.asarray(ty)[~late], equal_var=False)
    out(f'   {tname:<24} trend {s:+.3f} ± {ci:.3f} (p = {p:.3g}); 1979–2001 mean {np.mean(np.asarray(ty)[~late]):.2f}, '
        f'2002–2024 mean {np.mean(np.asarray(ty)[late]):.2f} (Welch p = {tt_.pvalue:.3g}); '
        f'per K Niño3.4: {bn:+.3f} (r = {rn:+.2f})')

# ============================================================================= C. 迴歸場
A_E, OMEGA = 6.371e6, 7.292e-5
LAT1 = np.arange(41, -2, -1.0)
LON1 = np.arange(99, 182, 1.0)
CROP = (slice(1, 42), slice(1, 82))
LATC, LONC = LAT1[1:42], LON1[1:82]
LON2, LAT2 = np.meshgrid(LONC, LATC)
phi = np.deg2rad(LAT1)[:, None]
lam = np.deg2rad(LON1)
f_cor = 2 * OMEGA * np.sin(phi)
dvdx = np.gradient(v850, lam, axis=-1) / (A_E * np.cos(phi))
dudy = np.gradient(u850 * np.cos(phi), np.deg2rad(LAT1), axis=-2) / (A_E * np.cos(phi))
ETA = (dvdx - dudy + f_cor)[..., CROP[0], CROP[1]]
ZETA = (dvdx - dudy)[..., CROP[0], CROP[1]]
U2, U8 = u200[..., CROP[0], CROP[1]], u850[..., CROP[0], CROP[1]]
V2, V8 = v200[..., CROP[0], CROP[1]], v850[..., CROP[0], CROP[1]]
VS = np.hypot(U2 - U8, V2 - V8)
USH = U2 - U8
RH = np.clip(rh[..., CROP[0], CROP[1]], 0, 100)
TREL = t2[..., CROP[0], CROP[1]] - trop[:, None, None]
R025 = np.rint((50.0 - LATC) * 4).astype(int)
C025 = np.rint((LONC - 100.0) * 4).astype(int)
W1 = np.full((NM, len(LATC), len(LONC)), np.nan)
with nc.Dataset(ru.W_FILE) as d:
    d.set_auto_mask(False)
    jlat, jlon = ru.wnp_subset_index(np.array(d.variables['latitude'][:]), np.array(d.variables['longitude'][:]))
    k500 = int(np.where(np.isclose(np.array(d.variables['pressure_level'][:]), 500))[0][0])
    tv_ = d.variables['valid_time']
    for it, t in enumerate(nc.num2date(tv_[:], tv_.units)):
        if 6 <= t.month <= 11 and YEARS[0] <= t.year <= YEARS[-1]:
            blk = np.asarray(d.variables['w'][it, k500, jlat[0]:jlat[-1] + 1, jlon[0]:jlon[-1] + 1], dtype=float)
            W1[ru.month_index(t.year, t.month)] = blk[np.ix_(R025, C025)]
U_mon = ru.load_u500_monthly()[0].astype(float)
R41 = np.rint((50.0 - LAT1[:42]) * 4).astype(int)
U1 = U_mon[:, R41][:, :, C025]
DUDY = np.gradient(U1, np.deg2rad(LAT1[:42]) * A_E, axis=1)[:, 1:]
U5 = U1[:, 1:]
with np.load(RA + 'cache_westward_indices.npz') as zz:           # 月平均 Z500（z/9.80665）→ z/9.8
    Z5 = np.asarray(zz['Z500'], float)[:, R025][:, :, C025] * cc.rc.REVIEW_TO_REV
FIELDS = [('u200', U2, 1.0, 'u200 (m s$^{-1}$)'), ('u850', U8, 1.0, 'u850 (m s$^{-1}$)'),
          ('u500', U5, 1.0, 'u500 (m s$^{-1}$)'),
          ('ushear', USH, 1.0, 'u200 − u850 (m s$^{-1}$)'), ('vws', VS, 1.0, '|V200 − V850| (m s$^{-1}$)'),
          ('omega500', W1, 100.0, 'ω500 (10$^{-2}$ Pa s$^{-1}$)'), ('dudy500', DUDY, 1e6, '∂u500/∂y (10$^{-6}$ s$^{-1}$)'),
          ('zeta850', ZETA, 1e6, 'ζ850 (10$^{-6}$ s$^{-1}$)'), ('z500', Z5, 1.0, 'Z500 (gpm)'),
          ('rh', RH, 1.0, 'RH (500 & 750 hPa, %)')]
YF = {k: ru.yearly_mean(F) for k, F, *_ in FIELDS}
XR = detr(RY[MAIN_R])
XR_E = XR - np.sum(XR * N_D) / np.sum(N_D ** 2) * N_D


def reg_map(F, x, enso=False):
    Fm = F - F.mean(0)
    tt = TT[:, None, None]
    Fd = Fm - np.sum(tt * Fm, 0) / np.sum(TT ** 2) * tt
    dof = NY - 3
    if enso:
        nd = N_D[:, None, None]
        Fd = Fd - np.sum(nd * Fd, 0) / np.sum(N_D ** 2) * nd
        dof = NY - 4
    xr = x[:, None, None]
    b = np.sum(xr * Fd, 0) / np.sum(x ** 2)
    with np.errstate(invalid='ignore', divide='ignore'):
        r = np.sum(xr * Fd, 0) / np.sqrt(np.sum(x ** 2) * np.sum(Fd ** 2, 0))
        ts = r * np.sqrt(dof / np.maximum(1 - r * r, 1e-12))
    return b, 2 * stats.t.sf(np.abs(np.nan_to_num(ts)), dof)


REG = {k: reg_map(YF[k], XR) for k in YF}
REG_E = {k: reg_map(YF[k], XR_E, enso=True) for k in YF}
REG_N = {k: reg_map(YF[k], N_D) for k in YF}
TRD = {}
for k in YF:
    tt = TT[:, None, None]
    TRD[k] = np.sum(tt * (YF[k] - YF[k].mean(0)), 0) / np.sum(TT ** 2) * 10
jz = (LONC >= 120) & (LONC <= 160)
out('')
out(f'C. Regression on {MAIN_R} (yearly Jun–Nov, detrended, ENSO not removed), per 1° northward ridge shift: '
    '120–160°E means by latitude; second line = climatology; third = ENSO removed; fourth = per 1 K Niño3.4')
hdr = ''.join(f'{v:>8.0f}' for v in LATC[::-5])
out(f"   {'field':<26}{'lat →':>6}{hdr}")
PROF = {}
for k, F, sc, lab in FIELDS:
    PROF[k] = dict(reg=REG[k][0][:, jz].mean(1) * sc, clim=YF[k].mean(0)[:, jz].mean(1) * sc,
                   reg_enso=REG_E[k][0][:, jz].mean(1) * sc, reg_nino=REG_N[k][0][:, jz].mean(1) * sc,
                   trend=TRD[k][:, jz].mean(1) * sc)
    # 緯向平均序列對脊線的迴歸顯著性
    zm = YF[k][:, :, jz].mean(2) * sc
    pz = np.array([reg(zm[:, j], RY[MAIN_R], nboot=1)[2] for j in range(len(LATC))])
    PROF[k]['p'] = pz
    out(f"   {k:<26}{'reg':>6}" + ''.join(f'{v:>+7.3f}{"*" if p_ < 0.05 else " "}' for v, p_ in zip(PROF[k]['reg'][::-5], pz[::-5])))
    out(f"   {'':<26}{'clim':>6}" + ''.join(f'{v:>+8.2f}' for v in PROF[k]['clim'][::-5]))
    out(f"   {'':<26}{'noENSO':>6}" + ''.join(f'{v:>+8.3f}' for v in PROF[k]['reg_enso'][::-5]))
    out(f"   {'':<26}{'Niño':>6}" + ''.join(f'{v:>+8.3f}' for v in PROF[k]['reg_nino'][::-5]))
out('   (* p < 0.05 for the regression of the 120–160°E mean on the ridge, dof = n − 3)')
# 風切為零的緯度（緯向風切由東風切變轉西風切變）與低風切帶
clim_ush = YF['ushear'].mean(0)[:, jz].mean(1)
clim_vws = YF['vws'].mean(0)[:, jz].mean(1)
j0 = np.where((clim_ush[:-1] > 0) & (clim_ush[1:] <= 0))[0]
if len(j0):
    j = j0[0]
    lat0 = LATC[j] + (0 - clim_ush[j]) * (LATC[j + 1] - LATC[j]) / (clim_ush[j + 1] - clim_ush[j])
    out(f'   climatological u200 − u850 (120–160°E) changes sign at {lat0:.1f}°N; minimum |V200 − V850| '
        f'{clim_vws.min():.1f} m s-1 at {LATC[np.argmin(clim_vws)]:.0f}°N; mean ridge latitude {np.nanmean(RY[MAIN_R]):.1f}°N')


def zero_lat(prof):
    j_ = np.where((prof[:-1] > 0) & (prof[1:] <= 0))[0]
    if not len(j_):
        return np.nan
    j_ = j_[0]
    return LATC[j_] + (0 - prof[j_]) * (LATC[j_ + 1] - LATC[j_]) / (prof[j_ + 1] - prof[j_])


ush_zero = np.array([zero_lat(YF['ushear'][i][:, jz].mean(1)) for i in range(NY)])
vws_min = np.array([LATC[np.argmin(np.where((LATC >= 5) & (LATC <= 35), YF['vws'][i][:, jz].mean(1), np.inf))] for i in range(NY)])
u2_zero = np.array([zero_lat(YF['u200'][i][:, jz].mean(1)) for i in range(NY)])
for nm, v in (('latitude where u200 − u850 = 0', ush_zero), ('latitude of minimum |V200 − V850| (5–35°N)', vws_min),
              ('latitude where u200 = 0', u2_zero)):
    ok = np.isfinite(v)
    if ok.sum() < NY:
        out(f'   {nm}: defined in {int(ok.sum())} of {NY} years')
        continue
    b, r, p_, ci_ = reg(v, RY[MAIN_R])
    s, ci, p = trd(v)
    out(f'   {nm:<46} mean {v.mean():.2f}°N; per 1° ridge: {b:+.3f} [{ci_[0]:+.3f}, {ci_[1]:+.3f}] (r = {r:+.2f}, p = {p_:.2g}); '
        f'trend {s:+.3f} ± {ci:.3f} °/decade (p = {p:.3g})')
# 各緯度帶的區域平均對脊線的迴歸
out('   box means (120–160°E) regressed on the ridge (per 1°; r, p):')
for lab, la0, la1 in (('5–15°N', 5, 15), ('15–25°N', 15, 25), ('25–35°N', 25, 35)):
    jl = (LATC >= la0) & (LATC <= la1)
    s_ = []
    for k, F, sc, lab2 in FIELDS[:8]:
        v = YF[k][:, jl][:, :, jz].mean(axis=(1, 2)) * sc
        b, r, p_, _ = reg(v, RY[MAIN_R], nboot=1)
        s_.append(f'{k} {b:+.3f} (r = {r:+.2f}{"*" if p_ < 0.05 else ""})')
    out(f'   {lab:<9} ' + '; '.join(s_))

# ============================================================================= D. 季風槽東端
out('')
out('D. MT east end (yearly mean of the daily east-end longitude) and the environment of the southeastern quadrant')
BOX = {'SE quadrant (5–20°N, 150–180°E)': ((LAT2 >= 5) & (LAT2 <= 20) & (LON2 >= 150)),
       'W part (5–25°N, 120–145°E)': ((LAT2 >= 5) & (LAT2 <= 25) & (LON2 >= 120) & (LON2 <= 145)),
       'equatorial band (0–10°N, 140–180°E)': ((LAT2 >= 0) & (LAT2 <= 10) & (LON2 >= 140))}
VARS = [('u850', U8, 1.0), ('u200', U2, 1.0), ('vws', VS, 1.0), ('zeta850', ZETA, 1e6), ('omega500', W1, 100.0),
        ('rh', RH, 1.0), ('trel', TREL, 1.0)]
IDXV = {}
for bname, msk in BOX.items():
    out(f'--- {bname}: trend per decade ± 95% CI (p); r with detrended MT east end; r with detrended Niño3.4')
    for k, F, sc in VARS:
        v = ru.yearly_mean(F)[:, msk].mean(axis=1) * sc
        IDXV[(bname, k)] = v
        s, ci, p = trd(v)
        out(f'   {k:<10} mean {v.mean():+8.2f}  trend {s:+.3f} ± {ci:.3f} (p = {p:.3g});  r(MT east end) = '
            f'{np.corrcoef(detr(v), detr(MT_LON_Y))[0, 1]:+.2f};  r(Niño3.4) = {np.corrcoef(detr(v), N_D)[0, 1]:+.2f}')
gen_se = np.array([np.sum(gen & (yr_pt == y) & (lon_pt >= 150) & (lat_pt <= 20)) for y in YEARS])
gen_e = np.array([np.sum(gen & (yr_pt == y) & (lon_pt >= 150)) for y in YEARS])
for nm, v in (('geneses east of 150°E', gen_e), ('geneses east of 150°E and south of 20°N', gen_se),
              ('share of geneses east of 150°E (%)', 100 * gen_e / GEN_N)):
    s, ci, p = trd(v)
    out(f'   {nm:<42} mean {v.mean():.2f}; trend {s:+.3f} ± {ci:.3f} per decade (p = {p:.3g}); r(MT east end) = '
        f'{np.corrcoef(detr(v), detr(MT_LON_Y))[0, 1]:+.2f}; r(Niño3.4) = {np.corrcoef(detr(v), N_D)[0, 1]:+.2f}')
out('   MT east end regressed on (detrended): '
    + '; '.join(f'{nm}: b = {reg(MT_LON_Y, v, nboot=1)[0]:+.2f}, r = {reg(MT_LON_Y, v, nboot=1)[1]:+.2f} (p = {reg(MT_LON_Y, v, nboot=1)[2]:.2g})'
                for nm, v in (('Niño3.4 (K)', NINO), ('equatorial u850', IDXV[('equatorial band (0–10°N, 140–180°E)', 'u850')]),
                              ('SE-quadrant VWS', IDXV[('SE quadrant (5–20°N, 150–180°E)', 'vws')]),
                              ('SE-quadrant u200', IDXV[('SE quadrant (5–20°N, 150–180°E)', 'u200')]),
                              (MAIN_R, RY[MAIN_R]))))
# 東端趨勢中與 Niño3.4、赤道 u850 趨勢一致的部分
s_mt = trd(MT_LON_Y)[0]
for nm, v in (('Niño3.4', NINO), ('equatorial u850 (0–10°N, 140–180°E)', IDXV[('equatorial band (0–10°N, 140–180°E)', 'u850')])):
    b = reg(MT_LON_Y, v, nboot=1)[0]
    out(f'   MT east-end trend {s_mt:+.2f}°/decade; part congruent with the trend of {nm}: {b * trd(v)[0]:+.2f}°/decade '
        f'(b = {b:+.2f} per unit, trend of {nm} {trd(v)[0]:+.3f} per decade, p = {trd(v)[2]:.3g})')
# 分段：1979–1997、1998–2024（1998 前後太平洋年代際轉變）
for a0, a1 in ((1979, 1997), (1998, 2024), (1979, 2001), (2002, 2024)):
    m = (YEARS >= a0) & (YEARS <= a1)
    out(f'   {a0}–{a1}: MT east end {MT_LON_Y[m].mean():.2f}°E, genesis longitude {GEN_LON[m].mean():.2f}°E, Niño3.4 {NINO[m].mean():+.2f} K, '
        f"equatorial u850 {IDXV[('equatorial band (0–10°N, 140–180°E)', 'u850')][m].mean():+.2f} m s-1, "
        f"SE-quadrant VWS {IDXV[('SE quadrant (5–20°N, 150–180°E)', 'vws')][m].mean():.2f} m s-1")

with open(OUT + 'Revision_ridge_MT_mechanism.txt', 'w') as f:
    f.write('\n'.join(lines) + '\n')
np.savez(OUT + 'Revision_ridge_MT_mechanism.npz', years=YEARS, lags=LAGS, rlags=RLAGS, latc=LATC, lonc=LONC,
         **{f'lc_{a}__{b}'.replace(' ', '_'): v for (a, b), v in LC.items()},
         **{f'lci_{a}__{b}'.replace(' ', '_'): v for (a, b), v in LCI.items()},
         **{f'resp_{a}__{b}'.replace(' ', '_'): v for (a, b), v in RESP.items()},
         **{'ridge_' + k.replace(' ', '_'): v for k, v in RY.items()},
         gen_lat=GEN_LAT, gen_lon=GEN_LON, mt_lat=MT_LAT_Y, mt_lon=MT_LON_Y, nino=NINO,
         gen_n=GEN_N, gen_e=gen_e, gen_se=gen_se, mt_days=MT_DAYS,
         **{'idx_' + {'SE': 'se', 'W ': 'w', 'eq': 'eq'}[bn[:2]] + '_' + k: v for (bn, k), v in IDXV.items()},
         **{'reg_' + k: REG[k][0] for k in REG}, **{'p_' + k: REG[k][1] for k in REG},
         **{'regE_' + k: REG_E[k][0] for k in REG_E}, **{'pE_' + k: REG_E[k][1] for k in REG_E},
         **{'regN_' + k: REG_N[k][0] for k in REG_N}, **{'trend_' + k: TRD[k] for k in TRD},
         **{'clim_' + k: YF[k].mean(0) for k in YF},
         **{f'prof_{k}_{q}': PROF[k][q] for k in PROF for q in PROF[k]},
         ush_zero=ush_zero, vws_min=vws_min, u2_zero=u2_zero,
         main_ridge=MAIN_R, field_scale=np.array([sc for _, _, sc, _ in FIELDS]), field_names=np.array([k for k, *_ in FIELDS]),
         field_labels=np.array([lab for *_, lab in FIELDS]))
print('saved', OUT + 'Revision_ridge_MT_mechanism.txt')
