#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[review] R2.3：WNPSH 脊線 → 季風槽 → 生成緯度（間接影響）的檢驗 (2026-12-05)

資料
  * 脊線：AGU_review/WNPSH_ridge_lat_1979_2024.nc（逐時，P4u；Tv 調整是空間均勻常數，不改變脊線位置）→ 日平均
  * 季風槽：/Dellwork5/cwuchiu/SH/UV_hourly_850.nc 的 u850（只讀）→ 日平均場
      MT 軸緯度：120–150°E 平均 u850 剖面，3–30°N 間最北的「南側西風 → 北側東風」零線（線性內插）；沒有西風的日子為 NaN
      MT 東端：5–20°N 內有西風（u > 0）的經度，從 100°E 往東連續的最東經度（與 Review_genesis_drivers 相同）
  * 颱風：與 Figure 8 相同的 IBTrACS 篩選；生成 = 第一個點
分析
  A. 年際中介分析（去趨勢、標準化）：X = 脊線、M = MT 軸緯度 / MT 東端 / GPI 低層渦度重心緯度、Y = 生成緯度（及經度）
     a = M~X、b = Y~M|X、c = Y~X、c' = Y~X|M；間接效果 a·b，以年為單位 bootstrap 5000 次給 95% CI
  B. 逐日超前–落後：日距平（扣逐日氣候與各年季節平均）的交叉相關；Granger 檢定（前 1–5 天，雙向）
  C. 逐颱風：生成緯度距平 ~ 生成前 7–3 天的脊線、MT 軸距平；中介：前 7–3 天脊線 → 生成前 1 天到當天的 MT 軸 → 生成緯度
  D. 生成緯度 − 當天脊線緯度（逐颱風）的趨勢：若生成完全跟著脊線走，差值應沒有趨勢
輸出：review_analyses/Review_genesis_mediation.txt、.png、cache_daily_MT.npz
"""
import calendar
import datetime as dt
import os
import warnings

os.environ['OMP_NUM_THREADS'] = '1'
from multiprocessing import Pool  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import netCDF4 as nc  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

import review_utils as ru  # noqa: E402
import Review_WNPSH_attribution as A  # noqa: E402

OUT = ru.OUT_DIR
UV850 = '/Dellwork5/cwuchiu/SH/UV_hourly_850.nc'
RIDGE = ru.AGU_DIR + 'WNPSH_ridge_lat_1979_2024.nc'
CACHE = OUT + 'cache_daily_MT.npz'
NPROC = 12
YEARS, NY = ru.YEARS, ru.NY
STARTS, LENGTHS = ru.hourly_month_starts()
JJASON = [(y, m) for y in YEARS for m in ru.MONTHS]
LAT = ru.LAT                                    # 50 → 0
LON = ru.LON
R30 = np.where(LAT <= 30.0)[0]                  # 30 → 0°N
rng = np.random.default_rng(2026)
lines = []


def out(s=''):
    print(s, flush=True)
    lines.append(s)


# 日期表
DATES = []
for y, m in JJASON:
    for d in range(1, calendar.monthrange(y, m)[1] + 1):
        DATES.append(dt.date(y, m, d))
DAY_INDEX = {d: i for i, d in enumerate(DATES)}
ND = len(DATES)                                  # 46 × 183
DYEAR = np.array([d.year for d in DATES])
DOY = np.array([(d - dt.date(d.year, 6, 1)).days for d in DATES])     # 0…182


# ============================================================================= 1. 逐日季風槽指標
def mt_axis(u2d):
    lat = LAT[R30][::-1]                                                   # 0 → 30
    prof = u2d[::-1][:, (LON >= 120) & (LON <= 150)].mean(axis=1)
    ok = np.where((lat[:-1] >= 3) & (prof[:-1] >= 0) & (prof[1:] < 0))[0]
    if not len(ok):
        return np.nan
    j = ok[-1]
    return lat[j] + (0 - prof[j]) * (lat[j + 1] - lat[j]) / (prof[j + 1] - prof[j])


def mt_east(u2d):
    lat = LAT[R30]
    band = (lat >= 5) & (lat <= 20)
    westerly = (u2d[band] > 0).any(axis=0)
    if not westerly[0]:
        return np.nan
    j = int(np.argmin(westerly)) if not westerly.all() else len(LON)
    return LON[j - 1]


def month_worker(i):
    with nc.Dataset(UV850) as d:
        d.set_auto_mask(False)
        u = np.asarray(d.variables['U'][STARTS[i]:STARTS[i] + LENGTHS[i], R30[0]:R30[-1] + 1, :], dtype=np.float32)
    nd = LENGTHS[i] // 24
    ud = u.reshape(nd, 24, u.shape[1], u.shape[2]).mean(axis=1)
    return np.array([mt_axis(x) for x in ud]), np.array([mt_east(x) for x in ud])


if os.path.exists(CACHE):
    z = np.load(CACHE)
    mt_lat_d, mt_lon_d = z['mt_lat'], z['mt_lon']
else:
    print('daily monsoon-trough indices from hourly u850 ...', flush=True)
    with Pool(NPROC) as pool:
        r = pool.map(month_worker, range(len(JJASON)))
    mt_lat_d = np.concatenate([a[0] for a in r])
    mt_lon_d = np.concatenate([a[1] for a in r])
    np.savez(CACHE, mt_lat=mt_lat_d, mt_lon=mt_lon_d)

with nc.Dataset(RIDGE) as d:
    rh = np.asarray(d.variables['ridge_lat_hourly'][:], dtype=np.float64)
    ridge_y_file = np.asarray(d.variables['ridge_lat_yearly'][:], dtype=np.float64)
rh = rh.reshape(ND, 24)
with warnings.catch_warnings():
    warnings.simplefilter('ignore', RuntimeWarning)
    ridge_d = np.nanmean(rh, axis=1)

out('Daily series: ridge (P4u, 5880-based) valid days %.1f%%; MT axis (120–150°E) valid days %.1f%%; MT east end valid %.1f%%'
    % (100 * np.isfinite(ridge_d).mean(), 100 * np.isfinite(mt_lat_d).mean(), 100 * np.isfinite(mt_lon_d).mean()))


def yearly(x):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.array([np.nanmean(x[DYEAR == y]) for y in YEARS])


ridge_y, mtlat_y, mtlon_y = yearly(ridge_d), yearly(mt_lat_d), yearly(mt_lon_d)
mtfrac_y = np.array([np.isfinite(mt_lat_d[DYEAR == y]).mean() for y in YEARS])
gd = np.load(OUT + 'Review_genesis_drivers.npz')
gen_lat, gen_lon = gd['gen_lat'], gd['gen_lon']
vort_lat = gd['cen_vort'][:, 1]
out(f'check: yearly ridge from daily vs file ridge_lat_yearly r = {np.corrcoef(ridge_y, ridge_y_file)[0, 1]:.3f}')
for nm, x in (('ridge lat', ridge_y), ('MT axis lat (120–150°E)', mtlat_y), ('fraction of days with MT', mtfrac_y),
              ('MT east end', mtlon_y), ('genesis lat', gen_lat), ('genesis lon', gen_lon)):
    s, _, p, ci = ru.trend_eff(YEARS, x)
    out(f'  {nm:<28} mean {np.nanmean(x):7.2f}  trend {s * 10:+.3f} ± {ci * 10:.3f} /dec (p={p:.3f})')


# ============================================================================= A. 年際中介分析
def detr(x):
    t = np.arange(len(x), dtype=float)
    ok = np.isfinite(x)
    p = np.polyfit(t[ok], x[ok], 1)
    return x - np.polyval(p, t)


def z(x):
    return (x - np.nanmean(x)) / np.nanstd(x)


def ols(Y, Xs):
    X = np.column_stack([np.ones(len(Y))] + list(Xs))
    b, *_ = np.linalg.lstsq(X, Y, rcond=None)
    e = Y - X @ b
    dof = len(Y) - X.shape[1]
    se = np.sqrt(np.diag(np.sum(e * e) / dof * np.linalg.inv(X.T @ X)))
    return b[1:], 2 * stats.t.sf(np.abs(b[1:] / se[1:]), dof)


def mediation(X, M, Y, nboot=5000, detrend=True):
    ok = np.isfinite(X) & np.isfinite(M) & np.isfinite(Y)
    X, M, Y = X[ok], M[ok], Y[ok]
    if detrend:
        X, M, Y = detr(X), detr(M), detr(Y)
    X, M, Y = z(X), z(M), z(Y)

    def core(i):
        a = ols(M[i], [X[i]])[0][0]
        bb = ols(Y[i], [X[i], M[i]])[0]
        c = ols(Y[i], [X[i]])[0][0]
        return a, bb[1], c, bb[0], a * bb[1]
    est = core(np.arange(len(X)))
    bs = np.array([core(rng.choice(len(X), len(X))) for _ in range(nboot)])
    ci = np.percentile(bs, [2.5, 97.5], axis=0)
    p_a = ols(M, [X])[1][0]
    p_bc = ols(Y, [X, M])[1]
    return dict(a=est[0], b=est[1], c=est[2], cp=est[3], ab=est[4], ci=ci, p_a=p_a, p_b=p_bc[1], p_cp=p_bc[0],
                prop=est[4] / est[2] if abs(est[2]) > 1e-9 else np.nan, n=len(X))


def report_med(label, r):
    out(f'  {label}')
    out(f'    a (M~X) {r["a"]:+.2f} (p={r["p_a"]:.3f}) | b (Y~M|X) {r["b"]:+.2f} (p={r["p_b"]:.3f}) | total c {r["c"]:+.2f} | '
        f'direct c\' {r["cp"]:+.2f} (p={r["p_cp"]:.3f}) | indirect a·b {r["ab"]:+.2f} [{r["ci"][0, 4]:+.2f}, {r["ci"][1, 4]:+.2f}] | '
        f'mediated {100 * r["prop"]:.0f}%  (n={r["n"]})')


out('')
out('A. Interannual mediation (detrended, standardized; 95% CI from 5000 bootstrap resamples of years)')
MED = {}
for mlab, M in (('MT axis lat', mtlat_y), ('MT east end', mtlon_y), ('GPI low-level vorticity lat', vort_lat)):
    MED[('ridge', mlab, 'gen_lat')] = mediation(ridge_y, M, gen_lat)
    report_med(f'X = ridge lat → M = {mlab} → Y = genesis lat', MED[('ridge', mlab, 'gen_lat')])
for mlab, M in (('MT axis lat', mtlat_y), ('GPI low-level vorticity lat', vort_lat)):
    r = mediation(M, ridge_y, gen_lat)
    report_med(f'(reverse order) X = {mlab} → M = ridge lat → Y = genesis lat', r)
MED[('ridge', 'MT east end', 'gen_lon')] = mediation(ridge_y, mtlon_y, gen_lon)
report_med('X = ridge lat → M = MT east end → Y = genesis lon', MED[('ridge', 'MT east end', 'gen_lon')])
out('  (undetrended, i.e. including the trend)')
r = mediation(ridge_y, mtlat_y, gen_lat, detrend=False)
report_med('X = ridge lat → M = MT axis lat → Y = genesis lat', r)

# ============================================================================= B. 逐日超前–落後
clim = {}


def anom(x):
    a = np.full(ND, np.nan)
    c = np.array([np.nanmean(x[DOY == k]) for k in range(183)])
    from scipy.ndimage import uniform_filter1d
    c = uniform_filter1d(c, 15, mode='nearest')
    a = x - c[DOY]
    for y in YEARS:                                   # 扣掉各年季節平均（只看季內變化）
        s = DYEAR == y
        a[s] -= np.nanmean(a[s])
    return a


ra, ma = anom(ridge_d), anom(mt_lat_d)


def lagcorr(x, y, lag):
    """corr(x(t), y(t+lag))，只在同一季內配對"""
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
    return np.corrcoef(a[ok], b[ok])[0, 1], ok.sum()


LAGS = np.arange(-20, 21)
cc = np.array([lagcorr(ra, ma, L)[0] for L in LAGS])
out('')
out('B. Daily lead–lag (anomalies from the smoothed daily climatology and each season\'s mean; same-season pairs only)')
out('   corr(ridge(t), MT axis lat(t + lag)); positive lag = ridge leads')
out('   ' + '  '.join(f'{L:+d}:{c:+.2f}' for L, c in zip(LAGS[::2], cc[::2])))
out(f'   maximum |r| at lag {LAGS[np.argmax(np.abs(cc))]:+d} days (r = {cc[np.argmax(np.abs(cc))]:+.2f}); '
    f'mean r for lags +1…+10 = {cc[(LAGS >= 1) & (LAGS <= 10)].mean():+.3f}, lags −10…−1 = {cc[(LAGS <= -1) & (LAGS >= -10)].mean():+.3f}')


def granger(cause, effect, p=5):
    rows_y, rows_own, rows_c = [], [], []
    for yr in YEARS:
        idx = np.where(DYEAR == yr)[0]
        e, c = effect[idx], cause[idx]
        for t in range(p, len(idx)):
            rows_y.append(e[t])
            rows_own.append(e[t - p:t][::-1])
            rows_c.append(c[t - p:t][::-1])
    Y, O, Cc = np.array(rows_y), np.array(rows_own), np.array(rows_c)
    ok = np.isfinite(Y) & np.all(np.isfinite(O), 1) & np.all(np.isfinite(Cc), 1)
    Y, O, Cc = Y[ok], O[ok], Cc[ok]
    Xr = np.column_stack([np.ones(len(Y)), O])
    Xf = np.column_stack([Xr, Cc])
    rss_r = np.sum((Y - Xr @ np.linalg.lstsq(Xr, Y, rcond=None)[0]) ** 2)
    rss_f = np.sum((Y - Xf @ np.linalg.lstsq(Xf, Y, rcond=None)[0]) ** 2)
    df2 = len(Y) - Xf.shape[1]
    F = ((rss_r - rss_f) / p) / (rss_f / df2)
    return F, stats.f.sf(F, p, df2), len(Y), 1 - rss_f / rss_r


for pp in (3, 5, 10):
    F1, p1, n1, g1 = granger(ra, ma, pp)
    F2, p2, n2, g2 = granger(ma, ra, pp)
    out(f'   Granger (p = {pp} days): ridge → MT axis F = {F1:.2f} (p = {p1:.2g}, extra variance {100 * g1:.2f}%, n = {n1}); '
        f'MT axis → ridge F = {F2:.2f} (p = {p2:.2g}, extra variance {100 * g2:.2f}%)')

# ============================================================================= C. 逐颱風
tracks = A.load_ibtracs()
rows = []
for (yi, lo, la, tt) in tracks:
    s = tt[0].decode() if isinstance(tt[0], bytes) else str(tt[0])
    d0 = dt.date(int(s[:4]), int(s[5:7]), int(s[8:10]))
    if d0 not in DAY_INDEX:
        continue
    i0 = DAY_INDEX[d0]
    w1 = [i0 - k for k in range(3, 8)]                   # 生成前 7–3 天
    w0 = [i0 - 1, i0]
    if min(w1) < 0 or DATES[min(w1)].year != d0.year:
        continue
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        rows.append((d0.year, d0.month, lo[0], la[0], np.nanmean(ridge_d[w1]), np.nanmean(mt_lat_d[w1]),
                     np.nanmean(ridge_d[w0]), np.nanmean(mt_lat_d[w0]), np.nanmean(ra[w1]), np.nanmean(ma[w1])))
T = np.array(rows, dtype=float)
yr_t, mo_t, glon_t, glat_t, rid7, mt7, rid0, mt0, ra7, ma7 = T.T
out('')
out(f'C. Per-TC analysis: {len(T)} TCs with genesis in JJASON and the full 7-day window inside the season')


def month_anom(x):
    a = x.copy()
    for m in ru.MONTHS:
        s = mo_t == m
        a[s] = x[s] - np.nanmean(x[s])
    return a


gl_a, r7_a, m7_a, m0_a = month_anom(glat_t), month_anom(rid7), month_anom(mt7), month_anom(mt0)
ok = np.isfinite(gl_a) & np.isfinite(r7_a) & np.isfinite(m7_a)
for lab, Xs in (('ridge(−7…−3 d)', [r7_a]), ('MT axis(−7…−3 d)', [m7_a]), ('ridge + MT axis (−7…−3 d)', [r7_a, m7_a])):
    b, p = ols(z(gl_a[ok]), [z(x[ok]) for x in Xs])
    out(f'   genesis lat anomaly ~ {lab:<28}: β = ' + ', '.join(f'{bb:+.2f} (p={pv:.3g})' for bb, pv in zip(b, p))
        + f'   n = {ok.sum()}')
ok2 = np.isfinite(gl_a) & np.isfinite(r7_a) & np.isfinite(m0_a)
rC = mediation(r7_a[ok2], m0_a[ok2], gl_a[ok2], nboot=2000, detrend=False)
report_med('mediation per TC: ridge(−7…−3 d) → MT axis(−1…0 d) → genesis lat (month anomalies)', rC)

# ============================================================================= D. 生成緯度 − 當天脊線
diff = glat_t - np.array([np.nan if not np.isfinite(x) else x for x in rid0])
dy = np.array([np.nanmean(diff[yr_t == y]) for y in YEARS])
s, _, p, ci = ru.trend_eff(YEARS, dy)
s_g, _, p_g, _ = ru.trend_eff(YEARS, np.array([np.nanmean(glat_t[yr_t == y]) for y in YEARS]))
s_r, _, p_r, _ = ru.trend_eff(YEARS, np.array([np.nanmean(rid0[yr_t == y]) for y in YEARS]))
out('')
out('D. Genesis latitude relative to the ridge on the genesis day (per TC, yearly mean)')
out(f'   genesis lat trend {s_g * 10:+.2f}/dec (p={p_g:.3f}); ridge on genesis days {s_r * 10:+.2f}/dec (p={p_r:.3f}); '
    f'genesis − ridge {s * 10:+.2f} ± {ci * 10:.2f}/dec (p={p:.3f}); mean distance {np.nanmean(dy):.1f}°')
out(f'   → a 1:1 shift with the ridge would explain {100 * s_r / s_g:.0f}% of the genesis-latitude trend')

with open(OUT + 'Review_genesis_mediation.txt', 'w') as fh:
    fh.write('\n'.join(lines) + '\n')

# ============================================================================= 圖
fig, axs = plt.subplots(1, 3, figsize=(21, 6))
ax = axs[0]
ax.plot(LAGS, cc, 'o-', color='navy', linewidth=2, markersize=4)       # 配色沿用正文圖
ax.axhline(0, color='gray', lw=0.8)
ax.axvline(0, color='gray', lw=0.8)
ax.set_xlabel('lag (days); positive = ridge leads MT')
ax.set_ylabel('r')
ax.set_title('(a) Daily anomalies: corr(ridge(t), MT axis lat(t+lag))', fontweight='bold')
ax.grid(ls=':')
ax = axs[1]
for x, lab, c in ((z(detr(ridge_y)), 'ridge lat', 'navy'), (z(detr(mtlat_y)), 'MT axis lat', 'firebrick'),
                  (z(detr(gen_lat)), 'genesis lat', 'darkgreen')):
    ax.plot(YEARS, x, 'o-', color=c, linewidth=1.8, markersize=4, label=lab)
ax.legend()
ax.set_title('(b) Detrended, standardized yearly series', fontweight='bold')
ax.grid(ls=':')
ax = axs[2]
labs, vals, los, his = [], [], [], []
for key, r in MED.items():
    for nm, j in (('a', 0), ('b', 1), ('c', 2), ("c'", 3), ('a·b', 4)):
        labs.append(f'ridge → {key[1][:16]} → {key[2]}: {nm}')
        v = r[['a', 'b', 'c', 'cp', 'ab'][j]]
        vals.append(v)
        los.append(v - r['ci'][0, j])
        his.append(r['ci'][1, j] - v)
yy = np.arange(len(labs))[::-1]
ax.errorbar(vals, yy, xerr=[los, his], fmt='o', color='crimson', capsize=3)
ax.axvline(0, color='k', lw=0.8)
ax.set_yticks(yy)
ax.set_yticklabels(labs, fontsize=8)
ax.set_title('(c) Mediation paths (standardized, 95% CI)', fontweight='bold')
ax.grid(ls=':')
plt.tight_layout()
plt.savefig(OUT + 'Review_genesis_mediation.png', dpi=250, bbox_inches='tight')
print('saved', OUT + 'Review_genesis_mediation.png')
