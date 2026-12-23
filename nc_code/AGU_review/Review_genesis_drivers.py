#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[review] 生成位置改變的主因，以及在 Tv 調整架構下 WNPSH 如何影響 TC 路徑 (2026-12-04)

Part 1 生成位置（6–11 月、與 Figure 7 相同的 IBTrACS 篩選）
  GPI 診斷（Emanuel & Nolan 2004 的形式，ERA5 月平均場，1° 網格）：
      GPI = |10^5 η850|^1.5 · (H/50)^3 · (Vp/70)^3 · (1 + 0.1 Vs)^-2
      η850 = 850 hPa 絕對渦度；H = (RH500 + RH750)/2（代替 600 hPa）；Vs = |V200 − V850|；
      Vp = 8·(T_rel + 6.75) m/s：以相對海溫近似潛在強度（Vecchi & Soden 2007），
      T_rel = 局地 t2m − 20°S–20°N 海洋平均 t2m（T_rel = 2 K 時 Vp = 70 m/s）
  - GPI 加權重心（0–35°N、100–180°E 海洋）與生成重心的年際相關、晚期 − 早期位移
  - 單一因子：只讓一個因子改變（年際：該年；晚期−早期：晚期），其餘用氣候值（早期）→ 各因子造成的重心位移
  - 年際相關（原始、去趨勢；有效自由度 p）與趨勢一致性：
    P = β_detrended × X 的趨勢 / Y 的趨勢（X 的趨勢按年際關係能解釋多少 Y 的趨勢；bootstrap 年份 95% CI）
    X：GPI 與各因子重心、Niño3.4（t2m）、季風槽東端（5–20°N 有 u850 > 0 的最東經度）、
       WNPSH 指標（ERA5、P4u 正文、F6U 全期擬合）
Part 2 路徑（Tv 調整架構）
  Tv 調整量每個月是單一常數（空間均勻），不改變位勢梯度，所以不改變地轉風與駛流；
  調整只改變「哪一條等值線算 5880」。在這個架構下，WNPSH 能影響路徑的只有環流（梯度）本身。
  - 駛流指標（300–850 hPa 月平均，與 Figure 8 相同的檔案）：
    駛流脊線緯度（120–150°E 由東風轉西風的緯度）、西側南風分量 V (120–140°E, 15–30°N)、東風 U (130–160°E, 10–20°N)
  - 路徑指標：TC 點平均緯度、125–145°E 帶內平均緯度、轉向緯度（6 小時點：前 12 h 西行、後 12 h 東行）、轉向比例
  - 相關鏈：WNPSH 脊線（調整後）→ 駛流脊線 → 轉向緯度；多變數迴歸（脊線 + 生成緯度）
  - 駛流一致性圖：駛流場對（去趨勢）WNPSH 指標的迴歸 × 指標趨勢 × 45，與觀測駛流趨勢 × 45 比較
輸出：review_analyses/Review_genesis_drivers.png、Review_track_mechanism.png、Review_genesis_drivers.txt
"""
import os

os.environ['OMP_NUM_THREADS'] = '8'
import numpy as np  # noqa: E402
import netCDF4 as nc  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

import review_utils as ru  # noqa: E402
import Review_WNPSH_attribution as A  # noqa: E402
import Review_fullrecord_fit as RF  # noqa: E402

OUT = ru.OUT_DIR
CACHE = OUT + 'cache_genesis_drivers.npz'
UV_FILE = '/Dellwork4/cwuchiu/Monthly_UV/Monthly_UV.nc'              # JJASON 1979–2025, 850–200 hPa
RH_FILE = '/Dellwork4/cwuchiu/Monthly/Monthly_1979-2024_pre.nc'      # 全年 1979–2024
T2_FILE = '/Dellwork4/cwuchiu/Monthly/t1940-2024_sfc.nc'             # 全年 1940–2024
LSM_FILE = '/Dellwork4/cwuchiu/land.nc'                              # 0.25°, 100–180°E, 50–0°N
STEER_FILE = '/Dellwork4/cwuchiu/Monthly_steering_1979_2025_300-850hPa.nc'
WKEYS = ['ERA5', 'P4u', 'F6U']
WMET = ['ridge', 'centroid_lon', 'centroid_lat', 'west', 'north', 'area_main']
YEARS = ru.YEARS
NY = len(YEARS)
late_y = YEARS >= ru.SPLIT_YEAR
A_E, OMEGA, G0 = 6.371e6, 7.292e-5, 9.80665
LAT1 = np.arange(41, -2, -1.0)          # 讀取範圍（含邊界供微分）
LON1 = np.arange(99, 182, 1.0)
ROWS = ((90 - LAT1) * 4).astype(int)
COLS = (LON1 * 4).astype(int)
CROP = (slice(1, 42), slice(1, 82))     # → 40…0°N、100…180°E
LATC, LONC = LAT1[1:42], LON1[1:82]
LON2, LAT2 = np.meshgrid(LONC, LATC)
COS2 = np.cos(np.deg2rad(LAT2))
rng = np.random.default_rng(2026)
lines = []


def out(s=''):
    print(s, flush=True)
    lines.append(s)


def read_block(var, tsel, extra=()):
    """全球 0.25° 變數 → 1° 子網格 (LAT1 × LON1)"""
    blk = np.asarray(var[(tsel,) + tuple(extra) + (slice(ROWS[0], ROWS[-1] + 1), slice(COLS[0], COLS[-1] + 1))],
                     dtype=np.float64)
    return blk[..., ::4, ::4]


# ============================================================================= 讀資料（快取）
if os.path.exists(CACHE):
    z = np.load(CACHE)
    u850, v850, u200, v200, rh, t2, trop, nino = (z[k] for k in
                                                  ('u850', 'v850', 'u200', 'v200', 'rh', 't2', 'trop', 'nino'))
else:
    print('reading ERA5 monthly fields ...', flush=True)
    with nc.Dataset(UV_FILE) as d:
        d.set_auto_mask(False)
        plev = np.array(d.variables['pressure_level'][:])
        k850, k200 = int(np.where(plev == 850)[0][0]), int(np.where(plev == 200)[0][0])
        u850 = read_block(d.variables['u'], slice(0, 276), (k850,))
        v850 = read_block(d.variables['v'], slice(0, 276), (k850,))
        u200 = read_block(d.variables['u'], slice(0, 276), (k200,))
        v200 = read_block(d.variables['v'], slice(0, 276), (k200,))
    rh = np.zeros((276,) + u850.shape[1:])
    with nc.Dataset(RH_FILE) as d:
        d.set_auto_mask(False)
        plev = np.array(d.variables['pressure_level'][:])
        k5, k7 = int(np.where(plev == 500)[0][0]), int(np.where(plev == 750)[0][0])
        for y in range(NY):
            blk = read_block(d.variables['r'], slice(y * 12 + 5, y * 12 + 11), (slice(None),))
            rh[y * 6:(y + 1) * 6] = 0.5 * (blk[:, k5] + blk[:, k7])
    t2 = np.zeros((276,) + u850.shape[1:])
    trop = np.zeros(276)
    nino = np.zeros(276)
    with nc.Dataset(T2_FILE) as d:
        d.set_auto_mask(False)
        zs = np.asarray(d.variables['z'][0, 280:441, :]) / G0
        ocean_trop = np.abs(zs) < 5.0
        wt = np.cos(np.deg2rad(np.linspace(20, -20, 161)))[:, None] * ocean_trop
        print('tropical ocean fraction (|z_sfc| < 5 m):', round(float(ocean_trop.mean()), 3), flush=True)
        base = (YEARS[0] - 1940) * 12
        for y in range(NY):
            ts = slice(base + y * 12 + 5, base + y * 12 + 11)
            t2[y * 6:(y + 1) * 6] = read_block(d.variables['t2m'], ts, ())
            band = np.asarray(d.variables['t2m'][ts, 280:441, :], dtype=np.float64)
            trop[y * 6:(y + 1) * 6] = np.sum(band * wt, axis=(1, 2)) / wt.sum()
            nino[y * 6:(y + 1) * 6] = band[:, 340 - 280:361 - 280, 760:961].mean(axis=(1, 2))
    np.savez(CACHE, u850=u850, v850=v850, u200=u200, v200=v200, rh=rh, t2=t2, trop=trop, nino=nino)

with nc.Dataset(LSM_FILE) as d:
    lsm = np.asarray(d.variables['lsm'][0])
    llat = np.asarray(d.variables['latitude'][:])
    llon = np.asarray(d.variables['longitude'][:])
OCEAN = lsm[np.ix_([int(np.argmin(np.abs(llat - v))) for v in LATC],
                   [int(np.argmin(np.abs(llon - v))) for v in LONC])] < 0.5
DOM = OCEAN & (LAT2 <= 35)

# ============================================================================= GPI
phi = np.deg2rad(LAT1)[:, None]
lam = np.deg2rad(LON1)
f_cor = 2 * OMEGA * np.sin(phi)


def abs_vort(u, v):
    dvdx = np.gradient(v, lam, axis=-1) / (A_E * np.cos(phi))
    dudy = np.gradient(u * np.cos(phi), np.deg2rad(LAT1), axis=-2) / (A_E * np.cos(phi))
    return (dvdx - dudy + f_cor)[..., CROP[0], CROP[1]]


ETA = abs_vort(u850, v850)
VS = np.hypot(u200 - u850, v200 - v850)[..., CROP[0], CROP[1]]
RH = np.clip(rh[..., CROP[0], CROP[1]], 0, 100)
TREL = t2[..., CROP[0], CROP[1]] - trop[:, None, None]
FACT = {'vort': ETA, 'rh': RH, 'trel': TREL, 'shear': VS}
FNAME = {'vort': 'low-level vorticity', 'rh': 'mid-level humidity', 'trel': 'relative SST (t2m)', 'shear': 'vertical shear'}


def gpi(eta, h, trel, vs):
    vp = np.clip(8.0 * (trel + 6.75), 0, None)
    g = np.abs(1e5 * eta) ** 1.5 * (h / 50.0) ** 3 * (vp / 70.0) ** 3 * (1 + 0.1 * vs) ** -2
    return np.where(DOM, g, 0.0)


def centroid(g):
    w = g * COS2
    return np.sum(w * LON2) / w.sum(), np.sum(w * LAT2) / w.sum()


def pdf(g):
    w = g * COS2
    return w / w.sum()


mon = np.tile(np.arange(6), NY)
clim = {k: np.array([v[mon == m].mean(0) for m in range(6)]) for k, v in FACT.items()}
late_m = np.repeat(late_y, 6)
climE = {k: np.array([v[(mon == m) & ~late_m].mean(0) for m in range(6)]) for k, v in FACT.items()}
climL = {k: np.array([v[(mon == m) & late_m].mean(0) for m in range(6)]) for k, v in FACT.items()}


def gpi_from(src):
    return gpi(src['vort'], src['rh'], src['trel'], src['shear'])


# 年際：全部因子 / 單一因子
gpi_year = {'all': np.zeros((NY,) + LON2.shape)}
for k in FACT:
    gpi_year[k] = np.zeros((NY,) + LON2.shape)
for y in range(NY):
    sl = slice(y * 6, (y + 1) * 6)
    gpi_year['all'][y] = gpi(ETA[sl], RH[sl], TREL[sl], VS[sl]).sum(0)
    for k in FACT:
        src = dict(clim)
        src[k] = FACT[k][sl]
        gpi_year[k][y] = gpi_from(src).sum(0)
cen_year = {k: np.array([centroid(g) for g in v]) for k, v in gpi_year.items()}      # (46, 2)

# 晚期 − 早期
G_E = gpi_from(climE).sum(0)
G_L = gpi_from(climL).sum(0)
G_single = {}
for k in FACT:
    src = dict(climE)
    src[k] = climL[k]
    G_single[k] = gpi_from(src).sum(0)
G_E_mon = gpi_year['all'][~late_y].mean(0)
G_L_mon = gpi_year['all'][late_y].mean(0)

# ============================================================================= TC 資料
tracks = A.load_ibtracs()
t_year = np.array([t[0] for t in tracks]) + YEARS[0]
g_lon = np.array([t[1][0] for t in tracks])
g_lat = np.array([t[2][0] for t in tracks])
late_g = t_year >= ru.SPLIT_YEAR
gen_lon = np.array([g_lon[t_year == y].mean() for y in YEARS])
gen_lat = np.array([g_lat[t_year == y].mean() for y in YEARS])
lat_e = np.append(LATC[::-1] - 0.5, LATC[0] + 0.5)
lon_e = np.append(LONC - 0.5, LONC[-1] + 0.5)


def gdens(lo, la):
    h, _, _ = np.histogram2d(la, lo, bins=(lat_e, lon_e))
    h = h[::-1]
    return h / h.sum()


D_obs = gdens(g_lon[late_g], g_lat[late_g]) - gdens(g_lon[~late_g], g_lat[~late_g])

# 路徑指標
pt_lat_all, pt_lat_band, rec_lat, rec_frac, rec_gen_lat = (np.full(NY, np.nan) for _ in range(5))
rec_flag = np.zeros(len(tracks), bool)
rec_lat_tc = np.full(len(tracks), np.nan)
for i, (yi, lo, la, tt) in enumerate(tracks):
    hrs = np.array([int((s.decode() if isinstance(s, bytes) else str(s))[11:13]) for s in tt])
    m6 = hrs % 6 == 0
    x, yv = lo[m6], la[m6]
    if len(x) < 5:
        continue
    dx = np.diff(x)
    for j in range(2, len(x) - 2):
        if dx[j - 2] < 0 and dx[j - 1] < 0 and dx[j] > 0 and dx[j + 1] > 0:
            rec_flag[i] = True
            rec_lat_tc[i] = yv[j]
            break
all_lat = {y: [] for y in YEARS}
band_lat = {y: [] for y in YEARS}
for (yi, lo, la, tt) in tracks:
    y = YEARS[yi]
    all_lat[y].extend(la.tolist())
    band_lat[y].extend(la[(lo >= 125) & (lo <= 145)].tolist())
for n, y in enumerate(YEARS):
    sel = t_year == y
    pt_lat_all[n] = np.mean(all_lat[y])
    pt_lat_band[n] = np.mean(band_lat[y]) if band_lat[y] else np.nan
    rec_frac[n] = rec_flag[sel].mean()
    rec_lat[n] = np.nanmean(rec_lat_tc[sel & rec_flag]) if np.any(sel & rec_flag) else np.nan
    rec_gen_lat[n] = g_lat[sel & rec_flag].mean() if np.any(sel & rec_flag) else np.nan

# 駛流（Figure 8 使用的月平均 300–850 hPa 駛流）
with nc.Dataset(STEER_FILE) as d:
    Us = np.asarray(d.variables['U_steer'][:276], dtype=np.float64)
    Vs_ = np.asarray(d.variables['V_steer'][:276], dtype=np.float64)
    slat = np.asarray(d.variables['latitude'][:])
    slon = np.asarray(d.variables['longitude'][:])
# 檢查月份順序與定義：第 0 個月與第 275 個月用 Monthly_UV 850–300 hPa 簡單平均重算
with nc.Dataset(UV_FILE) as d:
    d.set_auto_mask(False)
    plev = np.array(d.variables['pressure_level'][:])
    ks = np.where((plev >= 300) & (plev <= 850))[0]
    for it in (0, 275):
        uu = np.asarray(d.variables['u'][it, ks, 160:361, 400:721], dtype=np.float64).mean(0)
        r_ = np.corrcoef(uu.ravel(), Us[it].ravel())[0, 1]
        out(f'steering check month {it}: corr(U_steer, mean u 850–300) = {r_:.4f}, max |diff| = {np.max(np.abs(uu - Us[it])):.2f} m/s')
Uy, Vy = ru.yearly_mean(Us), ru.yearly_mean(Vs_)
jl = lambda a, b: (slat >= a) & (slat <= b)         # noqa: E731
il = lambda a, b: (slon >= a) & (slon <= b)         # noqa: E731


def steer_ridge(U):
    """120–150°E 平均的 U_steer 剖面：10–45°N 之間最北的「南側東風 → 北側西風」零線緯度（線性內插）"""
    order = np.argsort(slat)                          # 0 → 50
    lats = slat[order]
    prof = U[order][:, il(120, 150)].mean(1)
    ok = np.where((lats >= 10) & (lats <= 45) & (prof >= 0) & (np.roll(prof, 1) < 0))[0]
    if not len(ok):
        return np.nan
    j = ok[-1]
    return lats[j - 1] + (0 - prof[j - 1]) * (lats[j] - lats[j - 1]) / (prof[j] - prof[j - 1])


st_ridge = np.array([steer_ridge(Uy[y]) for y in range(NY)])
st_vwest = np.array([Vy[y][np.ix_(jl(15, 30), il(120, 140))].mean() for y in range(NY)])
st_ueast = np.array([Uy[y][np.ix_(jl(10, 20), il(130, 160))].mean() for y in range(NY)])

# 季風槽東端（年平均 u850, 5–20°N）
u850c = u850[..., CROP[0], CROP[1]]
u850y = ru.yearly_mean(u850c)


def mt_east(U):
    band = (LATC >= 5) & (LATC <= 20)
    westerly = (U[band] > 0).any(axis=0)
    if not westerly[0]:
        return np.nan
    j = np.argmin(westerly) if not westerly.all() else len(LONC)
    return LONC[j - 1]


mt_lon = np.array([mt_east(u850y[y]) for y in range(NY)])
nino_y = ru.yearly_mean(nino)

# WNPSH
_, wy = RF.load_features(WKEYS)


# ============================================================================= 統計工具
def r1(x):
    x = x - x.mean()
    return np.sum(x[:-1] * x[1:]) / np.sum(x * x)


def detr(x):
    t = np.arange(len(x), dtype=float)
    return x - np.polyval(np.polyfit(t, x, 1), t)


def corr_eff(a, b, detrend=False):
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if detrend:
        a, b = detr(a), detr(b)
    r = stats.pearsonr(a, b)[0]
    ra, rb = r1(a), r1(b)
    neff = np.clip(len(a) * (1 - ra * rb) / (1 + ra * rb), 4, len(a))
    t = r * np.sqrt((neff - 2) / max(1 - r * r, 1e-12))
    return r, 2 * stats.t.sf(abs(t), neff - 2)


def congr(Y, X, nboot=1000):
    ok = np.isfinite(Y) & np.isfinite(X)
    yrs = YEARS[ok].astype(float)
    Y, X = Y[ok], X[ok]

    def core(idx):
        t, yy, xx = yrs[idx], Y[idx], X[idx]
        sY, iY = np.polyfit(t, yy, 1)
        sX, iX = np.polyfit(t, xx, 1)
        yd, xd = yy - (sY * t + iY), xx - (sX * t + iX)
        beta = np.sum(xd * yd) / np.sum(xd * xd)
        return beta * sX / sY * 100
    act = core(np.arange(len(Y)))
    bs = np.array([core(rng.choice(len(Y), len(Y))) for _ in range(nboot)])
    return act, np.percentile(bs, [2.5, 97.5])


def row(label, Y, X):
    rr, pr = corr_eff(Y, X)
    rd, pd = corr_eff(Y, X, detrend=True)
    c, ci = congr(Y, X)
    s, _, p, _ = ru.trend_eff(YEARS, X)
    out(f'  {label:<34} trend {s * 10:+7.3f}/dec (p={p:.2f}) | r {rr:+.2f} (p={pr:.3f}) | detrended r {rd:+.2f} '
        f'(p={pd:.3f}) | trend explained {c:+6.0f}% [{ci[0]:+.0f}, {ci[1]:+.0f}]')
    return dict(r=rr, p=pr, rd=rd, pd=pd, c=c, ci=ci)


def ols_std(Y, Xs):
    """去趨勢後的多變數迴歸：標準化係數、t 檢定 p（n − k − 1）"""
    ok = np.isfinite(Y) & np.all([np.isfinite(x) for x in Xs], axis=0)
    Yd = detr(Y[ok])
    Xd = np.column_stack([detr(x[ok]) for x in Xs])
    Ys = (Yd - Yd.mean()) / Yd.std()
    Xz = (Xd - Xd.mean(0)) / Xd.std(0)
    Xm = np.column_stack([np.ones(len(Ys)), Xz])
    b, res, *_ = np.linalg.lstsq(Xm, Ys, rcond=None)
    e = Ys - Xm @ b
    dof = len(Ys) - Xm.shape[1]
    cov = np.sum(e * e) / dof * np.linalg.inv(Xm.T @ Xm)
    p = 2 * stats.t.sf(np.abs(b / np.sqrt(np.diag(cov))), dof)
    r2 = 1 - np.sum(e * e) / np.sum(Ys * Ys)
    return b[1:], p[1:], r2


def smooth(x):
    return gaussian_filter(x, 2)


def proj(x, ref):
    return np.sum(x * ref) / np.sum(ref * ref) * 100


# ============================================================================= Part 1 輸出
out('=' * 120)
out('PART 1. What moved TC genesis? (JJASON, 1979–2024; early 1979–2001, late 2002–2024)')
s, _, p, ci = ru.trend_eff(YEARS, gen_lon)
out(f'  genesis mean lon trend {s * 10:+.2f} ± {ci * 10:.2f} °/decade (p={p:.3f}); late − early {gen_lon[late_y].mean() - gen_lon[~late_y].mean():+.2f}°')
s, _, p, ci = ru.trend_eff(YEARS, gen_lat)
out(f'  genesis mean lat trend {s * 10:+.2f} ± {ci * 10:.2f} °/decade (p={p:.3f}); late − early {gen_lat[late_y].mean() - gen_lat[~late_y].mean():+.2f}°')
obs_shift = (g_lon[late_g].mean() - g_lon[~late_g].mean(), g_lat[late_g].mean() - g_lat[~late_g].mean())
out(f'  all-TC genesis centroid late − early: Δlon {obs_shift[0]:+.2f}°, Δlat {obs_shift[1]:+.2f}°')
out()
out('1a. GPI centroid vs genesis centroid (interannual)')
rG = {}
rG['lon'] = row('GPI centroid lon  vs genesis lon', gen_lon, cen_year['all'][:, 0])
rG['lat'] = row('GPI centroid lat  vs genesis lat', gen_lat, cen_year['all'][:, 1])
out()
out('1b. Late − early centroid shift (GPI from period-mean fields; single factor = that factor late, others early)')
cE = centroid(G_E)
shifts = {'GPI (all factors)': np.subtract(centroid(G_L), cE),
          'GPI (monthly fields averaged)': np.subtract(centroid(G_L_mon), centroid(G_E_mon))}
for k in FACT:
    shifts[FNAME[k]] = np.subtract(centroid(G_single[k]), cE)
pdfE = pdf(G_E)
dP = {'all': pdf(G_L) - pdfE}
for k in FACT:
    dP[k] = pdf(G_single[k]) - pdfE
out(f'  {"":<32} {"Δlon":>7} {"Δlat":>7}   pattern vs observed genesis change (σ = 2°): PCC, projection')
out(f'  {"observed genesis":<32} {obs_shift[0]:+7.2f} {obs_shift[1]:+7.2f}')
for nm, sh in shifts.items():
    key = 'all' if nm.startswith('GPI (all') else next((k for k in FACT if FNAME[k] == nm), None)
    extra = ''
    if key is not None:
        a, b = smooth(dP[key]), smooth(D_obs)
        extra = f'   PCC {np.corrcoef(a.ravel(), b.ravel())[0, 1]:+.2f}, P {proj(a, b):+5.0f}%'
    out(f'  {nm:<32} {sh[0]:+7.2f} {sh[1]:+7.2f}{extra}')
out(f'  sum of single factors: Δlon {sum(shifts[FNAME[k]][0] for k in FACT):+.2f}, Δlat {sum(shifts[FNAME[k]][1] for k in FACT):+.2f} (nonlinear residual vs all)')
out()
out('1c. Interannual correlation and trend congruency with genesis LONGITUDE')
res_lon = {}
for k in FACT:
    res_lon['GPI ' + FNAME[k]] = row(f'GPI {FNAME[k]} centroid lon', gen_lon, cen_year[k][:, 0])
res_lon['Nino3.4'] = row('Niño3.4 t2m (JJASON)', gen_lon, nino_y)
res_lon['MT east'] = row('monsoon-trough east end (u850)', gen_lon, mt_lon)
for wk in WKEYS:
    for m in ('centroid_lon', 'west', 'area_main', 'ridge'):
        res_lon[f'{wk} {m}'] = row(f'WNPSH {wk} {m}', gen_lon, wy[wk][m])
out()
out('1d. Interannual correlation and trend congruency with genesis LATITUDE')
res_lat = {}
for k in FACT:
    res_lat['GPI ' + FNAME[k]] = row(f'GPI {FNAME[k]} centroid lat', gen_lat, cen_year[k][:, 1])
res_lat['Nino3.4'] = row('Niño3.4 t2m (JJASON)', gen_lat, nino_y)
res_lat['MT east'] = row('monsoon-trough east end (u850)', gen_lat, mt_lon)
for wk in WKEYS:
    for m in ('ridge', 'centroid_lat', 'north', 'area_main'):
        res_lat[f'{wk} {m}'] = row(f'WNPSH {wk} {m}', gen_lat, wy[wk][m])
out()
out('1e. Are the genesis drivers themselves related to the WNPSH? (detrended r, effective-dof p)')
for wk in ('P4u', 'F6U'):
    for m in ('ridge', 'centroid_lon', 'centroid_lat', 'west'):
        cells = []
        for nm, x in (('GPI-vort lon', cen_year['vort'][:, 0]), ('GPI-vort lat', cen_year['vort'][:, 1]),
                      ('GPI-relSST lon', cen_year['trel'][:, 0]), ('MT east', mt_lon), ('Niño3.4', nino_y)):
            rd, pd = corr_eff(wy[wk][m], x, detrend=True)
            cells.append(f'{nm} {rd:+.2f}{"*" if pd < 0.05 else " "}')
        out(f'  {wk} {m:<13} ' + ' | '.join(cells))
out()
out('1f. Multiple regression (detrended, standardized): genesis position ~ main environmental factor + WNPSH')
for wk in ('P4u', 'F6U'):
    b, p, r2 = ols_std(gen_lon, [cen_year['vort'][:, 0], wy[wk]['centroid_lon']])
    out(f'  genesis lon ~ GPI-vort lon + {wk} centroid_lon: β = {b[0]:+.2f} (p={p[0]:.3f}), {b[1]:+.2f} (p={p[1]:.3f}); R² = {r2:.2f}')
    b, p, r2 = ols_std(gen_lat, [cen_year['vort'][:, 1], wy[wk]['ridge']])
    out(f'  genesis lat ~ GPI-vort lat + {wk} ridge:        β = {b[0]:+.2f} (p={p[0]:.3f}), {b[1]:+.2f} (p={p[1]:.3f}); R² = {r2:.2f}')

# ============================================================================= Part 2 輸出
out()
out('=' * 120)
out('PART 2. How can the (Tv-adjusted) WNPSH shift TC tracks?')
off4 = ru.monthly_offsets(ru.AGU_DIR.replace('AGU_review/', '') + 'AGU_review_deg4_unw/fit_curve_deg4_2004.nc')
out(f'  Tv offset is one number per month (shape {np.shape(off4)}): it shifts Z500 uniformly, so ∇Z, geostrophic wind and')
out('  steering are unchanged; the adjustment only changes which contour is called 5880 gpm.')
for wk in WKEYS:
    rr = corr_eff(wy[wk]['ridge'], st_ridge)
    rd = corr_eff(wy[wk]['ridge'], st_ridge, detrend=True)
    out(f'  {wk:<5} ridge vs steering ridge: r {rr[0]:+.2f} (p={rr[1]:.3f}), detrended {rd[0]:+.2f} (p={rd[1]:.3f})')
out()
out('2a. Trends (per decade, effective-dof p)')
TR = {'steering ridge lat (120–150°E)': st_ridge, 'V_steer west flank (120–140°E, 15–30°N)': st_vwest,
      'U_steer 130–160°E, 10–20°N': st_ueast, 'TC point mean lat': pt_lat_all, 'TC mean lat in 125–145°E': pt_lat_band,
      'recurvature lat': rec_lat, 'recurvature fraction': rec_frac, 'genesis lat of recurving TCs': rec_gen_lat}
for nm, x in TR.items():
    s, _, p, ci = ru.trend_eff(YEARS, x)
    out(f'  {nm:<42} {s * 10:+.3f} ± {ci * 10:.3f} (p={p:.3f})')
for wk in WKEYS:
    for m in ('ridge', 'centroid_lon', 'west'):
        s, _, p, ci = ru.trend_eff(YEARS, wy[wk][m])
        out(f'  WNPSH {wk} {m:<33} {s * 10:+.3f} ± {ci * 10:.3f} (p={p:.3f})')
out()
out('2b. Chain: WNPSH → steering → track (r raw / detrended; trend congruency)')
chain = {}
for wk in WKEYS:
    chain[(wk, 'st')] = row(f'steering ridge ~ {wk} ridge', st_ridge, wy[wk]['ridge'])
chain['st_rec'] = row('recurvature lat ~ steering ridge', rec_lat, st_ridge)
for wk in WKEYS:
    chain[(wk, 'rec')] = row(f'recurvature lat ~ {wk} ridge', rec_lat, wy[wk]['ridge'])
    chain[(wk, 'band')] = row(f'TC lat 125–145°E ~ {wk} ridge', pt_lat_band, wy[wk]['ridge'])
    chain[(wk, 'all')] = row(f'TC mean lat ~ {wk} ridge', pt_lat_all, wy[wk]['ridge'])
chain['rec_gen'] = row('recurvature lat ~ genesis lat (recurvers)', rec_lat, rec_gen_lat)
chain['band_gen'] = row('TC lat 125–145°E ~ genesis lat', pt_lat_band, gen_lat)
for wk in WKEYS:
    row(f'V_steer west flank ~ {wk} centroid_lon', st_vwest, wy[wk]['centroid_lon'])
    row(f'V_steer west flank ~ {wk} west edge', st_vwest, wy[wk]['west'])
out()
out('2c. Multiple regression (detrended, standardized)')
for wk in WKEYS:
    b, p, r2 = ols_std(rec_lat, [wy[wk]['ridge'], rec_gen_lat])
    out(f'  recurvature lat ~ {wk} ridge + genesis lat: β = {b[0]:+.2f} (p={p[0]:.3f}), {b[1]:+.2f} (p={p[1]:.3f}); R² = {r2:.2f}')
    b, p, r2 = ols_std(pt_lat_band, [wy[wk]['ridge'], gen_lat])
    out(f'  TC lat 125–145°E ~ {wk} ridge + genesis lat: β = {b[0]:+.2f} (p={p[0]:.3f}), {b[1]:+.2f} (p={p[1]:.3f}); R² = {r2:.2f}')

# 駛流一致性圖
sj = np.arange(0, len(slat), 4)
si = np.arange(0, len(slon), 4)
Uc, Vc = Uy[:, sj][:, :, si], Vy[:, sj][:, :, si]
slat1, slon1 = slat[sj], slon[si]
tc_ = YEARS - YEARS.mean()


def trend45(F):
    return np.tensordot(tc_, F - F.mean(0), 1) / np.sum(tc_ ** 2) * 45


def congruent_field(F, x):
    xd = detr(x)
    Fd = F - F.mean(0) - np.multiply.outer(tc_, np.tensordot(tc_, F - F.mean(0), 1) / np.sum(tc_ ** 2))
    beta = np.tensordot(xd, Fd, 1) / np.sum(xd * xd)
    return beta * np.polyfit(YEARS, x, 1)[0] * 45


obsU, obsV = trend45(Uc), trend45(Vc)
reg = (slat1[:, None] >= 5) & (slat1[:, None] <= 40) & (slon1[None, :] >= 110)
out()
out('2d. Steering change congruent with each WNPSH index (5–40°N, 110–180°E): vector projection P and vector correlation')
cong_maps = {}
for wk in WKEYS:
    for m in ('ridge', 'centroid_lon', 'west', 'area_main'):
        cU, cV = congruent_field(Uc, wy[wk][m]), congruent_field(Vc, wy[wk][m])
        num = np.sum((cU * obsU + cV * obsV)[reg])
        den = np.sum((obsU ** 2 + obsV ** 2)[reg])
        vc = num / np.sqrt(den * np.sum((cU ** 2 + cV ** 2)[reg]))
        out(f'  {wk:<5} {m:<13} P {num / den * 100:+6.1f}%   vector corr {vc:+.2f}')
        cong_maps[(wk, m)] = (cU, cV)

with open(OUT + 'Review_genesis_drivers.txt', 'w') as fh:
    fh.write('\n'.join(lines) + '\n')
np.savez(OUT + 'Review_genesis_drivers.npz', gen_lon=gen_lon, gen_lat=gen_lat, cen_all=cen_year['all'],
         **{f'cen_{k}': cen_year[k] for k in FACT}, nino=nino_y, mt_lon=mt_lon, st_ridge=st_ridge,
         st_vwest=st_vwest, st_ueast=st_ueast, rec_lat=rec_lat, rec_frac=rec_frac, pt_lat_band=pt_lat_band,
         pt_lat_all=pt_lat_all, rec_gen_lat=rec_gen_lat)

# ============================================================================= 圖 1：生成
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import cartopy.crs as ccrs  # noqa: E402

plt.rcParams.update({'font.size': 11})
fig = plt.figure(figsize=(24, 15))
z_ = lambda x: (x - np.nanmean(x)) / np.nanstd(x)   # noqa: E731
ax = fig.add_subplot(3, 4, 1)
ax.plot(YEARS, gen_lon, 'k-o', ms=3, label='observed genesis')
ax.plot(YEARS, cen_year['all'][:, 0], '-', color='tab:orange', label='GPI centroid')
ax.plot(YEARS, cen_year['vort'][:, 0], '-', color='tab:red', label='GPI, vorticity only')
ax.set_title(f'(a) Mean genesis longitude (°E)\nr(GPI) {rG["lon"]["r"]:+.2f}, detrended {rG["lon"]["rd"]:+.2f}', fontweight='bold')
ax.legend(fontsize=9)
ax = fig.add_subplot(3, 4, 2)
ax.plot(YEARS, gen_lat, 'k-o', ms=3, label='observed genesis')
ax.plot(YEARS, cen_year['all'][:, 1], '-', color='tab:orange', label='GPI centroid')
ax.plot(YEARS, cen_year['vort'][:, 1], '-', color='tab:red', label='GPI, vorticity only')
ax.set_title(f'(b) Mean genesis latitude (°N)\nr(GPI) {rG["lat"]["r"]:+.2f}, detrended {rG["lat"]["rd"]:+.2f}', fontweight='bold')
ax.legend(fontsize=9)
ax = fig.add_subplot(3, 4, 3)
cols = {'observed genesis': 'k', 'GPI (all factors)': 'tab:orange', FNAME['vort']: 'tab:red', FNAME['rh']: 'tab:green',
        FNAME['trel']: 'tab:purple', FNAME['shear']: 'tab:blue'}
allsh = dict({'observed genesis': obs_shift}, **{k: v for k, v in shifts.items() if k != 'GPI (monthly fields averaged)'})
for nm, sh in allsh.items():
    ax.annotate('', xy=sh, xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color=cols[nm], lw=2.5))
    ax.plot([], [], color=cols[nm], lw=2.5, label=f'{nm} ({sh[0]:+.1f}°, {sh[1]:+.1f}°)')
lim = max(4, np.max(np.abs(np.array(list(allsh.values())))) + 0.5)
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim / 2, lim / 2 + 1)
ax.axhline(0, color='0.7', lw=0.6)
ax.axvline(0, color='0.7', lw=0.6)
ax.set_xlabel('Δ longitude (°)')
ax.set_ylabel('Δ latitude (°)')
ax.legend(fontsize=8.5, loc='lower left')
ax.set_title('(c) Genesis centroid shift, late − early', fontweight='bold')
ax = fig.add_subplot(3, 4, 4)
names_lon = ['GPI ' + FNAME[k] for k in FACT] + ['Nino3.4', 'MT east'] + [f'{wk} centroid_lon' for wk in WKEYS]
names_lat = ['GPI ' + FNAME[k] for k in FACT] + ['Nino3.4', 'MT east'] + [f'{wk} ridge' for wk in WKEYS]
yy = np.arange(len(names_lon))
ax.barh(yy - 0.2, [res_lon[n]['c'] for n in names_lon], 0.4, color='tab:blue', label='genesis lon')
ax.barh(yy + 0.2, [res_lat[n]['c'] for n in names_lat], 0.4, color='tab:red', label='genesis lat')
lab = [f'{a.replace("GPI ", "GPI: ")} / {b.split()[-1]}' if a != b else a for a, b in zip(names_lon, names_lat)]
ax.set_yticks(yy)
ax.set_yticklabels(lab, fontsize=8.5)
ax.invert_yaxis()
ax.axvline(0, color='k', lw=0.6)
ax.axvline(100, color='0.6', ls='--', lw=0.8)
ax.set_xlim(-60, 160)
ax.set_xlabel('trend explained by interannual relation (%)')
ax.legend(fontsize=9, loc='lower right')
ax.set_title('(d) Trend congruency', fontweight='bold')
maps = [('(e) Observed genesis density, late − early', D_obs),
        ('(f) GPI (all factors), late − early', dP['all'])] + \
       [(f'({c}) GPI, {FNAME[k]} only', dP[k]) for c, k in zip('ghij', FACT)]
for n_, (title, fld) in enumerate(maps):
    ax = fig.add_subplot(3, 4, 5 + n_, projection=ccrs.PlateCarree())
    ru.setup_map(ax, extent=(100, 180, 0, 40), labelsize=9, left=(n_ % 4 == 0))
    f2 = smooth(fld)
    vm = np.nanmax(np.abs(f2)) * 0.9
    ax.contourf(LONC, LATC, f2, levels=np.linspace(-vm, vm, 13), cmap='RdBu_r', extend='both', transform=ccrs.PlateCarree())
    if n_ > 0:
        a, b = f2, smooth(D_obs)
        title += f'\nPCC {np.corrcoef(a.ravel(), b.ravel())[0, 1]:+.2f}, P {proj(a, b):+.0f}%'
    ax.set_title(title, fontsize=11, fontweight='bold')
ax = fig.add_subplot(3, 4, 11)
for wk, c in zip(WKEYS, ('0.4', 'tab:green', 'tab:blue')):
    ax.scatter(detr(wy[wk]['centroid_lon']), detr(gen_lon), s=14, color=c,
               label=f'{wk} centroid lon: r {res_lon[wk + " centroid_lon"]["rd"]:+.2f}')
ax.set_xlabel('WNPSH centroid lon (detrended, °)')
ax.set_ylabel('genesis lon (detrended, °)')
ax.legend(fontsize=9)
ax.set_title('(k) Genesis lon vs WNPSH centroid lon', fontweight='bold')
ax = fig.add_subplot(3, 4, 12)
for wk, c in zip(WKEYS, ('0.4', 'tab:green', 'tab:blue')):
    ax.scatter(detr(wy[wk]['ridge']), detr(gen_lat), s=14, color=c,
               label=f'{wk} ridge: r {res_lat[wk + " ridge"]["rd"]:+.2f}')
ax.set_xlabel('WNPSH ridge lat (detrended, °)')
ax.set_ylabel('genesis lat (detrended, °)')
ax.legend(fontsize=9)
ax.set_title('(l) Genesis lat vs WNPSH ridge', fontweight='bold')
plt.subplots_adjust(left=0.05, right=0.99, top=0.95, bottom=0.04, wspace=0.28, hspace=0.38)
fig.savefig(OUT + 'Review_genesis_drivers.png', dpi=170)
print('saved', OUT + 'Review_genesis_drivers.png')

# ============================================================================= 圖 2：路徑
fig = plt.figure(figsize=(22, 11))
q = (slice(None, None, 2), slice(None, None, 2))
LO1, LA1 = np.meshgrid(slon1, slat1)
for n_, (title, (U_, V_)) in enumerate([('(a) Observed steering change (trend × 45 yr)', (obsU, obsV)),
                                         ('(b) Part congruent with P4u ridge', cong_maps[('P4u', 'ridge')]),
                                         ('(c) Part congruent with F6U ridge', cong_maps[('F6U', 'ridge')])]):
    ax = fig.add_subplot(2, 3, n_ + 1, projection=ccrs.PlateCarree())
    ru.setup_map(ax, extent=(100, 180, 0, 50), labelsize=9, left=(n_ == 0))
    sp = np.hypot(U_, V_)
    ax.contourf(LO1, LA1, sp, levels=np.linspace(0, 4, 9), cmap='Greys', extend='max', transform=ccrs.PlateCarree())
    qv = ax.quiver(LO1[q], LA1[q], U_[q], V_[q], scale=60, width=0.0025, color='crimson', transform=ccrs.PlateCarree())
    ax.quiverkey(qv, 0.88, 1.02, 2, '2 m/s', labelpos='E', coordinates='axes')
    for per, ls in ((~late_y, '--'), (late_y, '-')):
        ax.contour(slon, slat, Uy[per].mean(0), levels=[0], colors='navy', linestyles=ls, linewidths=1.5,
                   transform=ccrs.PlateCarree())
    ax.set_title(title + '\nnavy: U_steer = 0 (dashed early, solid late)', fontsize=11, fontweight='bold')
ax = fig.add_subplot(2, 3, 4)
ax.plot(YEARS, z_(wy['P4u']['ridge']), color='tab:green', label='WNPSH ridge P4u')
ax.plot(YEARS, z_(wy['F6U']['ridge']), color='tab:blue', label='WNPSH ridge F6U')
ax.plot(YEARS, z_(st_ridge), color='k', label='steering ridge (U=0)')
ax.plot(YEARS, z_(rec_lat), color='crimson', lw=2, label='recurvature lat')
ax.set_title('(d) Standardized time series', fontweight='bold')
ax.legend(fontsize=9, ncol=2, loc='upper left')
ax.set_ylim(-4, 4)
ax = fig.add_subplot(2, 3, 5)
items = [('steering ridge ~ P4u ridge', chain[('P4u', 'st')]), ('steering ridge ~ F6U ridge', chain[('F6U', 'st')]),
         ('recurv. lat ~ steering ridge', chain['st_rec']), ('recurv. lat ~ P4u ridge', chain[('P4u', 'rec')]),
         ('recurv. lat ~ F6U ridge', chain[('F6U', 'rec')]), ('recurv. lat ~ genesis lat', chain['rec_gen']),
         ('TC lat 125–145°E ~ F6U ridge', chain[('F6U', 'band')]), ('TC lat 125–145°E ~ genesis lat', chain['band_gen'])]
yy = np.arange(len(items))
ax.barh(yy - 0.2, [it[1]['r'] for it in items], 0.4, color='0.6', label='r (raw)')
ax.barh(yy + 0.2, [it[1]['rd'] for it in items], 0.4, color='tab:blue', label='r (detrended)')
for j, it in enumerate(items):
    ax.text(1.02, j, f'{it[1]["c"]:+.0f}%', va='center', fontsize=9)
ax.set_yticks(yy)
ax.set_yticklabels([it[0] for it in items], fontsize=9)
ax.invert_yaxis()
ax.set_xlim(-1, 1.3)
ax.axvline(0, color='k', lw=0.6)
ax.legend(fontsize=9, loc='lower left')
ax.set_title('(e) Correlation chain (right: % of trend explained)', fontweight='bold')
ax = fig.add_subplot(2, 3, 6)
ax.scatter(detr(wy['F6U']['ridge']), detr(rec_lat), s=18, c=YEARS, cmap='coolwarm')
ax.set_xlabel('F6U WNPSH ridge (detrended, °)')
ax.set_ylabel('recurvature latitude (detrended, °)')
ax.set_title(f'(f) r = {chain[("F6U", "rec")]["rd"]:+.2f} (detrended)', fontweight='bold')
plt.subplots_adjust(left=0.04, right=0.97, top=0.92, bottom=0.06, wspace=0.42, hspace=0.35)
fig.savefig(OUT + 'Review_track_mechanism.png', dpi=170)
print('saved', OUT + 'Review_track_mechanism.png')
