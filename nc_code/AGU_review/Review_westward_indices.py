#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[review] R1.1、R2.1、R3.2：WNPSH 西伸的多種指標（不依賴、或以不同方式處理 Tv 調整）(2026-12-05)

全部用 ERA5 月平均（1979–2024 年 6–11 月，276 個月）、相同演算法；年值為 6–11 月平均；趨勢為 OLS + 有效自由度。

A. 以門檻定義的區塊（主連通區塊，與 Cluster4 / calc_hourly_WNPSH 相同定義；範圍 100–180°E、0–50°N）
   1. Z500 ERA5，5880
   2. Z500 Tv 調整（P4u = 正文 4 階未加權），5880
   3. Z500 − Δ[Z500]_0–40N：扣掉 0–40°N、全經度（cosφ 加權）平均的距平（Wu & Wang 2015 / He et al. 2015 型）
      門檻 5880（= 氣候上的 5880 線），與 He = Z − [Z]_0–40N > 0
   4. Z500 − Δ[Z500]_20S–20N：扣掉熱帶平均的距平（相對高度）
   5. Z500 逐緯度緯向平均 eddy（之前 Review_eddy_GPH.py 的定義），門檻依面積對應
   6. Z850 ERA5、7. Z850 − Δ[Z850]_0–40N（850 hPa 受對流層增暖的厚度效應較小）
   8. 海平面氣壓（不受對流層增暖的厚度效應影響）
   9–11. 流函數（全球月平均 u、v 以球諧函數反演，1°；只由風場決定）：
      ψ500 − [ψ500]_0–40N、ψ850 − [ψ850]_0–40N、ψ850 逐緯度 eddy
   12. −ζ850（T42 截斷的相對渦度，反氣旋區；Yang & Sun 2003 型）
   門檻「依面積對應」：讓 1979–2024 氣候場的主區塊面積等於 ERA5 Z500 > 5880 氣候主區塊面積；另以 0.75、1.25 倍面積做敏感度。
   指標：主區塊面積、西緣、Eq. 7 型重心經度（(F−門檻)cosφ 加權）、北緣、脊線緯度（與 WNPSH_ridge_lat 相同演算法）。

B. 不需門檻的風場指標（1°）
   - 信風東風的西緣（= 季風槽東端）：850 hPa，5–15、10–20、15–25°N 平均 u，從 180°E 往西連續 u < 0 的最西經度
   - 脊線西端：850、500 hPa，各經度在 10–40°N 是否有「南側 u < 0 → 北側 u >= 0」的轉換；含 150°E 的連續段的最西經度

輸出：review_analyses/Review_westward_indices.txt、_summary.png、_maps.png、.npz（快取 cache_westward_indices.npz）
"""
import os

os.environ['OMP_NUM_THREADS'] = '1'
from multiprocessing import Pool  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import cartopy.crs as ccrs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import netCDF4 as nc  # noqa: E402
import numpy as np  # noqa: E402

import review_utils as ru  # noqa: E402

OUT = ru.OUT_DIR
CACHE = OUT + 'cache_westward_indices.npz'
PRE = '/Dellwork4/cwuchiu/Monthly/Monthly_1979-2024_pre.nc'      # 全年 1979–2024，z 含 850 hPa
SFC = '/Dellwork4/cwuchiu/Monthly/t1940-2024_sfc.nc'             # 全年 1940–2024，msl
UVF = '/Dellwork4/cwuchiu/Monthly_UV/Monthly_UV.nc'              # JJASON 1979–2025，u、v
NPROC = 16
YEARS, NY, NM = ru.YEARS, ru.NY, ru.NM
LATE = ru.is_late(YEARS)
LAT1 = np.arange(50, -1, -1.0)
LON1 = np.arange(100, 181, 1.0)
lines = []


def out(s=''):
    print(s, flush=True)
    lines.append(s)


class Grid:
    def __init__(self, lat, lon):
        self.lat, self.lon = lat, lon
        self.LON2, self.LAT2 = np.meshgrid(lon, lat)
        self.cos = np.cos(np.deg2rad(self.LAT2))
        self.area = ru.cell_area_km2(lat, lon)


G25, G1 = Grid(ru.LAT, ru.LON), Grid(LAT1, LON1)
JJASON = [(y, m) for y in YEARS for m in ru.MONTHS]


def band_mean(f2d, lat, lo, hi):
    sel = (lat >= lo - 1e-6) & (lat <= hi + 1e-6)
    w = np.cos(np.deg2rad(lat[sel]))
    return float(np.sum(f2d[sel].mean(axis=1) * w) / w.sum())


# ============================================================================= 1. 讀資料（快取）
def z850_worker(i):
    y, m = JJASON[i]
    with nc.Dataset(PRE) as d:
        d.set_auto_mask(False)
        plev = np.array(d.variables['pressure_level'][:])
        k = int(np.where(np.isclose(plev, 850))[0][0])
        z = np.asarray(d.variables['z'][(y - 1979) * 12 + m - 1, k, 160:441, :], dtype=np.float64) / ru.G0
    lat = np.linspace(50, -20, 281)
    return (z[:201, 400:721].astype(np.float32), band_mean(z, lat, 0, 40), band_mean(z, lat, -20, 20))


def slp_worker(i):
    y, m = JJASON[i]
    with nc.Dataset(SFC) as d:
        d.set_auto_mask(False)
        p = np.asarray(d.variables['msl'][(y - 1940) * 12 + m - 1, 160:361, 400:721], dtype=np.float64) / 100.0
    return p.astype(np.float32)


def wind_worker(i):
    from windspharm.standard import VectorWind
    res = {}
    lat = np.arange(90, -91, -1.0)
    band = (lat >= 0) & (lat <= 40)
    wts = np.cos(np.deg2rad(lat[band]))
    rows, cols = slice(40, 91), slice(100, 181)                  # 50→0°N、100→180°E
    with nc.Dataset(UVF) as d:
        d.set_auto_mask(False)
        plev = np.array(d.variables['pressure_level'][:])
        for lev in (850, 500):
            k = int(np.where(np.isclose(plev, lev))[0][0])
            u = np.asarray(d.variables['u'][i, k], dtype=np.float64)[::4, ::4]
            v = np.asarray(d.variables['v'][i, k], dtype=np.float64)[::4, ::4]
            w = VectorWind(u, v, gridtype='regular')
            psi = w.streamfunction()
            res[f'psi{lev}'] = psi[rows, cols]
            res[f'psiB{lev}'] = float(np.sum(psi[band].mean(1) * wts) / wts.sum())
            res[f'psiZ{lev}'] = psi[rows].mean(1)
            res[f'u{lev}'] = u[rows, cols]
            if lev == 850:
                res['vor850'] = w.vorticity(truncation=42)[rows, cols]
    return res


if os.path.exists(CACHE):
    C = dict(np.load(CACHE))
    print('loaded cache', CACHE, flush=True)
else:
    C = {}
    print('reading Z500 (0.25°, 50°N–20°S, global) ...', flush=True)
    z5, lat5, lon5 = ru.read_monthly_z_global(500, lat_n=50.0, lat_s=-20.0)
    jlat, jlon = ru.wnp_subset_index(lat5, lon5)
    C['Z500'] = z5[:, jlat][:, :, jlon]
    C['B500'] = np.array([band_mean(z5[t].astype(np.float64), lat5, 0, 40) for t in range(NM)])
    C['T500'] = np.array([band_mean(z5[t].astype(np.float64), lat5, -20, 20) for t in range(NM)])
    C['ZM500'] = np.stack([z5[t].astype(np.float64).mean(axis=1)[jlat] for t in range(NM)])   # (NM, 201)
    del z5
    with Pool(NPROC) as pool:
        print('reading Z850 ...', flush=True)
        r = pool.map(z850_worker, range(NM))
        C['Z850'] = np.stack([a[0] for a in r])
        C['B850'] = np.array([a[1] for a in r])
        C['T850'] = np.array([a[2] for a in r])
        print('reading SLP ...', flush=True)
        C['SLP'] = np.stack(pool.map(slp_worker, range(NM)))
        print('streamfunction / vorticity (windspharm, 1°) ...', flush=True)
        r = pool.map(wind_worker, range(NM))
    for k in r[0]:
        C[k] = np.stack([np.asarray(a[k]) for a in r])
    np.savez(CACHE, **C)
    print('saved cache', CACHE, flush=True)

OFF = ru.monthly_offsets()
off_y = ru.yearly_mean(OFF)


# ============================================================================= 2. 指標
def area_clim(Cf, thr, g):
    mm = ru.main_component(Cf, thr)
    return 0.0 if mm is None else float(g.area[mm].sum())


def match_thr(F, g, target):
    Cf = F.mean(axis=0)
    qs = np.quantile(Cf, np.linspace(0.02, 0.999, 800))
    ar = np.array([area_clim(Cf, q, g) for q in qs])
    i = int(np.argmin(np.abs(ar - target)))
    return float(qs[i]), ar[i]


def comp_stats(F, thr, g):
    keys = ['area', 'west', 'north', 'clon', 'clat']
    o = {k: np.full(len(F), np.nan) for k in keys}
    for t in range(len(F)):
        mm = ru.main_component(F[t], thr)
        if mm is None:
            o['area'][t] = 0.0
            continue
        w = (F[t][mm] - thr) * g.cos[mm]
        lo, la = g.LON2[mm], g.LAT2[mm]
        o['area'][t] = g.area[mm].sum()
        o['west'][t] = lo.min()
        o['north'][t] = la.max()
        o['clon'][t] = np.sum(lo * w) / np.sum(w)
        o['clat'][t] = np.sum(la * w) / np.sum(w)
    o['ridge'] = ru.ridge_lat_tracked(F, thr, lat1d=g.lat)
    return {k: ru.yearly_mean(v) for k, v in o.items()}


A_REF = area_clim(C['Z500'].mean(0).astype(np.float64), 5880.0, G25)
B5a = C['B500'] - C['B500'].mean()
T5a = C['T500'] - C['T500'].mean()
B8a = C['B850'] - C['B850'].mean()
Z5 = C['Z500'].astype(np.float64)
FIELDS = {     # 名稱: (場, 網格, 門檻設定, 類別)
    'Z500 ERA5': (Z5, G25, 5880.0, 'GPH'),
    'Z500 Tv-adjusted (P4u)': (Z5 - OFF[:, None, None], G25, 5880.0, 'GPH'),
    'Z500 − Δ[Z]0–40N (Wu&Wang-type), 5880': (Z5 - B5a[:, None, None], G25, 5880.0, 'eddy'),
    'Z500 − [Z]0–40N > 0 (He = 0)': (Z5 - B5a[:, None, None], G25, float(C['B500'].mean()), 'eddy'),
    'Z500 − Δ[Z]20S–20N, 5880': (Z5 - T5a[:, None, None], G25, 5880.0, 'eddy'),
    'Z500 zonal eddy (per latitude)': (Z5 - C['ZM500'][:, :, None], G25, 'area', 'eddy'),
    'Z850 ERA5': (C['Z850'].astype(np.float64), G25, 'area', 'GPH850'),
    'Z850 − Δ[Z850]0–40N': (C['Z850'].astype(np.float64) - B8a[:, None, None], G25, 'area', 'GPH850'),
    'SLP': (C['SLP'].astype(np.float64), G25, 'area', 'SLP'),
    'ψ500 − [ψ500]0–40N': (C['psi500'] - C['psiB500'][:, None, None], G1, 'area', 'wind'),
    'ψ850 − [ψ850]0–40N': (C['psi850'] - C['psiB850'][:, None, None], G1, 'area', 'wind'),
    'ψ850 zonal eddy (per latitude)': (C['psi850'] - C['psiZ850'][:, :, None], G1, 'area', 'wind'),
    '−ζ850 (T42, anticyclonic)': (-C['vor850'], G1, 'area', 'wind'),
}

RES, THR = {}, {}
for name, (F, g, thr, cat) in FIELDS.items():
    if thr == 'area':
        thr, a = match_thr(F, g, A_REF)
        for fac in (0.75, 1.25):
            t2, _ = match_thr(F, g, A_REF * fac)
            RES[(name, fac)] = comp_stats(F, t2, g)
    THR[name] = thr
    RES[(name, 1.0)] = comp_stats(F, thr, g)
    print('done', name, f'thr = {thr:.6g}', flush=True)


# 無門檻的風場指標
def trade_west(u, lat, lon, lo, hi):
    prof = u[(lat >= lo) & (lat <= hi)].mean(axis=0)
    if prof[-1] >= 0:
        return np.nan
    j = len(prof) - 1
    while j > 0 and prof[j - 1] < 0:
        j -= 1
    return lon[j]


def ridge_west(u, lat, lon, anchor=150.0):
    order = np.argsort(lat)                       # 0 → 50
    la, uu = lat[order], u[order]
    sel = (la >= 10) & (la <= 40)
    ex = np.zeros(len(lon), bool)
    for j in range(len(lon)):
        prof = uu[sel, j]
        ex[j] = np.any((prof[:-1] < 0) & (prof[1:] >= 0))
    ja = int(np.argmin(np.abs(lon - anchor)))
    if not ex[ja]:
        return np.nan
    j = ja
    while j > 0 and ex[j - 1]:
        j -= 1
    return lon[j]


WIND = {}
for lo, hi in ((5, 15), (10, 20), (15, 25)):
    WIND[f'850 trade-easterly west edge {lo}–{hi}°N'] = ru.yearly_mean(
        [trade_west(C['u850'][t], LAT1, LON1, lo, hi) for t in range(NM)])
for lev in (850, 500):
    WIND[f'{lev} ridge-line west end'] = ru.yearly_mean([ridge_west(C[f'u{lev}'][t], LAT1, LON1) for t in range(NM)])

# ============================================================================= 3. 統計
gd = np.load(OUT + 'Review_genesis_drivers.npz')
gen_lon, gen_lat = gd['gen_lon'], gd['gen_lat']


def tr(y):
    s, _, p, ci = ru.trend_eff(YEARS, y)
    return s * 10, ci * 10, p


def le(y):
    return np.nanmean(y[LATE]) - np.nanmean(y[~LATE])


ref_west = RES[('Z500 Tv-adjusted (P4u)', 1.0)]['west']
out('WNPSH western extension: alternative indices (ERA5 monthly means, JJASON 1979–2024; trends per decade, 95% CI, effective-d.o.f. p)')
out(f'reference area A_ref (ERA5 Z500 > 5880 climatological main component) = {A_REF / 1e6:.2f} ×10⁶ km²')
s, ci, p = tr(ru.yearly_mean(C['B500']))
out(f'background used by each method (yearly, gpm): [Z500]0–40N trend {s:+.2f} ± {ci:.2f}/dec (p={p:.2g}), late−early {le(ru.yearly_mean(C["B500"])):+.2f}; '
    f'[Z500]20S–20N {tr(ru.yearly_mean(C["T500"]))[0]:+.2f}/dec; P4u Tv offset late−early {le(off_y):+.2f}, trend {tr(off_y)[0]:+.2f}/dec')
out(f'[Z850]0–40N trend {tr(ru.yearly_mean(C["B850"]))[0]:+.2f}/dec; climatological [Z500]0–40N = {C["B500"].mean():.1f} gpm (He = 0 threshold)')
out('')
hdr = f'{"index":<44}{"threshold":>12}{"west edge":>24}{"L−E":>7}{"centroid lon":>22}{"north edge":>20}{"ridge lat":>20}{"area 10⁶km²":>22}{"r(west,P4u)":>12}{"r(west,genlon)":>15}'
out(hdr)
SUMMARY = []
for name in FIELDS:
    R = RES[(name, 1.0)]
    cells = []
    for k in ('west', 'clon', 'north', 'ridge', 'area'):
        y = R[k] / (1e6 if k == 'area' else 1)
        s, ci, p = tr(y)
        cells.append(f'{s:+.2f}±{ci:.2f} (p={p:.2f})')
    rw = ru.corr(R['west'], ref_west, detrend=True)[0]
    rg = ru.corr(R['west'], gen_lon, detrend=True)[0]
    out(f'{name:<44}{THR[name]:>12.5g}{cells[0]:>24}{le(R["west"]):>+7.2f}{cells[1]:>22}{cells[2]:>20}{cells[3]:>20}{cells[4]:>22}{rw:>12.2f}{rg:>15.2f}')
    SUMMARY.append((name, FIELDS[name][3]) + tuple(tr(R[k]) for k in ('west', 'ridge', 'clon')))
    if (name, 0.75) in RES:
        sens = ', '.join(f'{fac:.2f}×A: west {tr(RES[(name, fac)]["west"])[0]:+.2f} (p={tr(RES[(name, fac)]["west"])[2]:.2f}), '
                         f'ridge {tr(RES[(name, fac)]["ridge"])[0]:+.2f} (p={tr(RES[(name, fac)]["ridge"])[2]:.2f})'
                         for fac in (0.75, 1.25))
        out(f'{"":<44}{"sensitivity":>12}  {sens}')
out('')
out('Wind-based indices without a threshold (1°):')
for name, y in WIND.items():
    s, ci, p = tr(y)
    rg = ru.corr(y, gen_lon, detrend=True)[0]
    rw = ru.corr(y, ref_west, detrend=True)[0]
    out(f'  {name:<40} mean {np.nanmean(y):6.1f}°E  trend {s:+.2f} ± {ci:.2f} °/dec (p={p:.3f})  L−E {le(y):+.2f}°  '
        f'r(P4u west) {rw:+.2f}  r(genesis lon) {rg:+.2f}  (missing years {int(np.sum(~np.isfinite(y)))})')
    SUMMARY.append((name, 'wind-noTHR', (s, ci, p), (np.nan,) * 3, (np.nan,) * 3))

# ============================================================================= 4. 圖：趨勢總表
fig, axes = plt.subplots(1, 3, figsize=(21, 9), sharey=True)
names = [s[0] for s in SUMMARY]
yy = np.arange(len(names))[::-1]
catcol = {'GPH': 'dimgray', 'eddy': 'crimson', 'GPH850': 'darkgreen', 'SLP': 'darkblue', 'wind': 'royalblue',
          'wind-noTHR': 'navy'}            # 沿用正文圖的配色（Figure 2、4、7）
for ax, idx, ttl in zip(axes, (2, 3, 4), ('(a) Western edge (°/decade; negative = westward)',
                                         '(b) Ridge latitude (°/decade; positive = northward)',
                                         '(c) Centroid longitude (°/decade)')):
    for k, s in enumerate(SUMMARY):
        m, ci, p = s[idx]
        if not np.isfinite(m):
            continue
        ax.errorbar(m, yy[k], xerr=ci, fmt='o', color=catcol[s[1]], ms=7 if p < 0.05 else 5,
                    mfc=catcol[s[1]] if p < 0.05 else 'white', capsize=3)
    ax.axvline(0, color='k', lw=0.8)
    ax.set_title(ttl, fontweight='bold')
    ax.grid(ls=':', alpha=0.6)
axes[0].set_yticks(yy)
axes[0].set_yticklabels(names, fontsize=10)
fig.text(0.5, 0.01, 'filled marker: p < 0.05 (effective d.o.f.); colours: gray = 5880 (ERA5 / Tv), crimson = Z500 with background removed, '
         'green = 850 hPa, dark blue = SLP, blue = streamfunction / vorticity, navy = wind index without threshold', ha='center')
plt.tight_layout(rect=(0, 0.03, 1, 1))
plt.savefig(OUT + 'Review_westward_indices_summary.png', dpi=250, bbox_inches='tight')
plt.close()

# ============================================================================= 5. 圖：早期 vs 晚期
MAPS = ['Z500 ERA5', 'Z500 Tv-adjusted (P4u)', 'Z500 − Δ[Z]0–40N (Wu&Wang-type), 5880', 'Z500 − Δ[Z]20S–20N, 5880',
        'Z850 − Δ[Z850]0–40N', 'SLP', 'ψ500 − [ψ500]0–40N', 'ψ850 − [ψ850]0–40N', 'ψ850 zonal eddy (per latitude)']
fig, axes = plt.subplots(3, 3, figsize=(22, 15), subplot_kw={'projection': ccrs.PlateCarree()})
pc = ccrs.PlateCarree()
for ax, name in zip(axes.ravel(), MAPS):
    F, g, _, _ = FIELDS[name]
    Fy = ru.yearly_mean(F)
    E_, L_ = Fy[~LATE].mean(0), Fy[LATE].mean(0)
    d = L_ - E_
    v = np.nanpercentile(np.abs(d), 98)
    cf = ax.contourf(g.lon, g.lat, d, levels=np.linspace(-v, v, 13), cmap='RdBu_r', extend='both', transform=pc)
    ax.contour(g.lon, g.lat, E_, levels=[THR[name]], colors='#0072B2', linewidths=2.2, transform=pc)
    ax.contour(g.lon, g.lat, L_, levels=[THR[name]], colors='#D55E00', linewidths=2.2, transform=pc)
    ru.setup_map(ax, labelsize=10, coast_color='gray')
    cb = plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.07, shrink=0.85)
    cb.ax.tick_params(labelsize=8)
    s, ci, p = tr(RES[(name, 1.0)]['west'])
    ax.set_title(f'{name}\nthreshold {THR[name]:.4g}; west edge {s:+.2f}°/dec (p={p:.2f})', fontsize=11, fontweight='bold')
fig.suptitle('Late (2002–2024, orange) vs early (1979–2001, blue) mean contour at the index threshold; shading: late − early',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT + 'Review_westward_indices_maps.png', dpi=220, bbox_inches='tight')
plt.close()

np.savez(OUT + 'Review_westward_indices.npz', years=YEARS,
         **{f'{n}|{k}': RES[(n, 1.0)][k] for n in FIELDS for k in RES[(n, 1.0)]},
         **{f'WIND|{n}': y for n, y in WIND.items()}, thresholds=np.array([THR[n] for n in FIELDS]),
         names=np.array(list(FIELDS)))
with open(OUT + 'Review_westward_indices.txt', 'w') as fh:
    fh.write('\n'.join(lines) + '\n')
print('saved', OUT + 'Review_westward_indices_summary.png', OUT + 'Review_westward_indices_maps.png')
