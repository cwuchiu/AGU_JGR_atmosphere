#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[revision 第三版] 主要版本（1979 起、6 階，adj1979bic）的補充實驗 (2026-12-07)
[第四版] 選階準則改為月資料的 AIC、只測試 1–8 階（6 階不變）；第 1 節加列 AIC 選到的階數隨測試上限的變化

所有 WNPSH 定義都寫成「Z500 − c(t) >= 門檻」（c 每個月一個值、空間均勻），用逐時 Z500（Tvbar_hourly.nc，z/9.8）
重算指標（逐時 → 月平均 → 6–11 月平均）。計算方式與 Revision_offset_sensitivity.py 相同（直接呼叫它的函式）。

  1. 階數為什麼不宜太高（1979–2024、面積加權的區域平均 Tv 距平，1–25 階）：
       AIC、BIC、留一年交叉驗證、留五年區塊交叉驗證、端點穩定度（只用 1979–2022 重新擬合後曲線改變多少）、
       擬合曲線吸收多少年際變化（去趨勢後的年值標準差、佔 Tv 年際變異的比例、與 Niño3.4 的相關）
  2. 論文版本的西伸訊號來自哪個設定：2004 起的調整，
       階數（1–8）× 基準（fit[0] = 擬合曲線第一個值 / obs = 2004 年 6–11 月觀測平均），面積加權；
       另有不加權的 4、5 階。論文 = 4 階、不加權、fit[0]；adj2004 = 5 階、加權、obs。
       三個因子（階數 4→5、加權、基準）對趨勢差異的貢獻以 Shapley 分解計算（8 種組合都實際計算）
  3. eddy 背景的平均範圍：去季節循環的 [Z500] 區域平均（基準 = 1979 年 6–11 月，不平滑），
       不同緯度帶（全緯圈）與經度範圍；門檻 5880
  4. eddy 的 He 門檻：Z − [Z]0–40°N >= He0（月平均背景，含季節循環），He0 = −10 … 40 gpm
       （0：He et al. 2015；8：Wu & Wang 2015 用來代表 5870 gpm 的等值線；18.7：平均而言等於 5880 gpm）
  5. eddy 背景的年際起伏與各定義 WNPSH 面積的關係（去趨勢年值）
  (2026-12-09) one background value per year = Jun–Nov mean (computed only, not in the text output):
       He_<h>_yr   Z − [Z]0–40°N(year) ≥ h
       yrHe_<reg>  Z − ([Z]reg(year) − its mean) ≥ mean [Z]0–40°N (He = 0 level)
       yr80_<reg>  Z − ([Z]reg(year) − [Z]reg(1979)) ≥ 5880
  (2026-12-11) added He_8_jja: Jun–Aug mean of each year, ≥ 8 gpm (Wu & Wang 2015)

用法：REV_NPROC=16 taskset -c 0-15 python Revision_main_checks.py [--recompute] [--compute-only]
      已在 Revision_offset_sensitivity.npz 或本程式快取中的 c(t)（數值與門檻相同）直接沿用
輸出：compare/Revision_main_checks.txt、.npz；compare/cache_main_checks_bands.npz（各範圍的 [Z500] 月平均）
"""
import os
import sys
import itertools
import math

os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np  # noqa: E402
import netCDF4 as nc  # noqa: E402
from numpy.polynomial import legendre as leg  # noqa: E402
from multiprocessing import Pool  # noqa: E402

sys.path.insert(0, '/Dellwork4/cwuchiu/AGU_revision/review')
import review_base as ru  # noqa: E402
import compare_configs as cc  # noqa: E402
import revision_config as rc  # noqa: E402
import Revision_offset_sensitivity as ros  # noqa: E402

N_WORKERS = min(int(os.environ.get('REV_NPROC', '16')), 32)
OUT = cc.OUT
NPZ = OUT + 'Revision_main_checks.npz'
TXT = OUT + 'Revision_main_checks.txt'
BANDS_NPZ = OUT + 'cache_main_checks_bands.npz'
GD_CACHE = '/Dellwork4/cwuchiu/AGU_review/review_analyses/cache_genesis_drivers.npz'
METRICS = ros.METRICS
YEARS, NM, NY = ru.YEARS, ru.NM, ru.NY
ORD04 = list(range(1, 9))
HE0 = [-10.0, -5.0, 0.0, 5.0, 8.0, 10.0, 15.0, 18.7, 25.0, 30.0, 40.0]
# 名稱、南界、北界、西界、東界（東界 > 360 表示跨過 0°；exWNP = 0–40°N 扣掉 100–180°E）
BANDS = [('0-40N', 0, 40, 0, 360, '0–40°N, full circle (He et al. 2015; Wu & Wang 2015)'),
         ('15-30N', 15, 30, 0, 360, '15–30°N, full circle (alternative band in Wu & Wang 2015)'),
         ('10-40N', 10, 40, 0, 360, '10–40°N, full circle'),
         ('0-50N', 0, 50, 0, 360, '0–50°N, full circle'),
         ('20S-20N', -20, 20, 0, 360, '20°S–20°N, full circle (tropics)'),
         ('30S-30N', -30, 30, 0, 360, '30°S–30°N, full circle'),
         ('0-90N', 0, 90, 0, 360, 'Northern Hemisphere'),
         ('90S-90N', -90, 90, 0, 360, 'global mean'),
         ('0-40N_100E-180', 0, 40, 100, 180, '0–40°N, 100°E–180° (WNP sector)'),
         ('0-40N_120E-120W', 0, 40, 120, 240, '0–40°N, 120°E–120°W (Pacific sector)'),
         ('0-40N_exWNP', 0, 40, 180, 460, '0–40°N, full circle without 100°E–180°')]


# ----------------------------------------------------------------------------- 各範圍的 [Z500] 月平均
def _band_worker(idx):
    y, m = int(YEARS[0] + idx // 6), int(6 + idx % 6)
    with nc.Dataset(ru.Z_JJAS_FILE if m <= 9 else ru.Z_ON_FILE) as d:
        d.set_auto_mask(False)
        lat = np.array(d.variables['latitude'][:], float)
        lon = np.array(d.variables['longitude'][:], float)
        plev = np.array(d.variables['pressure_level'][:])
        tv = d.variables['valid_time']
        it = [i for i, t in enumerate(nc.num2date(tv[:], tv.units)) if t.year == y and t.month == m]
        assert len(it) == 1, (y, m, it)
        k = int(np.where(np.isclose(plev, 500))[0][0])
        z = np.asarray(d.variables['z'][it[0], k], dtype=np.float64) / ru.G0
    res = np.full(len(BANDS), np.nan)
    for j, (_, s, n, w, e, _) in enumerate(BANDS):
        jl = (lat >= s - 1e-6) & (lat <= n + 1e-6)
        if e > 360:
            jx = (lon >= w - 1e-6) | (lon < (e - 360) - 1e-6)
        elif w == 0 and e == 360:
            jx = np.ones(len(lon), bool)
        else:
            jx = (lon >= w - 1e-6) & (lon <= e + 1e-6)
        wgt = np.cos(np.deg2rad(lat[jl]))
        res[j] = float(np.sum(z[jl][:, jx].mean(axis=1) * wgt) / wgt.sum())
    return idx, res


def band_means():
    names = [b[0] for b in BANDS]
    if os.path.exists(BANDS_NPZ) and '--rebuild-bands' not in sys.argv:
        with np.load(BANDS_NPZ) as z:
            if [str(s) for s in z['names']] == names:
                return z['B']
    print('monthly [Z500] means over the averaging regions ...', flush=True)
    B = np.full((NM, len(BANDS)), np.nan)
    with Pool(min(N_WORKERS, 12)) as pool:
        for idx, res in pool.imap_unordered(_band_worker, range(NM), chunksize=2):
            B[idx] = res
    assert np.isfinite(B).all()
    np.savez(BANDS_NPZ, names=np.array(names), B=B,
             note='monthly-mean Z500 (z/9.8, gpm) averaged with cos(lat) weights over each region; 276 Jun-Nov months')
    return B


# ----------------------------------------------------------------------------- 2004 起的調整量
_AN04 = {}


def an2004(weighted):
    if weighted not in _AN04:
        _AN04[weighted] = ros.tv_anomaly(2004, weight=None if weighted else np.ones_like(ru.COSLAT2D))
    return _AN04[weighted]


def off2004(deg, weighted, ref):
    an = an2004(weighted)
    fit = ros.legfit(an, deg)
    r0 = fit[0] if ref == 'fit0' else an[:6].mean()
    off = np.zeros(NM)
    off[rc.month_index(2004, 6):] = rc.COEF_HYPSO * (fit - r0)
    return off


def name04(deg, weighted, ref):
    return f"04_d{deg}_{'w' if weighted else 'unw'}_{ref}"


def build_series(BM):
    S = {}

    def add(name, off, thr=rc.THRESHOLD, fam='', lab=None):
        S[name] = dict(off=np.asarray(off, float), thr=float(thr), fam=fam, lab=lab or name)

    add('ERA5', np.zeros(NM), fam='base', lab='ERA5 (no adjustment)')
    an79 = ros.tv_anomaly(1979)
    add('Tv79_deg6', ros.offset_from(an79, 1979, 6, rc.COEF_HYPSO), fam='base',
        lab='Tv, 1979–2024 fit, deg 6 (AIC 1–8), area-weighted, ref Jun–Nov 1979 (= adj1979bic)')
    for deg in ORD04:
        for ref in ('fit0', 'obs'):
            add(name04(deg, True, ref), off2004(deg, True, ref), fam='start2004',
                lab=f"Tv, 2004–2024 fit, deg {deg}, area-weighted, ref = {'fit[0]' if ref == 'fit0' else 'obs Jun–Nov 2004'}")
    for deg in (4, 5):
        for ref in ('fit0', 'obs'):
            add(name04(deg, False, ref), off2004(deg, False, ref), fam='start2004',
                lab=f"Tv, 2004–2024 fit, deg {deg}, unweighted, ref = {'fit[0]' if ref == 'fit0' else 'obs Jun–Nov 2004'}")
    for j, b in enumerate(BANDS):
        add('ds_' + b[0], ros.ref79(ros.deseason(BM[:, j])), fam='band',
            lab=f'[Z500] anomaly, {b[5]}, ref Jun–Nov 1979')
    B = BM[:, 0]
    bbar = float(B.mean())
    for h in HE0:
        add(f'He_{h:g}', B - bbar, thr=bbar + h, fam='He', lab=f'Z − [Z]0–40°N ≥ {h:g} gpm')
    for h in HE0:                                                       # one background value per year
        add(f'He_{h:g}_yr', np.repeat(ru.yearly_mean(B), 6) - bbar, thr=bbar + h, fam='He_yr',
            lab=f'Z − [Z]0–40°N (Jun–Nov mean of each year) ≥ {h:g} gpm')
    add('He_0_jja', np.repeat(B.reshape(-1, 6)[:, :3].mean(axis=1), 6) - bbar, thr=bbar, fam='He_jja',   # Jun–Aug mean of each year
        lab='Z − [Z]0–40°N (Jun–Aug mean of each year) ≥ 0 gpm')
    add('He_8_jja', np.repeat(B.reshape(-1, 6)[:, :3].mean(axis=1), 6) - bbar, thr=bbar + 8.0, fam='He_jja',
        lab='Z − [Z]0–40°N (Jun–Aug mean of each year) ≥ 8 gpm')
    for j, b in enumerate(BANDS):
        yb = np.repeat(ru.yearly_mean(BM[:, j]), 6)
        add('yrHe_' + b[0], yb - BM[:, j].mean(), thr=bbar, fam='band_yrHe',
            lab=f'[Z500] Jun–Nov mean, {b[5]}, minus its 1979–2024 mean; threshold = mean [Z500] 0–40°N (He = 0 level)')
        add('yr80_' + b[0], yb - yb[0], fam='band_yr80', lab=f'[Z500] Jun–Nov mean, {b[5]}, ref Jun–Nov 1979; threshold 5880')
    return S, dict(an79=an79, bbar=bbar)


def tr(y, y1=2024):
    return ros.tr(y, y1)


def fmt(t, nd=2):
    s, ci, p = t
    return f'{s:+.{nd}f}±{ci:.{nd}f}{"*" if p < 0.05 else " "}'


if __name__ == '__main__':
    BM = band_means()
    SER, X = build_series(BM)
    NAMES = list(SER)
    OFFS = {n: SER[n]['off'] for n in NAMES}
    THRS = {n: SER[n]['thr'] for n in NAMES}
    M = np.full((NM, len(NAMES), len(METRICS)), np.nan)
    have = np.zeros(len(NAMES), bool)
    if '--recompute' not in sys.argv:
        for path in (NPZ, ros.NPZ):
            if not os.path.exists(path):
                continue
            with np.load(path) as z:
                if [str(s) for s in z['metrics']] != METRICS:
                    continue
                zoff, zthr, zmon = z['off'], z['thr'], z['monthly']
                for i, n in enumerate(NAMES):
                    if have[i]:
                        continue
                    for j in range(len(zthr)):
                        if abs(float(zthr[j]) - THRS[n]) < 1e-6 and np.allclose(zoff[j], OFFS[n], atol=1e-4, equal_nan=True):
                            M[:, i] = zmon[:, j]
                            have[i] = True
                            break
    TODO = [n for n, h in zip(NAMES, have) if not h]
    print(f'{len(NAMES)} offset series; {int(have.sum())} from caches, {len(TODO)} to compute; {N_WORKERS} processes',
          flush=True)
    if TODO:
        ros.TODO, ros.OFFS, ros.THRS, ros.CHECK_I = TODO, OFFS, THRS, 0
        with Pool(N_WORKERS) as pool:
            for k, (idx, res) in enumerate(pool.imap_unordered(ros.month_worker, range(NM), chunksize=1)):
                for i, n in enumerate(TODO):
                    M[idx, NAMES.index(n), :len(ros.HOURLY_METRICS)] = res[i]
                if (k + 1) % 23 == 0:
                    print(f'hourly indices: {k + 1}/{NM} months', flush=True)
        rm = np.load(ros.ROWMAX).astype(np.float64) * ru.HGT_SCALE
        for n in TODO:
            M[:, NAMES.index(n), METRICS.index('north')] = ros.north_monthly(rm, OFFS[n], THRS[n])
        del rm
        np.savez(NPZ, names=np.array(NAMES), fam=np.array([SER[n]['fam'] for n in NAMES]),
                 lab=np.array([SER[n]['lab'] for n in NAMES]), off=np.stack([OFFS[n] for n in NAMES]),
                 thr=np.array([THRS[n] for n in NAMES]), metrics=np.array(METRICS), monthly=M, years=YEARS,
                 bands=np.array([b[0] for b in BANDS]), band_means=BM,
                 note='monthly (276 Jun-Nov months 1979-2024, series, metric): monthly means of hourly indices; '
                      'WNPSH = Z500 (z/9.8) - off >= thr; areas in km2; north = northernmost cell of all cells')
        print('saved', NPZ, flush=True)
    if '--compute-only' in sys.argv:
        raise SystemExit

    lines = []

    def out(s=''):
        print(s, flush=True)
        lines.append(s)

    Y = ru.yearly_mean(M)
    for k in ('area_all', 'area_main'):
        Y[:, :, METRICS.index(k)] *= 1e-6
    OY = {n: ru.yearly_mean(OFFS[n]) for n in NAMES}
    T = {n: {k: tr(Y[:, NAMES.index(n), METRICS.index(k)]) for k in METRICS} for n in NAMES}
    MEAN = {n: {k: float(np.nanmean(Y[:, NAMES.index(n), METRICS.index(k)])) for k in METRICS} for n in NAMES}
    OT = {n: tr(OY[n]) for n in NAMES}
    COLS = [('area_all', 'SHAI'), ('area_main', 'main area'), ('west', 'west edge'), ('cen_lon', 'centroid lon'),
            ('lon_all', 'plain-mean lon'), ('north', 'north edge'), ('ridge', 'GPH ridge'), ('cen_lat', 'centroid lat')]
    HDR = f"{'c trend':>9}" + ''.join(f'{lab:>16}' for _, lab in COLS)

    def row(n):
        return f'{OT[n][0]:>+9.2f}' + ''.join(f'{fmt(T[n][k]):>16}' for k, _ in COLS)

    out('=' * 170)
    out(f'Additional experiments for the main version (1979 start, 6th order = minimum AIC within orders 1–{rc.MAX_DEGREE}; '
        'case adj1979bic). WNPSH = Z500 (z/9.8, hourly) − c(t) ≥ '
        'threshold; trends per decade over Jun–Nov 1979–2024 ± 95% CI, * p_eff < 0.05; areas in 10^6 km2; c trend in gpm per decade')
    out('=' * 170)

    # ------------------------------------------------------------------ 1. 階數
    an = X['an79']
    n = len(an)
    xx = np.linspace(-1.0, 1.0, n)
    with np.load(GD_CACHE) as z:
        nino = ru.yearly_mean(np.asarray(z['nino'], float))
    tt = YEARS - YEARS.mean()

    def detr(v):
        return v - np.polyval(np.polyfit(tt, v, 1), tt)

    tvy_d = detr(ru.yearly_mean(an)) * rc.COEF_HYPSO
    nino_d = detr(nino)
    an22 = ros.tv_anomaly(1979, end=2022)
    out('')
    out('1. Polynomial order of the 1979–2024 fit (area-weighted domain-mean Tv anomaly, 276 months). ΔAIC, ΔBIC relative to '
        'their minima; CV = cross-validated RMSE in gpm (20.3 × K): one year left out at a time, and blocks of five years; '
        'end = change of the fitted curve when 2023–2024 are not used in the fit (max |Δ| over 1979–2022 and Δ of the 2022 '
        'mean, gpm); interannual = std of the detrended yearly fit (gpm), its share of the detrended yearly variance of '
        '20.3 × Tv, and r with detrended Jun–Nov Niño3.4; period = 2 × 46 / order (shortest resolved period, years)')
    rows1 = []
    for deg in range(1, 26):
        fit = ros.legfit(an, deg)
        sse = np.sum((an - fit) ** 2)
        aic = n * np.log(sse / n) + 2 * (deg + 1)
        bic = n * np.log(sse / n) + (deg + 1) * np.log(n)
        cv = []
        for blk in (1, 5):
            e2 = 0.0
            for y0 in range(0, NY, blk):
                mk = np.ones(n, bool)
                mk[y0 * 6:min(y0 + blk, NY) * 6] = False
                c_ = leg.legfit(xx[mk], an[mk], deg)
                e2 += np.sum((an[~mk] - leg.legval(xx[~mk], c_)) ** 2)
            cv.append(np.sqrt(e2 / n) * rc.COEF_HYPSO)
        d22 = (ros.legfit(an22, deg) - fit[:len(an22)]) * rc.COEF_HYPSO
        fy = detr(ru.yearly_mean(fit)) * rc.COEF_HYPSO
        frac = 1 - np.sum((tvy_d - fy) ** 2) / np.sum(tvy_d ** 2)
        rows1.append((deg, aic, bic, cv[0], cv[1], np.max(np.abs(d22)), d22[-6:].mean(), fy.std(ddof=1), frac,
                      np.corrcoef(fy, nino_d)[0, 1] if fy.std() > 1e-9 else np.nan, 2 * 46 / deg))
    rows1 = np.array(rows1)
    out(f"   {'order':>5}{'ΔAIC':>8}{'ΔBIC':>8}{'CV 1-yr':>9}{'CV 5-yr':>9}{'end max':>9}{'end 2022':>10}{'interann':>10}"
        f"{'share':>7}{'r Niño':>8}{'period':>8}")
    for r_ in rows1:
        out(f'   {int(r_[0]):>5}{r_[1] - rows1[:, 1].min():>8.1f}{r_[2] - rows1[:, 2].min():>8.1f}{r_[3]:>9.3f}{r_[4]:>9.3f}'
            f'{r_[5]:>9.2f}{r_[6]:>+10.2f}{r_[7]:>10.2f}{r_[8]:>7.2f}{r_[9]:>+8.2f}{r_[10]:>8.1f}')
    out(f'   minima: AIC order {int(rows1[np.argmin(rows1[:, 1]), 0])}, BIC order {int(rows1[np.argmin(rows1[:, 2]), 0])}, '
        f'CV (1-yr) order {int(rows1[np.argmin(rows1[:, 3]), 0])}, CV (5-yr blocks) order {int(rows1[np.argmin(rows1[:, 4]), 0])}; '
        f'orders with ΔBIC < 2: {[int(r_[0]) for r_ in rows1 if r_[2] - rows1[:, 2].min() < 2]}; '
        f'ΔAIC < 2: {[int(r_[0]) for r_ in rows1 if r_[1] - rows1[:, 1].min() < 2]}')
    out(f'   detrended yearly 20.3 × Tv: std {tvy_d.std(ddof=1):.2f} gpm, r with detrended Niño3.4 {np.corrcoef(tvy_d, nino_d)[0, 1]:+.2f}; '
        f'penalty per parameter: AIC 2, BIC ln(276) = {np.log(n):.2f}')
    for st in (1992, 2004):
        a_ = ros.tv_anomaly(st)
        out(f'   {st}–2024 fit ({len(a_)} months): AIC order {ros.best_orders(a_)[0]}, BIC order {ros.best_orders(a_)[1]}')

    def aic_curve(a_):
        m_ = len(a_)
        return np.array([m_ * np.log(np.sum((a_ - ros.legfit(a_, d_)) ** 2) / m_) + 2 * (d_ + 1) for d_ in range(1, 26)])

    def cap_text(a_):
        """AIC 最小的階數隨測試上限 K（只測 1–K 階）的變化，寫成「K 的範圍: 階數」"""
        best_ = [int(np.argmin(aic_curve(a_)[:k_])) + 1 for k_ in range(1, 26)]
        seg, s0 = [], 1
        for k_ in range(2, 27):
            if k_ == 26 or best_[k_ - 1] != best_[s0 - 1]:
                seg.append(f'{s0}–{k_ - 1}: {best_[s0 - 1]}' if k_ - 1 > s0 else f'{s0}: {best_[s0 - 1]}')
                s0 = k_
        return '; '.join(seg), best_

    out(f'   order selection used by the revision code: minimum monthly AIC within orders 1–{rc.MAX_DEGREE}. '
        'Order selected by AIC as a function of the highest order tested K (only orders 1–K tested; "K: order"):')
    for st in (1979, 1992, 2004):
        a_ = an if st == 1979 else ros.tv_anomaly(st)
        txt_, best_ = cap_text(a_)
        c_ = aic_curve(a_)
        k8 = best_[rc.MAX_DEGREE - 1]
        out(f'      {st}–2024 fit: {txt_}   → K = {rc.MAX_DEGREE}: order {k8}; '
            f'ΔAIC relative to order {k8} for orders 1–12: ' + ', '.join(f'{c_[d_ - 1] - c_[k8 - 1]:+.1f}' for d_ in range(1, 13)))

    # ------------------------------------------------------------------ 2. 2004 起：階數 × 基準 × 加權
    OFF0 = cc.build()[0]
    out('')
    out('2. Adjustment starting in 2004: order × reference × weighting. Paper setting = order 4, unweighted, ref = fit[0]; '
        'adj2004 = order 5, area-weighted, ref = observed Jun–Nov 2004 mean')
    out(f"   check: 04_d4_unw_fit0 vs paper offsets max |diff| = {np.max(np.abs(OFFS[name04(4, False, 'fit0')] - OFF0['paper'])):.2e} gpm; "
        f"04_d5_w_obs vs adj2004 = {np.max(np.abs(OFFS[name04(5, True, 'obs')] - OFF0['adj2004'])):.2e} gpm")
    aw, au = an2004(True), an2004(False)
    out(f'   observed Jun–Nov 2004 mean Tv anomaly: weighted {aw[:6].mean():+.4f} K, unweighted {au[:6].mean():+.4f} K; '
        f'AIC / BIC orders of the 2004–2024 fit: weighted {ros.best_orders(aw)}, unweighted {ros.best_orders(au)}')
    out(f"   {'series':<18}{'fit[0]−obs04':>13}{'c 2024−2004':>13}{'mean c 02–24':>13}" + HDR)
    for weighted, degs in ((True, ORD04), (False, (4, 5))):
        a_ = an2004(weighted)
        for deg in degs:
            f0 = (ros.legfit(a_, deg)[0] - a_[:6].mean()) * rc.COEF_HYPSO
            for ref in ('fit0', 'obs'):
                nm = name04(deg, weighted, ref)
                o = OFFS[nm]
                out(f'   {nm:<18}{f0:>+13.2f}{o[-6:].mean() - o[rc.month_index(2004, 6):rc.month_index(2004, 6) + 6].mean():>+13.2f}'
                    f'{o[rc.month_index(2002, 6):].mean():>+13.2f}' + row(nm))
    out('   (fit[0] − obs04: first fitted value minus the observed Jun–Nov 2004 mean, in gpm: with ref = fit[0] the whole '
        'offset curve is shifted by minus this amount relative to ref = obs)')
    FACT = [('order 4→5', 0), ('unweighted→weighted', 1), ('ref fit[0]→obs', 2)]

    def combo(bits):
        return name04(5 if bits[0] else 4, bool(bits[1]), 'obs' if bits[2] else 'fit0')

    out('   Shapley decomposition of (adj2004 − paper) over the three factors (all 8 combinations computed):')
    out(f"   {'quantity':<18}{'paper':>10}{'adj2004':>10}{'difference':>12}" + ''.join(f'{f:>22}' for f, _ in FACT))
    for k, lab in [('c', 'c trend')] + COLS[:6]:
        def v(bits):
            nm = combo(bits)
            return OT[nm][0] if k == 'c' else T[nm][k][0]
        phi = np.zeros(3)
        for i in range(3):
            others = [j for j in range(3) if j != i]
            for rsz in range(3):
                for Sset in itertools.combinations(others, rsz):
                    b0 = [1 if j in Sset else 0 for j in range(3)]
                    b1 = list(b0)
                    b1[i] = 1
                    phi[i] += math.factorial(rsz) * math.factorial(3 - rsz - 1) / math.factorial(3) * (v(b1) - v(b0))
        tot = v([1, 1, 1]) - v([0, 0, 0])
        out(f'   {lab:<18}{v([0, 0, 0]):>+10.3f}{v([1, 1, 1]):>+10.3f}{tot:>+12.3f}'
            + ''.join(f'{p_:>+14.3f} ({100 * p_ / tot:>3.0f}%)' if abs(tot) > 1e-9 else f'{p_:>+22.3f}' for p_ in phi))
    out('   single-factor changes from the paper setting (order 4, unweighted, fit[0]) and from adj2004 backwards:')
    for lab, a_, b_ in (('paper → order 5 only', [0, 0, 0], [1, 0, 0]), ('paper → weighted only', [0, 0, 0], [0, 1, 0]),
                        ('paper → ref obs only', [0, 0, 0], [0, 0, 1]), ('adj2004 → order 4 only', [1, 1, 1], [0, 1, 1]),
                        ('adj2004 → ref fit[0] only', [1, 1, 1], [1, 1, 0])):
        nb = combo(b_)
        out(f'   {lab:<28}{nb:<18}' + row(nb))

    # ------------------------------------------------------------------ 3. eddy 背景的平均範圍
    out('')
    out('3. Averaging region of the eddy background: c(t) = deseasonalized [Z500] mean over the region, ref Jun–Nov 1979, '
        'unsmoothed; threshold 5880. Background trend ± CI (gpm per decade); detrended yearly std (gpm)')
    out(f"   {'region':<20}{'background trend':>18}{'std':>7}" + HDR[9:] + '   description')
    for j, b in enumerate(BANDS):
        nm = 'ds_' + b[0]
        yb = ru.yearly_mean(BM[:, j])
        out(f'   {b[0]:<20}{fmt(tr(yb)):>18}{detr(yb).std(ddof=1):>7.2f}' + row(nm)[9:] + f'   {b[5]}')
    out('   for reference:')
    for nm in ('ERA5', 'Tv79_deg6'):
        out(f'   {nm:<20}{"":>18}{"":>7}' + row(nm)[9:] + f"   {SER[nm]['lab']}")
    xs = np.array([OT['ds_' + b[0]][0] for b in BANDS])
    for k, lab in (('area_all', 'SHAI'), ('west', 'west edge')):
        ys = np.array([T['ds_' + b[0]][k][0] for b in BANDS])
        sl, ic = np.polyfit(xs, ys, 1)
        out(f'   across the {len(BANDS)} regions: {lab} trend = {ic:+.3f} {sl:+.3f} × (c trend), r = {np.corrcoef(xs, ys)[0, 1]:+.3f}; '
            f'zero trend at c trend = {-ic / sl:.2f} gpm per decade')

    # ------------------------------------------------------------------ 4. He 門檻
    out('')
    out(f"4. Eddy threshold: WNPSH = Z − [Z]0–40°N ≥ He0 (monthly zonal-mean background with its seasonal cycle; "
        f"mean background {X['bbar']:.1f} gpm, so He0 = {5880 - X['bbar']:.1f} is 5880 gpm on average)")
    out(f"   {'He0':>6}{'mean SHAI':>11}{'mean west':>11}{'mean cen lon':>13}{'mean north':>12}{'mean ridge':>12}   " + HDR[9:])
    for h in HE0:
        nm = f'He_{h:g}'
        mn = MEAN[nm]
        out(f"   {h:>6g}{mn['area_all']:>11.2f}{mn['west']:>11.2f}{mn['cen_lon']:>13.2f}{mn['north']:>12.2f}{mn['ridge']:>12.2f}   "
            + row(nm)[9:])
    out('   months (of 276) without any cell above the threshold: '
        + ', '.join(f"He0={h:g}: {int(np.sum(~np.isfinite(M[:, NAMES.index(f'He_{h:g}'), METRICS.index('west')])))}" for h in HE0))
    mon = np.tile(np.arange(6), NY)
    out('   mean SHAI by calendar month (10^6 km2), Jun … Nov:')
    for nm in ('He_0', 'He_8', 'He_18.7', 'ds_0-40N', 'Tv79_deg6', 'ERA5'):
        a_ = M[:, NAMES.index(nm), METRICS.index('area_all')] * 1e-6
        out(f'   {nm:<12}' + ''.join(f'{np.nanmean(a_[mon == m]):>8.2f}' for m in range(6))
            + f'   max/min = {max(np.nanmean(a_[mon == m]) for m in range(6)) / max(min(np.nanmean(a_[mon == m]) for m in range(6)), 1e-9):.1f}')
    out('   climatological monthly [Z500] 0–40°N (gpm), Jun … Nov: '
        + ''.join(f'{BM[mon == m, 0].mean():>9.1f}' for m in range(6))
        + f'   range {max(BM[mon == m, 0].mean() for m in range(6)) - min(BM[mon == m, 0].mean() for m in range(6)):.1f}')

    # ------------------------------------------------------------------ 5. 背景的年際起伏
    out('')
    out('5. Year-to-year variability (detrended Jun–Nov means). c = amount subtracted; r with the detrended [Z500] 0–40°N '
        'background, with detrended Niño3.4, and with the WNPSHI (850-hPa shear vorticity index, independent of any threshold)')
    B_d = detr(ru.yearly_mean(BM[:, 0]))
    sv = None
    for c_ in (cc.MAIN, 'adj1979', 'adj2004'):
        p_ = cc.REV + c_ + '/Figure2_series.npz'
        if os.path.exists(p_):
            with np.load(p_) as z:
                sv = np.asarray(z['sv_y'], float)
            break
    out(f'   detrended yearly [Z500] 0–40°N: std {B_d.std(ddof=1):.2f} gpm; r with Niño3.4 (Jun–Nov) {np.corrcoef(B_d, nino_d)[0, 1]:+.2f}; '
        f'r with detrended 20.3 × Tv (WNP domain) {np.corrcoef(B_d, tvy_d)[0, 1]:+.2f}'
        + (f'; r with WNPSHI {np.corrcoef(B_d, detr(sv))[0, 1]:+.2f}' if sv is not None else ''))
    out(f"   {'definition':<18}{'std c':>8}{'std SHAI':>10}{'std west':>10}{'r(SHAI, B)':>12}{'r(SHAI, Niño)':>15}"
        + (f"{'r(SHAI, WNPSHI)':>17}{'r(west, WNPSHI)':>17}" if sv is not None else '') + f"{'r(SHAI, ERA5 SHAI)':>20}")
    e5 = detr(Y[:, NAMES.index('ERA5'), METRICS.index('area_all')])
    for nm in ('ERA5', 'Tv79_deg6', name04(5, True, 'obs'), 'ds_0-40N', 'He_18.7', 'He_8', 'He_0', 'ds_20S-20N',
               'ds_0-40N_100E-180', 'ds_0-40N_exWNP'):
        sh = detr(Y[:, NAMES.index(nm), METRICS.index('area_all')])
        we = Y[:, NAMES.index(nm), METRICS.index('west')]
        ok = np.isfinite(we)
        wd = np.full(NY, np.nan)
        wd[ok] = we[ok] - np.polyval(np.polyfit(tt[ok], we[ok], 1), tt[ok])
        s_ = f'   {nm:<18}{detr(OY[nm]).std(ddof=1):>8.2f}{sh.std(ddof=1):>10.3f}{np.nanstd(wd, ddof=1):>10.2f}'
        s_ += f'{np.corrcoef(sh, B_d)[0, 1]:>+12.2f}{np.corrcoef(sh, nino_d)[0, 1]:>+15.2f}'
        if sv is not None:
            s_ += f'{np.corrcoef(sh, detr(sv))[0, 1]:>+17.2f}{np.corrcoef(wd[ok], detr(sv)[ok])[0, 1]:>+17.2f}'
        out(s_ + f'{np.corrcoef(sh, e5)[0, 1]:>+20.2f}')
    with open(TXT, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('saved', TXT)
