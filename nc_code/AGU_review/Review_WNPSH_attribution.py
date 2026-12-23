#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[review] R2.3 / R3.3 / R3.4：WNPSH 的變化能解釋多少 TC 路徑變化？(2026-12-04)

  Figure 8 的軌跡模式只把路徑變化分成「生成位置」與「駛流」，沒有回答其中有多少是 WNPSH 造成的。
  這裡用兩種彼此獨立、物理上可解釋的方法估計「WNPSH 可解釋的部分」。

  方法 1：WNPSH 條件化的軌跡實驗（importance reweighting）
    假設：在相同的 WNPSH 狀態下，TC 的生成位置與駛流場維持早期 (1979–2001) 的關係；
          只有「各種 WNPSH 狀態出現的頻率」換成晚期 (2002–2024)。
    權重 w(x) = p_late(x) / p_early(x)，x = 該時刻的 WNPSH 狀態，用 6–11 月「所有小時」估計（與有沒有 TC 無關）
      * 生成：早期每個颱風乘上 w(生成時刻的 x)
      * 駛流：早期每個 TC 時刻的駛流場乘上 w(該時刻的 x)，加權平均成「只有 WNPSH 改變的晚期駛流」
    x 的三種定義：
      type     論文的 WNPSH 類型（K-means 4 群 + 無副高），w = f_late / f_early
      cont_pos 連續的位置（脊線緯度、Eq. 7 重心經度），p_late/p_early 由二次項邏輯迴歸估計
      cont_all 位置 + 面積（SHAI）
    實驗：D_EE（早期生成 + 早期駛流）、D_wE（只改生成）、D_Ew（只改駛流）、D_ww（兩者）
      WNPSH 可解釋的路徑變化 ΔD_W = D_ww − D_EE；生成部分 D_wE − D_EE；駛流部分 D_Ew − D_EE
    比較對象：模式總變化 ΔD_sim = D_LL − D_EE、Figure 8 的生成效應 ΔD_G / 駛流效應 ΔD_S、觀測變化 ΔD_obs
      投影比例 P(X|Y) = Σ(X·Y)/Σ(Y²)（Y 的變化中有多少沿著 X 的方向被解釋）、PCC、振幅比
    生成位置本身：重新加權後的早期生成密度 − 早期生成密度 vs 觀測晚期 − 早期
    Bootstrap：兩時期各自以「年」重抽樣颱風與觀測（type 法同時以重抽的年份重算 f_late/f_early；
               連續法的權重與所有駛流場固定）

  方法 2：線性一致性 (trend congruency)
    逐格點把去趨勢的年 TC 路徑/生成數迴歸到去趨勢的 WNPSH 位置指標（脊線緯度、Eq. 7 重心經度，6–11 月平均），
    WNPSH 一致的趨勢 C = Σ β_k·trend(index_k)，與觀測趨勢 T 比較：P(C|T)、PCC；年份 bootstrap 給 95% CI

  事先設定的判準（執行前訂定，不依結果調整）：
    WNPSH 可解釋的投影比例 ≥ 50% → 可寫「主導 (dominant)」；30–50% → 「重要貢獻」；< 30% → 「次要」
    主要判讀對象：方法 1 的 P(ΔD_W | ΔD_sim) 與 P(ΔD_W | ΔD_obs)、方法 2 的 P(C|T)

  WNPSH 設定：P4u（正文）、P5u、F6U/F6W、F10U/F10W（1979–2024 全期擬合，見 Review_fullrecord_fit.py）
  軌跡模式與 Figure8_S5.py 完全相同（300–850 hPa 季平均駛流、beta drift 303° 3 m/s、登陸 48 h 消散）；
  D_EE、D_LE、D_EL、D_LL 應重現 Figure8_decomposition.npz（程式會印出比對）。

輸出：review_analyses/Review_WNPSH_attribution.txt、_maps.png、_summary.png、.npz
"""
import os

N_WORKERS = 24
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import warnings  # noqa: E402
import numpy as np  # noqa: E402
import netCDF4 as nc  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from scipy import stats  # noqa: E402
from global_land_mask import globe  # noqa: E402

import review_utils as ru  # noqa: E402

OUT = ru.OUT_DIR
AGU = ru.AGU_DIR
B = '/Dellwork4/cwuchiu/'
KEYS = ['P4u', 'P5u', 'F6U', 'F6W', 'F10U', 'F10W']
METHODS = ['type', 'cont_pos', 'cont_all']
MNAME = {'type': 'WNPSH types', 'cont_pos': 'position (ridge, centroid)', 'cont_all': 'position + area'}
REF_LABEL_FILE = B + 'Cluster4_WNPSH_centroid_Ridge_SHAI_noET_34kt.nc'           # 原稿分群（只用來命名 Type 1–4）
CHECK_LABEL = {'P4u': B + 'AGU_review_deg4_unw/Cluster4_WNPSH_centroid_Ridge_SHAI_noET_34kt.nc',
               'P5u': B + 'AGU_review_deg5_unw/Cluster4_WNPSH_centroid_Ridge_SHAI_noET_34kt.nc'}
STEER_FILE = AGU + 'TC_time_steer_noET_34kt.nc'
FIG8_NPZ = AGU + 'Figure8_decomposition.npz'
N_BOOT = 500
SEED = 2026
R_CLIP = (0.1, 10.0)
SPLIT_IDX = ru.SPLIT_YEAR - ru.YEARS[0]          # 23
STARTS, LENGTHS = ru.hourly_month_starts()
NT = int(LENGTHS.sum())
NX, NYG = 80, 50                                  # 1° 密度網格（與 Figure 8 相同）
XC = np.arange(100.5, 180, 1.0)
YC = np.arange(0.5, 50, 1.0)


# ============================================================================= 軌跡模式（與 Figure8_S5.py 相同）
def _advect_chunk_worker(args):
    (gen_chunk, u_field, v_field, lat_arr, lon_arr, duration_days, dt_hours, max_land_hours, beta_speed, beta_dir) = args
    interp_u = RegularGridInterpolator((lat_arr, lon_arr), u_field, bounds_error=False, fill_value=0)
    interp_v = RegularGridInterpolator((lat_arr, lon_arr), v_field, bounds_error=False, fill_value=0)
    u_beta = beta_speed * np.sin(np.deg2rad(beta_dir))
    v_beta = beta_speed * np.cos(np.deg2rad(beta_dir))
    steps = int(duration_days * 24 / dt_hours)
    dt_sec = dt_hours * 3600
    R_earth = 6371000.0
    out_lon, out_lat, out_len = [], [], []
    for row in gen_chunk:
        curr_lat, curr_lon = float(row[0]), float(row[1])
        path_lat, path_lon = [curr_lat], [curr_lon]
        hours_on_land = 0
        for _ in range(steps):
            u_total = float(interp_u((curr_lat, curr_lon))) + u_beta
            v_total = float(interp_v((curr_lat, curr_lon))) + v_beta
            if globe.is_land(curr_lat, curr_lon):
                hours_on_land += dt_hours
            else:
                hours_on_land = 0
            if hours_on_land >= max_land_hours:
                break
            dlat = (v_total * dt_sec) / R_earth * (180.0 / np.pi)
            dlon = (u_total * dt_sec) / (R_earth * np.cos(np.deg2rad(curr_lat))) * (180.0 / np.pi)
            curr_lat += dlat
            curr_lon += dlon
            if curr_lat < 0 or curr_lat > 50 or curr_lon < 100 or curr_lon > 180:
                break
            path_lat.append(curr_lat)
            path_lon.append(curr_lon)
        out_lon.extend(path_lon)
        out_lat.extend(path_lat)
        out_len.append(len(path_lon))
    return out_lon, out_lat, out_len


def run_advection(gen_latlon, u, v, lat_arr, lon_arr):
    chunks = np.array_split(np.asarray(gen_latlon), min(N_WORKERS, len(gen_latlon)))
    tasks = [(c, u, v, lat_arr, lon_arr, 10, 1, 48, 3.0, 303.0) for c in chunks if len(c)]
    with Pool(len(tasks)) as pool:
        res = pool.map(_advect_chunk_worker, tasks)
    lons = np.concatenate([np.asarray(r[0]) for r in res])
    lats = np.concatenate([np.asarray(r[1]) for r in res])
    lens = np.concatenate([np.asarray(r[2], dtype=int) for r in res])
    return lons, lats, lens


# ============================================================================= 密度（與 Figure 8 的 get_density_grid 相同：1° 直方圖、density、σ=2）
def bin_index(lons, lats):
    lons, lats = np.asarray(lons, float), np.asarray(lats, float)
    ok = (lons >= 100) & (lons <= 180) & (lats >= 0) & (lats <= 50)
    ix = np.minimum(np.floor(lons - 100).astype(int), NX - 1)
    iy = np.minimum(np.floor(lats).astype(int), NYG - 1)
    return np.where(ok, iy * NX + ix, -1)


def density(binidx, w=None, sigma=2):
    ok = binidx >= 0
    ww = np.ones(ok.sum()) if w is None else np.asarray(w, float)[ok]
    h = np.bincount(binidx[ok], weights=ww, minlength=NX * NYG).reshape(NYG, NX)
    tot = h.sum()
    return gaussian_filter(h / tot if tot > 0 else h, sigma=sigma)


class Sim:
    """一組模擬軌跡：點的格點索引、每個點屬於哪個颱風"""
    def __init__(self, lons, lats, lens):
        self.bin = bin_index(lons, lats)
        self.tc = np.repeat(np.arange(len(lens)), lens)
        self.lens = lens

    def dens(self, tc_weight=None):
        return density(self.bin, None if tc_weight is None else tc_weight[self.tc])


def proj(x, ref):
    return float(np.sum(x * ref) / np.sum(ref * ref) * 100.0)


def pcc(a, b):
    return float(stats.pearsonr(np.ravel(a), np.ravel(b))[0])


# ============================================================================= 資料
def hour_index_from_int(t):
    t = np.asarray(t, dtype=np.int64)
    y, m, d, h = t // 1000000, (t // 10000) % 100, (t // 100) % 100, t % 100
    return STARTS[(y - ru.YEARS[0]) * 6 + (m - 6)] + (d - 1) * 24 + h


def load_ibtracs():
    """與 Figure8_S5.py 相同的篩選：WP、6–11 月、最大風速 ≥ 34 kt、去掉 ET、lon ≥ 100、lat ≥ 0"""
    import xarray as xr
    path = '/Dellwork5/cwuchiu/IBTrACS.WP.v04r01.nc'
    with nc.Dataset(path) as f:
        lon_raw = np.array(f.variables['usa_lon'])
        lat_raw = np.array(f.variables['usa_lat'])
        year_raw = np.array(f.variables['season'])
        wind_raw = np.array(f.variables['usa_wind'])
    ar = xr.open_dataset(path)
    nature = ar['nature'].data
    time_raw = ar['iso_time'].data
    basin1 = ar['basin'].data[:, 0]
    track_type = ar['track_type'].data
    ar.close()
    jjason = np.array([all(6 <= int(t[5:7]) <= 11 for t in time_raw[i] if t) for i in range(time_raw.shape[0])])
    max_wind = np.nanmax(wind_raw, axis=1)
    tracks = []                                     # (year_idx, lons, lats, times)
    for j in ru.YEARS:
        tt = b'PROVISIONAL' if j == 2024 else b'main'
        sel = np.where((year_raw == j) & (basin1 == b'WP') & (track_type == tt) & jjason & (max_wind >= 34))[0]
        for i in sel:
            m = (lat_raw[i] != -9999) & (lon_raw[i] >= 100) & (lat_raw[i] >= 0) & (nature[i] != b'ET')
            if m.sum() == 0:
                continue
            tracks.append((j - ru.YEARS[0], lon_raw[i, m].astype(float), lat_raw[i, m].astype(float), time_raw[i, m]))
    return tracks


def iso_hour_index(s):
    s = s.decode() if isinstance(s, bytes) else str(s)
    y, mo, d, h = int(s[0:4]), int(s[5:7]), int(s[8:10]), int(s[11:13])
    return int(STARTS[(y - ru.YEARS[0]) * 6 + mo - 6] + (d - 1) * 24 + h)


# ============================================================================= WNPSH 分群與密度比
def cluster_all_hours(feat, tc_h, ref_labels):
    """與 Cluster4 相同：以 TC 時刻的 (脊線緯度, 重心經度, SHAI) z-score 後做 K-means (k=4, random_state=42)，
    以與原稿分群重疊最多的方式命名 Type 1–4；再用同一個 scaler + 群中心分類所有小時"""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    Xa = np.column_stack([feat['ridge'], feat['centroid_lon'], feat['shai_cos']]).astype(np.float64)
    Xt = Xa[tc_h]
    vt = np.isfinite(Xt).all(1)
    sc = StandardScaler().fit(Xt[vt])
    km = KMeans(n_clusters=4, random_state=42, n_init='auto').fit(sc.transform(Xt[vt]))
    lab_tc = np.zeros(len(tc_h), dtype=int)
    lab_tc[vt] = km.labels_ + 1
    ov = np.array([[np.sum((lab_tc == a + 1) & (ref_labels == b + 1)) for b in range(4)] for a in range(4)])
    row, col = linear_sum_assignment(-ov)
    mp = np.zeros(5, dtype=int)
    mp[row + 1] = col + 1
    lab_tc = mp[lab_tc]
    va = np.isfinite(Xa).all(1)
    lab_all = np.zeros(NT, dtype=int)
    lab_all[va] = mp[km.predict(sc.transform(Xa[va])) + 1]
    return lab_tc, lab_all


def density_ratio(feat, cols, late_hour, rng):
    """r(x) = p_late(x)/p_early(x)，有 WNPSH 的小時用二次項邏輯迴歸，無 WNPSH 的小時用頻率比"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    Xa = np.column_stack([feat[c] for c in cols]).astype(np.float64)
    va = np.isfinite(Xa).all(1)
    pv_L, pv_E = va[late_hour].mean(), va[~late_hour].mean()
    sub = np.where(va)[0][::3]                                       # 每 3 小時取一筆擬合
    sc = StandardScaler().fit(Xa[sub])
    pf = PolynomialFeatures(2, include_bias=False)
    Z = pf.fit_transform(sc.transform(Xa[sub]))
    y = late_hour[sub].astype(int)
    lr = LogisticRegression(max_iter=2000, C=1e4).fit(Z, y)
    eta = lr.decision_function(pf.transform(sc.transform(Xa[va])))
    r = np.full(NT, (1 - pv_L) / (1 - pv_E))
    r[va] = np.exp(eta) * (np.sum(y == 0) / np.sum(y == 1)) * (pv_L / pv_E)
    clipped = np.mean((r[va] < R_CLIP[0]) | (r[va] > R_CLIP[1])) * 100
    return np.clip(r, *R_CLIP), clipped


def ess(w):
    return float(w.sum() ** 2 / np.sum(w ** 2))


# ============================================================================= 方法 2：線性一致性
def congruency(Y, idx, years, n_boot=1000, seed=SEED):
    """Y: (46, ny, nx) 年 TC 數；idx: (46, k) WNPSH 指標。回傳 (觀測趨勢, 一致趨勢, P, PCC, P 的 CI, PCC 的 CI)"""
    def core(sel):
        t = years[sel].astype(float)
        tc = t - t.mean()
        Ys = Y[sel].reshape(len(sel), -1)
        Xs = idx[sel]
        sY = tc @ (Ys - Ys.mean(0)) / (tc @ tc)
        sX = tc @ (Xs - Xs.mean(0)) / (tc @ tc)
        Yd = Ys - Ys.mean(0) - np.outer(tc, sY)
        Xd = Xs - Xs.mean(0) - np.outer(tc, sX)
        beta = np.linalg.lstsq(Xd, Yd, rcond=None)[0]
        return sY, sX @ beta
    allsel = np.arange(len(years))
    T, C = core(allsel)
    rng = np.random.default_rng(seed)
    bp, br = np.zeros(n_boot), np.zeros(n_boot)
    for b in range(n_boot):
        sel = rng.choice(allsel, len(allsel))
        tb, cb = core(sel)
        bp[b], br[b] = proj(cb, tb), pcc(cb, tb)
    shp = Y.shape[1:]
    return (T.reshape(shp), C.reshape(shp), proj(C, T), pcc(C, T),
            tuple(np.percentile(bp, [2.5, 97.5])), tuple(np.percentile(br, [2.5, 97.5])))


# ============================================================================= 主程式
if __name__ == '__main__':
    import Review_fullrecord_fit as RF

    lines = []

    def out(s=''):
        print(s, flush=True)
        lines.append(s)

    hourly, yearly = RF.load_features(KEYS)
    year_of_hour = np.repeat(ru.YEARS, [int(sum(LENGTHS[i * 6:(i + 1) * 6])) for i in range(ru.NY)])
    late_hour = ru.is_late(year_of_hour)

    # ---------------------------------------------------------------- TC 點與分群
    with nc.Dataset(ru.TC_POINT_FILE) as d:
        tc_t = np.asarray(d.variables['time'][:]).astype(np.int64)
    tc_h = hour_index_from_int(tc_t)
    tc_year = tc_t // 1000000
    with nc.Dataset(REF_LABEL_FILE) as d:
        ref_lab = np.asarray(d.variables['which_cluster'][:]).astype(int)

    LAB_ALL, LAB_TC, RATIO = {}, {}, {}
    rng = np.random.default_rng(SEED)
    out('=' * 100)
    out('WNPSH types (Type 0 = no Z500 > 5880 in the domain). Frequencies over ALL Jun–Nov hours and at TC points')
    for k in KEYS:
        lab_tc, lab_all = cluster_all_hours(hourly[k], tc_h, ref_lab)
        LAB_TC[k], LAB_ALL[k] = lab_tc, lab_all
        msg = f'{k:<6} agreement with original-manuscript labels {np.mean(lab_tc == ref_lab) * 100:5.1f}%'
        if k in CHECK_LABEL:
            with nc.Dataset(CHECK_LABEL[k]) as d:
                chk = np.asarray(d.variables['which_cluster'][:]).astype(int)
            msg += f'; with {CHECK_LABEL[k].split("/")[-2]}/Cluster4 file {np.mean(lab_tc == chk) * 100:6.2f}% (should be ~100)'
        out(msg)
        fE = np.array([np.mean(lab_all[~late_hour] == c) for c in range(5)])
        fL = np.array([np.mean(lab_all[late_hour] == c) for c in range(5)])
        tE = np.array([np.mean(lab_tc[tc_year < ru.SPLIT_YEAR] == c) for c in range(5)])
        tL = np.array([np.mean(lab_tc[tc_year >= ru.SPLIT_YEAR] == c) for c in range(5)])
        out('        type:        ' + ''.join(f'{c:>16}' for c in range(5)))
        out('        all hours E→L' + ''.join(f'{a * 100:>7.1f}→{b * 100:<6.1f}%' for a, b in zip(fE, fL)))
        out('        TC points E→L' + ''.join(f'{a * 100:>7.1f}→{b * 100:<6.1f}%' for a, b in zip(tE, tL)))
        tr = []
        for c in (1, 3):
            fy = np.array([np.mean(lab_tc[tc_year == y] == c) for y in ru.YEARS]) * 100
            r_ = stats.linregress(ru.YEARS, fy)
            tr.append(f'Type {c} at TC points {r_.slope * 10:+.2f} %/decade (OLS p={r_.pvalue:.3g})')
        out('        ' + '; '.join(tr))
        RATIO[(k, 'type')] = fL / fE
        for meth, cols in (('cont_pos', ['ridge', 'centroid_lon']), ('cont_all', ['ridge', 'centroid_lon', 'shai_cos'])):
            r, clipped = density_ratio(hourly[k], cols, late_hour, rng)
            RATIO[(k, meth)] = r
            out(f'        density ratio {meth:<9}: clipped {clipped:.2f}% of hours to {R_CLIP}')

    def hour_weight(k, meth, hidx):
        if meth == 'type':
            return RATIO[(k, 'type')][LAB_ALL[k][hidx]]
        return RATIO[(k, meth)][hidx]

    # ---------------------------------------------------------------- 颱風與生成點
    tracks = load_ibtracs()
    g_year = np.array([t[0] for t in tracks])
    g_lat = np.array([t[2][0] for t in tracks])
    g_lon = np.array([t[1][0] for t in tracks])
    g_hour = np.array([iso_hour_index(t[3][0]) for t in tracks])
    early = g_year < SPLIT_IDX
    iE, iL = np.where(early)[0], np.where(~early)[0]
    out()
    out(f'TCs: early {len(iE)}, late {len(iL)}')
    obs_bin = bin_index(np.concatenate([t[1] for t in tracks]), np.concatenate([t[2] for t in tracks]))
    obs_tc = np.repeat(np.arange(len(tracks)), [len(t[1]) for t in tracks])
    gen_bin = bin_index(g_lon, g_lat)

    # ---------------------------------------------------------------- 駛流場（早/晚期平均與 WNPSH 加權版本）
    with nc.Dataset(STEER_FILE) as d:
        tv = d.variables['time']
        sdt = nc.num2date(tv[:], tv.units)
        lat_grid = np.asarray(d.variables['lat'][:], float)
        lon_grid = np.asarray(d.variables['lon'][:], float)
    s_int = np.array([int(x.strftime('%Y%m%d%H')) for x in sdt], dtype=np.int64)
    s_hour = hour_index_from_int(s_int)
    s_year = s_int // 1000000
    sE = (s_year >= 1979) & (s_year <= 2001)
    sL = (s_year >= 2002) & (s_year <= 2024)
    wvec = {'E': sE.astype(float), 'L': sL.astype(float)}
    for k in KEYS:
        for meth in METHODS:
            w = hour_weight(k, meth, s_hour) * sE
            wvec[(k, meth)] = w
            out(f'steering weights {k:<5}{meth:<9}: effective sample size {ess(w[sE]):7.0f} of {sE.sum()} early TC times')
    names = list(wvec)
    W = np.stack([wvec[n] for n in names])
    nlat, nlon = len(lat_grid), len(lon_grid)
    su = np.zeros((len(names), nlat * nlon))
    sv = np.zeros((len(names), nlat * nlon))
    with nc.Dataset(STEER_FILE) as d:
        U, V = d.variables['U_steer'], d.variables['V_steer']
        for s0 in range(0, U.shape[0], 1000):
            s1 = min(s0 + 1000, U.shape[0])
            u = np.nan_to_num(np.asarray(U[s0:s1], dtype=np.float64)).reshape(s1 - s0, -1)
            v = np.nan_to_num(np.asarray(V[s0:s1], dtype=np.float64)).reshape(s1 - s0, -1)
            su += W[:, s0:s1] @ u
            sv += W[:, s0:s1] @ v
    SU = {n: (su[i] / W[i].sum()).reshape(nlat, nlon).astype(np.float32) for i, n in enumerate(names)}
    SV = {n: (sv[i] / W[i].sum()).reshape(nlat, nlon).astype(np.float32) for i, n in enumerate(names)}

    # ---------------------------------------------------------------- 軌跡
    genE = np.column_stack([g_lat[iE], g_lon[iE]])
    genL = np.column_stack([g_lat[iL], g_lon[iL]])
    sims = {}
    for name, gen, f in [('EE', genE, 'E'), ('LE', genL, 'E'), ('EL', genE, 'L'), ('LL', genL, 'L')]:
        sims[name] = Sim(*run_advection(gen, SU[f], SV[f], lat_grid, lon_grid))
        print('ran', name, flush=True)
    for k in KEYS:
        for meth in METHODS:
            sims[('Ew', k, meth)] = Sim(*run_advection(genE, SU[(k, meth)], SV[(k, meth)], lat_grid, lon_grid))
        print('ran Ew', k, flush=True)

    D = {n: sims[n].dens() for n in ('EE', 'LE', 'EL', 'LL')}
    f8 = np.load(FIG8_NPZ)
    out()
    for n in ('EE', 'LE', 'EL', 'LL'):
        out(f'check D_{n} vs Figure8_decomposition.npz: max |diff| = {np.max(np.abs(D[n] - f8["D_" + n])):.2e} '
            f'(max density {np.max(D[n]):.2e})')

    # ---------------------------------------------------------------- 指標（全部樣本）與 bootstrap
    def metrics(mult_tc, mult_obs, k_weights):
        """mult_tc: 每個颱風被抽到的次數（早晚期）；mult_obs: 觀測颱風的次數；k_weights: {(k,meth): 每個早期颱風的權重}"""
        mE, mL = mult_tc[iE], mult_tc[iL]
        dEE = sims['EE'].dens(mE)
        dLE, dEL, dLL = sims['LE'].dens(mL), sims['EL'].dens(mE), sims['LL'].dens(mL)
        d_sim = dLL - dEE
        d_G = 0.5 * ((dLE - dEE) + (dLL - dEL))
        d_S = 0.5 * ((dEL - dEE) + (dLL - dLE))
        oE = density(obs_bin, (mult_obs * early)[obs_tc])
        oL = density(obs_bin, (mult_obs * ~early)[obs_tc])
        d_obs = oL - oE
        gE = density(gen_bin, mult_obs * early)
        gL = density(gen_bin, mult_obs * ~early)
        d_gen = gL - gE
        res = dict(base=dict(d_sim=d_sim, d_G=d_G, d_S=d_S, d_obs=d_obs, d_gen=d_gen,
                             pcc_sim_obs=pcc(d_sim, d_obs), proj_G=proj(d_G, d_sim)))
        for (k, meth), wE in k_weights.items():
            wE_all = np.zeros(len(tracks))
            wE_all[iE] = wE
            dwE = sims['EE'].dens(mE * wE)
            Ew = sims[('Ew', k, meth)]
            dEw = Ew.dens(mE)
            dww = Ew.dens(mE * wE)
            gW = density(gen_bin, mult_obs * wE_all)
            dW, dWG, dWS = dww - dEE, dwE - dEE, dEw - dEE
            res[(k, meth)] = dict(
                dW=dW, dWG=dWG, dWS=dWS, dGenW=gW - gE,
                P_sim=proj(dW, d_sim), r_sim=pcc(dW, d_sim), P_obs=proj(dW, d_obs), r_obs=pcc(dW, d_obs),
                P_G=proj(dWG, d_G), r_G=pcc(dWG, d_G), P_S=proj(dWS, d_S), r_S=pcc(dWS, d_S),
                P_gen=proj(gW - gE, d_gen), r_gen=pcc(gW - gE, d_gen),
                amp=float(np.std(dW) / np.std(d_sim)))
        return res

    def tc_weights(k, meth, ratio_type=None):
        if meth == 'type' and ratio_type is not None:
            return ratio_type[LAB_ALL[k][g_hour[iE]]]
        return hour_weight(k, meth, g_hour[iE])

    ones_tc = np.ones(len(tracks))
    KW = {(k, m): tc_weights(k, m) for k in KEYS for m in METHODS}
    full = metrics(ones_tc, ones_tc, KW)
    for (k, m), w in KW.items():
        out(f'genesis weights {k:<5}{m:<9}: effective sample size {ess(w):6.0f} of {len(w)} early TCs, '
            f'min {w.min():.2f}, max {w.max():.2f}')

    # 年 × 類型的小時數（type 法 bootstrap 用）
    cnt_year = {k: np.array([np.bincount(LAB_ALL[k][year_of_hour == y], minlength=5) for y in ru.YEARS], float)
                for k in KEYS}
    STATS = ['P_sim', 'r_sim', 'P_obs', 'r_obs', 'P_G', 'r_G', 'P_S', 'r_S', 'P_gen', 'r_gen', 'amp']
    boot = {key: {s: np.zeros(N_BOOT) for s in STATS} for key in KW}
    boot_base = {s: np.zeros(N_BOOT) for s in ('pcc_sim_obs', 'proj_G')}
    rngb = np.random.default_rng(SEED)
    yrsE, yrsL = np.arange(SPLIT_IDX), np.arange(SPLIT_IDX, ru.NY)
    for b in range(N_BOOT):
        ycount = (np.bincount(rngb.choice(yrsE, len(yrsE)), minlength=ru.NY)
                  + np.bincount(rngb.choice(yrsL, len(yrsL)), minlength=ru.NY)).astype(float)
        mult = ycount[g_year]
        kw = {}
        for k in KEYS:
            c = cnt_year[k] * ycount[:, None]
            fE_b = c[:SPLIT_IDX].sum(0) / c[:SPLIT_IDX].sum()
            fL_b = c[SPLIT_IDX:].sum(0) / c[SPLIT_IDX:].sum()
            for m in METHODS:
                kw[(k, m)] = tc_weights(k, m, fL_b / fE_b if m == 'type' else None)
        res = metrics(mult, mult, kw)
        for s in boot_base:
            boot_base[s][b] = res['base'][s]
        for key in KW:
            for s in STATS:
                boot[key][s][b] = res[key][s]
        if b % 50 == 0:
            print(f'bootstrap {b}/{N_BOOT}', flush=True)

    def ci(a):
        return np.nanpercentile(a, [2.5, 97.5])

    def verdict(p):
        return 'dominant (>=50%)' if p >= 50 else 'substantial (30-50%)' if p >= 30 else 'minor (<30%)'

    base = full['base']
    out()
    out('=' * 100)
    out('Method 1: WNPSH-conditioned trajectory experiments (projection P in %, PCC r; 95% CI from year bootstrap)')
    lo, hi = ci(boot_base['pcc_sim_obs'])
    out(f'Model total change vs observed change: PCC {base["pcc_sim_obs"]:.3f} [{lo:.2f}, {hi:.2f}]; '
        f'genesis effect projection on total {base["proj_G"]:.1f}% [{ci(boot_base["proj_G"])[0]:.1f}, '
        f'{ci(boot_base["proj_G"])[1]:.1f}]')
    hdr = (f'{"config":<6}{"x":<10}{"P(dW|sim)":>22}{"r":>7}{"P(dW|obs)":>22}{"r":>7}{"P(genesis part|dG)":>22}'
           f'{"P(steer part|dS)":>22}{"P(genesis density)":>22}{"amp":>6}  verdict (P(dW|sim))')
    out(hdr)
    for key in KW:
        r_ = full[key]
        bt = boot[key]

        def fmt(s):
            lo_, hi_ = ci(bt[s])
            return f'{r_[s]:6.1f} [{lo_:5.1f},{hi_:5.1f}]'
        out(f'{key[0]:<6}{key[1]:<10}{fmt("P_sim"):>22}{r_["r_sim"]:>7.2f}{fmt("P_obs"):>22}{r_["r_obs"]:>7.2f}'
            f'{fmt("P_G"):>22}{fmt("P_S"):>22}{fmt("P_gen"):>22}{r_["amp"]:>6.2f}  {verdict(r_["P_sim"])}')
    out('P(dW|sim): WNPSH-only track change projected on the model total change D_LL − D_EE')
    out('P(dW|obs): same, on the observed late − early track density change')
    out('P(genesis part|dG): WNPSH-reweighted genesis (D_wE − D_EE) projected on the Figure 8 genesis effect ΔD_G')
    out('P(steer part|dS): WNPSH-reweighted steering (D_Ew − D_EE) projected on the Figure 8 steering effect ΔD_S')
    out('P(genesis density): WNPSH-reweighted early genesis density − early, projected on observed late − early genesis density')
    out('amp: std(dW) / std(D_LL − D_EE)')

    # 駛流場的變化（不做 bootstrap）
    out()
    out('Steering change explained by WNPSH reweighting (cos-weighted, whole domain): projection / vector correlation')
    cw = np.cos(np.deg2rad(lat_grid))[:, None]
    dU_obs, dV_obs = SU['L'] - SU['E'], SV['L'] - SV['E']
    den = np.sum(cw * (dU_obs ** 2 + dV_obs ** 2))
    for k in KEYS:
        cells = []
        for meth in METHODS:
            du, dv = SU[(k, meth)] - SU['E'], SV[(k, meth)] - SV['E']
            pr = np.sum(cw * (du * dU_obs + dv * dV_obs)) / den * 100
            vc = np.sum(cw * (du * dU_obs + dv * dV_obs)) / np.sqrt(np.sum(cw * (du ** 2 + dv ** 2)) * den)
            cells.append(f'{meth}: {pr:5.1f}% / r={vc:.2f}')
        out(f'  {k:<6}' + '   '.join(cells))

    # ---------------------------------------------------------------- 方法 2：線性一致性
    out()
    out('=' * 100)
    out('Method 2: trend congruency with WNPSH position indices (JJASON means of hourly ridge latitude and Eq. 7 '
        'centroid longitude)')
    out('  Y = yearly TC track points (TC-days) or genesis counts on a 2.5° grid (Gaussian σ = 1 cell)')
    def yearly_counts(which):
        Y = np.zeros((ru.NY, 20, 32))
        for (y, lo_, la_, _) in tracks:
            lo_, la_ = (lo_, la_) if which == 'track' else (lo_[:1], la_[:1])
            h, _, _ = np.histogram2d(la_, lo_, bins=(20, 32), range=[(0, 50), (100, 180)])
            Y[y] += h / (8.0 if which == 'track' else 1.0)
        return np.stack([gaussian_filter(Y[i], 1.0) for i in range(ru.NY)])
    YC_ = {'track': yearly_counts('track'), 'genesis': yearly_counts('genesis')}
    CONG = {}
    out(f'{"config":<6}{"indices":<20}{"track: P [CI]":>26}{"r [CI]":>22}{"genesis: P [CI]":>28}{"r [CI]":>22}')
    for k in KEYS:
        for lab, cols in (('ridge + centroid', ['ridge', 'centroid_lon']), ('ridge only', ['ridge']),
                          ('centroid only', ['centroid_lon'])):
            idx = np.column_stack([yearly[k][c] for c in cols])
            row = f'{k:<6}{lab:<20}'
            for which in ('track', 'genesis'):
                T, C, P, r, Pci, rci = congruency(YC_[which], idx, ru.YEARS)
                CONG[(k, lab, which)] = (T, C, P, r, Pci, rci)
                row += f'{P:>9.1f} [{Pci[0]:6.1f},{Pci[1]:6.1f}]{r:>8.2f} [{rci[0]:5.2f},{rci[1]:5.2f}]'
            out(row)
    out('  index trends (per decade, effective-dof p):')
    for k in KEYS:
        tx = []
        for c in ('ridge', 'centroid_lon'):
            s, _, p, ci_ = ru.trend_eff(ru.YEARS, yearly[k][c])
            tx.append(f'{c} {s * 10:+.2f}±{ci_ * 10:.2f} (p={p:.2g})')
        out(f'    {k:<6}' + ';  '.join(tx))
    with open(OUT + 'Review_WNPSH_attribution.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')

    # ---------------------------------------------------------------- 存檔
    sv_ = {f'{k}_{m}_{s}': full[(k, m)][s] for k in KEYS for m in METHODS for s in ('dW', 'dWG', 'dWS', 'dGenW')}
    sv_.update({f'{k}_{m}_boot_{s}': boot[(k, m)][s] for k in KEYS for m in METHODS for s in STATS})
    sv_.update({f'base_{s}': base[s] for s in ('d_sim', 'd_G', 'd_S', 'd_obs', 'd_gen')})
    sv_.update({f'cong_{k}_{w}_{n}': CONG[(k, 'ridge + centroid', w)][j]
                for k in KEYS for w in ('track', 'genesis') for j, n in ((0, 'obs_trend'), (1, 'congruent_trend'))})
    np.savez(OUT + 'Review_WNPSH_attribution.npz', **sv_)

    # ---------------------------------------------------------------- 圖 1：地圖
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    from matplotlib.colors import TwoSlopeNorm

    lev = np.linspace(-6e-4, 6e-4, 13)
    norm = TwoSlopeNorm(vmin=-6e-4, vcenter=0, vmax=6e-4)
    AMP = 5.0                                   # WNPSH-only 的變化很小，放大顯示（標題註明）
    mk = 'F6U' if 'F6U' in KEYS else KEYS[0]
    fP, fM = full[('P4u', 'type')], full[(mk, 'type')]
    fC = full[(mk, 'cont_pos')]
    panels = [
        (base['d_obs'], '(a) Observed track density\nlate − early'),
        (base['d_sim'], f'(b) Trajectory model total\nD$_{{LL}}$ − D$_{{EE}}$ (PCC with obs {base["pcc_sim_obs"]:.2f})'),
        (fP['dW'] * AMP, f'(c) WNPSH-only, types, P4u (×{AMP:.0f})\nP(sim) {fP["P_sim"]:.0f}%, P(obs) {fP["P_obs"]:.0f}%'),
        (fM['dW'] * AMP, f'(d) WNPSH-only, types, {mk} (×{AMP:.0f})\nP(sim) {fM["P_sim"]:.0f}%, P(obs) {fM["P_obs"]:.0f}%'),
        (fC['dW'] * AMP, f'(e) WNPSH-only, position, {mk} (×{AMP:.0f})\nP(sim) {fC["P_sim"]:.0f}%, '
                         f'P(obs) {fC["P_obs"]:.0f}%'),
        (base['d_gen'], '(f) Observed genesis density\nlate − early'),
        (base['d_G'], '(g) Figure 8 genesis effect ΔD$_G$\n(track density)'),
        (fP['dGenW'] * AMP, f'(h) WNPSH-implied genesis change (×{AMP:.0f})\ntypes, P4u: P {fP["P_gen"]:.0f}%'),
        (fM['dGenW'] * AMP, f'(i) WNPSH-implied genesis change (×{AMP:.0f})\ntypes, {mk}: P {fM["P_gen"]:.0f}%'),
        (fC['dGenW'] * AMP, f'(j) WNPSH-implied genesis change (×{AMP:.0f})\nposition, {mk}: P {fC["P_gen"]:.0f}%'),
    ]
    XC25, YC25 = np.arange(101.25, 180, 2.5), np.arange(1.25, 50, 2.5)
    cg = {(k, w): CONG[(k, 'ridge + centroid', w)] for k in ('P4u', mk) for w in ('track', 'genesis')}
    row3 = [
        (cg[(mk, 'track')][0], 'track', '(k) Observed track trend 1979–2024'),
        (cg[('P4u', 'track')][1], 'track', f'(l) WNPSH-congruent track trend, P4u\n'
                                           f'P {cg[("P4u", "track")][2]:.0f}%, PCC {cg[("P4u", "track")][3]:.2f}'),
        (cg[(mk, 'track')][1], 'track', f'(m) WNPSH-congruent track trend, {mk}\n'
                                        f'P {cg[(mk, "track")][2]:.0f}%, PCC {cg[(mk, "track")][3]:.2f}'),
        (cg[(mk, 'genesis')][0], 'genesis', '(n) Observed genesis trend 1979–2024'),
        (cg[(mk, 'genesis')][1], 'genesis', f'(o) WNPSH-congruent genesis trend, {mk}\n'
                                            f'P {cg[(mk, "genesis")][2]:.0f}%, PCC {cg[(mk, "genesis")][3]:.2f}'),
    ]
    fig, axs = plt.subplots(3, 5, figsize=(30, 14.5), subplot_kw={'projection': ccrs.PlateCarree()})
    for i, (ax, (fld, title)) in enumerate(zip(axs[:2].ravel(), panels)):
        ru.setup_map(ax, labelsize=10, left=(i % 5 == 0))
        cf = ax.contourf(XC, YC, fld, levels=lev, cmap='RdBu_r', norm=norm, extend='both', transform=ccrs.PlateCarree())
        ax.set_title(title, fontsize=12, fontweight='bold')
    cf3 = {}
    for i, (ax, (fld, which, title)) in enumerate(zip(axs[2], row3)):
        ru.setup_map(ax, labelsize=10, left=(i == 0))
        vmax = float(np.percentile(np.abs(cg[(mk, which)][0]) * 10, 98))     # 觀測趨勢的 98 百分位
        lv = np.linspace(-vmax, vmax, 13)
        cf3[which] = ax.contourf(XC25, YC25, fld * 10, levels=lv, cmap='RdBu_r', extend='both',
                                 transform=ccrs.PlateCarree())
        ax.set_title(title, fontsize=12, fontweight='bold')
    plt.subplots_adjust(left=0.03, right=0.92, top=0.95, bottom=0.06, wspace=0.08, hspace=0.32)
    p_top, p_mid, p_bot = axs[0, 4].get_position(), axs[1, 4].get_position(), axs[2, 4].get_position()
    cax = fig.add_axes([0.93, p_mid.y0, 0.008, p_top.y1 - p_mid.y0])
    fig.colorbar(cf, cax=cax, label='Change in normalized density (σ = 2°)')
    cax = fig.add_axes([0.93, p_bot.y0, 0.006, p_bot.height])
    fig.colorbar(cf3['track'], cax=cax, label='Track: TC days (2.5° box)$^{-1}$ decade$^{-1}$')
    cax = fig.add_axes([0.975, p_bot.y0, 0.006, p_bot.height])
    fig.colorbar(cf3['genesis'], cax=cax, label='Genesis: count (2.5° box)$^{-1}$ decade$^{-1}$')
    fig.text(0.47, 0.012, 'Rows 1–2 (method 1): WNPSH-only = early-period TCs (genesis and steering) reweighted by '
             'p$_{late}$(x)/p$_{early}$(x) of the WNPSH state x over all Jun–Nov hours; P = projection on the reference '
             'change. Row 3 (method 2): Σ β$_k$·trend(index$_k$), indices = ridge latitude and Eq. 7 centroid longitude.',
             ha='center', fontsize=11)
    plt.savefig(OUT + 'Review_WNPSH_attribution_maps.png', dpi=200, bbox_inches='tight')
    plt.close()

    # ---------------------------------------------------------------- 圖 2：比例總覽
    fig, axs = plt.subplots(2, 3, figsize=(24, 11))
    mcol = {'type': 'tab:blue', 'cont_pos': 'tab:red', 'cont_all': 'tab:purple'}
    xs = np.arange(len(KEYS))
    for ax, (s, title) in zip(axs.ravel()[:5], [
            ('P_sim', '(a) WNPSH-only change projected on\nmodel total change (D$_{LL}$ − D$_{EE}$)'),
            ('P_obs', '(b) WNPSH-only change projected on\nobserved track density change'),
            ('P_G', '(c) WNPSH genesis reweighting projected on\nFigure 8 genesis effect ΔD$_G$'),
            ('P_S', '(d) WNPSH steering reweighting projected on\nFigure 8 steering effect ΔD$_S$'),
            ('P_gen', '(e) WNPSH-implied genesis density change\nprojected on observed genesis change')]):
        for j, meth in enumerate(METHODS):
            v = np.array([full[(k, meth)][s] for k in KEYS])
            c = np.array([ci(boot[(k, meth)][s]) for k in KEYS])
            ax.errorbar(xs + (j - 1) * 0.22, v, yerr=[v - c[:, 0], c[:, 1] - v], fmt='o', color=mcol[meth], ms=8,
                        capsize=4, label=MNAME[meth])
        ax.axhspan(50, 100, color='tab:green', alpha=0.08)
        ax.axhline(50, color='tab:green', ls='--', lw=1)
        ax.axhline(30, color='tab:orange', ls='--', lw=1)
        ax.axhline(0, color='k', lw=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(KEYS)
        ax.set_ylabel('%')
        ax.grid(axis='y', ls=':', alpha=0.6)
        ax.set_title(title, fontsize=13, fontweight='bold')
    axs[0, 0].legend(fontsize=10)
    ax = axs[1, 2]
    for j, (which, mrk) in enumerate((('track', 'o'), ('genesis', 's'))):
        v = np.array([CONG[(k, 'ridge + centroid', which)][2] for k in KEYS])
        c = np.array([CONG[(k, 'ridge + centroid', which)][4] for k in KEYS])
        ax.errorbar(xs + (j - 0.5) * 0.25, v, yerr=[v - c[:, 0], c[:, 1] - v], fmt=mrk, color='k' if j == 0 else '0.5',
                    ms=8, capsize=4, label=f'{which} trend')
    ax.axhspan(50, 100, color='tab:green', alpha=0.08)
    ax.axhline(50, color='tab:green', ls='--', lw=1)
    ax.axhline(30, color='tab:orange', ls='--', lw=1)
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(KEYS)
    ax.set_ylabel('%')
    ax.grid(axis='y', ls=':', alpha=0.6)
    ax.legend(fontsize=10)
    ax.set_title('(f) Method 2: WNPSH-congruent trend (ridge + centroid)\nprojected on observed 1979–2024 trend',
                 fontsize=13, fontweight='bold')
    fig.text(0.5, 0.005, 'Pre-set criteria: ≥ 50% (green) = dominant; 30–50% = substantial; < 30% = minor. '
             'Error bars: 95% bootstrap CI (years resampled).', ha='center', fontsize=12)
    plt.tight_layout(rect=(0, 0.02, 1, 1))
    plt.savefig(OUT + 'Review_WNPSH_attribution_summary.png', dpi=200, bbox_inches='tight')
    plt.close()
    print('saved', OUT + 'Review_WNPSH_attribution_maps.png', OUT + 'Review_WNPSH_attribution_summary.png')
