#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 23 14:26:26 2026

@author: cwuchiu

[review] AGU_review 版修改 (2026-12)
  * SHAI 讀 AGU_review/ 重新計算的檔案（真實格點面積），圖上單位改為 10^6 km²
  * (d) 加上 1979–2024 全期趨勢與 95% 信賴區間（調整後與 ERA5 各一條；R3.1），
    信賴區間用與 p 值相同的 AR(1) 有效自由度 (Santer et al. 2000)
  * CII (Z_max)：不再讀 21 GB 的 Tvbar_hgt_WNPSH_2004_all_time.nc；
    因為 Tv 調整量在空間上是常數，max(Z − c) = max(Z) − c，直接用「未調整最大值 − 該月調整量」
  * hgt500 由 z/9.8 換算成 z/g0（USE_G0）
[revision] 修訂版 (2026-12-06)
  * 設定與輸出位置由本檔的「修訂版共用設定」決定（REV_CASE = adj2004 / adj1979）
  * 每月調整量直接讀 fit_curve.nc 的 offset_gpm（20.3 × (fit[m] − ref)，起始年之前為 0）
  * SV850 月平均與未調整 Z_max 與調整方式無關：第一次算完存在 common/，之後直接讀
    （加 --cache-only 只計算這兩個量）
  * (d) 起始年為 1979 時沒有「調整前/調整後」之分，只畫 1979–2024 全期趨勢
[revision 第二版] (2026-12-06)
  * g0 = 9.8：hgt500 (z/9.8) 直接使用；common/ 的 Z_max 快取記錄所用的 g0，不同時拒絕使用
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4 as nc
from multiprocessing import Pool
from scipy.stats import linregress
from tqdm import tqdm
import statsmodels.api as sm
from scipy.stats import linregress, t
# ---------- 修訂版共用設定（原 revision_config.py 的內容）：直接寫在本檔，本檔可獨立執行 ----------
BASE_DIR = '/Dellwork4/cwuchiu/AGU_revision/'
COMMON_DIR = BASE_DIR + 'common/'            # 與調整方式無關、各設定共用的中間檔
# degree：整數 = 固定階數；'AIC' = 以月資料 AIC 在 1–MAX_DEGREE 階中選擇
# ref：'obs' = 起始年 6–11 月觀測 Tv 距平平均；'fit0' = 擬合曲線第一個值（論文原設定）
CASES = {
    'paper': dict(start_year=2004, degree=4, area_weight=False, ref='fit0',
                  label='Paper setting (from 2004, 4th order, unweighted, ref = fit[0])', short='paper (deg 4)'),
    'adj2004': dict(start_year=2004, degree='AIC', area_weight=True, ref='obs',
                    label='Adjusted from 2004 (order by AIC, ref = Jun–Nov 2004 mean)', short='2004 adj. (AIC)'),
    'adj1992': dict(start_year=1992, degree=21, area_weight=True, ref='obs',
                    label='Adjusted from 1992 (21st order, ref = Jun–Nov 1992 mean)', short='1992 adj. (deg 21)'),
    'adj1979': dict(start_year=1979, degree=13, area_weight=True, ref='obs',
                    label='Adjusted from 1979 (13th order, ref = Jun–Nov 1979 mean)', short='1979 adj. (deg 13)'),
    'adj1979bic': dict(start_year=1979, degree='AIC', area_weight=True, ref='obs',
                       label='Adjusted from 1979 (order by AIC, ref = Jun–Nov 1979 mean)', short='1979 adj. (AIC)'),
}
CASE = os.environ.get('REV_CASE', 'adj2004')
if CASE not in CASES:
    raise SystemExit(f'Unknown REV_CASE {CASE!r}; use one of {list(CASES)}')
CFG = CASES[CASE]
OUT_DIR = BASE_DIR + CASE + '/'
FIT_FILE = OUT_DIR + 'fit_curve.nc'
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(COMMON_DIR, exist_ok=True)
ADJ_START_YEAR = CFG['start_year']
FIT_DEGREE = CFG['degree']                  # 整數或 'AIC'；實際使用的階數見 fit_degree()
MAX_DEGREE = 8                              # AIC 選階時測試的最高階數（1–8 階）
COEF_HYPSO = 20.3                           # Rd/g0 × ln(1000/500) = 287.05/9.8 × 0.693 ≈ 20.30 m K^-1
G0 = 9.8
HGT_SCALE = 9.8 / G0                        # Tvbar_hourly.nc 的 hgt500 = z/9.8 → z/g0（g0 = 9.8 時為 1）
NM = 276
# 平行進程數與 CPU 範圍：四種設定同時執行時各用 8 核（合計 32 核）
N_WORKERS = int(os.environ.get('REV_NPROC', '6'))
NCPU_BLOCK = int(os.environ.get('REV_NCPU', '8'))
CPU_OFFSET = int(os.environ.get('REV_CPU_OFFSET',
                                {'paper': 0, 'adj2004': 8, 'adj1992': 16, 'adj1979': 24}.get(CASE, 0)))
_OFF = None
_DEG = None


def _read_fit():
    global _OFF, _DEG
    import netCDF4 as nc
    with nc.Dataset(FIT_FILE) as f:
        _OFF = np.asarray(f.variables['offset_gpm'][:], dtype=float)
        _DEG = int(f.best_degree)
        assert int(f.adj_start_year) == ADJ_START_YEAR, (f.adj_start_year, ADJ_START_YEAR)
        if isinstance(FIT_DEGREE, int):
            assert _DEG == FIT_DEGREE, (_DEG, FIT_DEGREE)
        assert abs(float(f.g0) - G0) < 1e-9, f.g0
    assert _OFF.shape == (NM,), _OFF.shape


def offsets_monthly():
    """每個月扣掉的調整量 (gpm)，長度 276（1979–2024 JJASON）"""
    if _OFF is None:
        _read_fit()
    return _OFF


def fit_degree():
    """實際使用的多項式階數（讀 fit_curve.nc）"""
    if _DEG is None:
        _read_fit()
    return _DEG


def ordinal(n):
    n = int(n)
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def case_label():
    """圖與紀錄用的設定說明（AIC 選階的設定會填入實際階數）"""
    crit = CFG['degree']
    if crit != 'AIC':
        return CFG['label']
    try:
        d = fit_degree()
    except (OSError, FileNotFoundError):
        return CFG['label']
    return CFG['label'].replace(f'order by {crit}', f'{ordinal(d)} order by {crit}, 1–{MAX_DEGREE}')


def pin_cpus(n=None):
    """把行程限制在本設定的 CPU 範圍內（CPU_OFFSET 起 NCPU_BLOCK 核；各設定同時執行時不互搶）"""
    try:
        os.sched_setaffinity(0, set(range(CPU_OFFSET, CPU_OFFSET + NCPU_BLOCK)))
    except (AttributeError, OSError):
        pass
# ---------- 修訂版共用設定結束 ----------

# =============================================================================
# 1. 核心參數與環境變數鎖定
# =============================================================================

# [revision] 路徑與常數
SHAI_UNIT = 1e6          # 圖上以 10^6 km² 表示
CACHE = COMMON_DIR + 'Figure2_sv850_phimax_raw.npz'

# 環境變數設定：防止底層函式庫自動多執行緒造成 CPU 過載
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["LOKY_MAX_CPU_COUNT"] = str(N_WORKERS)

pin_cpus(N_WORKERS)   # [revision] 只用本設定分到的核心

# =============================================================================
# 2. Worker 函數與初始化器 (全域層級)
# =============================================================================
def _init_worker():
    """確保每個子進程內部的 BLAS / OpenMP 函式庫嚴格使用單執行緒"""
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except ImportError:
        pass

def _process_monthly_slice(args):
    """
    單一月份的平行處理 Worker
    args: (idx, start_hr, end_hr, file_path, var_name, op_type)
    """
    idx, start_hr, end_hr, file_path, var_name, op_type = args

    # 限制執行緒數
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except ImportError:
        pass

    # 獨立在子進程開啟 NetCDF，防止多行程檔案衝突
    with nc.Dataset(file_path, 'r') as ds:
        data = ds.variables[var_name][start_hr:end_hr]
        if op_type == 'max':
            val = float(np.nanmax(data))
        elif op_type == 'mean':
            val = float(np.nanmean(data))
        else:
            raise ValueError(f"不支援的運算型態: {op_type}")

    return idx, val

def run_parallel_tasks(pool, file_path, var_name, time_slices, op_type, desc):
    """打包任務並透過 Pool 平行計算"""
    tasks = [(idx, s, e, file_path, var_name, op_type) for idx, s, e in time_slices]
    results = list(tqdm(pool.imap_unordered(_process_monthly_slice, tasks),
                        total=len(tasks), desc=desc))
    # 依月份索引排序還原時序
    results.sort(key=lambda x: x[0])
    return np.array([r[1] for r in results])

# =============================================================================
# 3. 主執行流程
# =============================================================================
if __name__ == '__main__':
    # 時間與時長設定 (46 年 x 6 個月 = 276 個月份)
    month_hr = [720, 744, 744, 720, 744, 720]
    time = np.linspace(1979, 2024, 276)

    # 預先計算 276 個月份的切片起訖點
    time_slices = []
    count = 0
    for i in range(276):
        hr = month_hr[i % 6]
        time_slices.append((i, count, count + hr))
        count += hr

    if os.path.exists(CACHE):
        # [revision] 與調整方式無關的兩個量：直接讀共用檔
        with np.load(CACHE) as d:
            sv850_m = d['sv850_m']
            phi_max_raw = d['phi_max_raw']
            g_cache = float(d['g0']) if 'g0' in d else None
        if g_cache is None or abs(g_cache - G0) > 1e-9:
            raise SystemExit(f'{CACHE}: g0 = {g_cache}, expected {G0}; delete the cache to recompute')
        print('Loaded', CACHE)
    else:
        print(f"\n[開始平行運算] 使用核心數: {N_WORKERS}")

        # 檔案路徑與變數名稱
        sv_file = '/Dellwork4/cwuchiu/shear_vorticity_hourly_new.nc'
        raw_file = '/Dellwork4/cwuchiu/Tvbar_hourly.nc'

        # 開啟 Pool 平行處理資料集
        with Pool(processes=N_WORKERS, initializer=_init_worker) as pool:
            # (1) 計算 SV850 月平均
            sv850_m = run_parallel_tasks(
                pool, sv_file, 'SV850', time_slices,
                op_type='mean', desc="[1/2] Parallel SV850 Mean"
            )

            # (2) 計算 Original Hgt 空間最大值 (不扣除 mean)
            phi_max_raw = run_parallel_tasks(
                pool, raw_file, 'hgt500', time_slices,
                op_type='max', desc="[2/2] Parallel Original Hgt Max"
            ) * HGT_SCALE   # [review] z/9.8 → z/g0
        np.savez(CACHE + '.tmp.npz', sv850_m=sv850_m, phi_max_raw=phi_max_raw, g0=G0)
        os.replace(CACHE + '.tmp.npz', CACHE)
        print('Saved', CACHE)
    if '--cache-only' in sys.argv:
        raise SystemExit(0)

    # [revision] 每月的 Tv 調整量 (gpm)；調整量在空間上是常數，所以 max(Z − c) = max(Z) − c
    offset_m = offsets_monthly()
    phi_max_adj = phi_max_raw - offset_m
# ==================== 3.5 若原始資料為月資料，計算年平均 (Yearly Mean) ====================
# （如果你的變數已經是 1 年 1 個點的年資料，可跳過這段，直接使用你的年變數）
# 假設年份為 1979-2024，共 46 年，每 12 個月取平均：
years = np.arange(1979, 2025)

# 若資料為月資料且形狀為 (N_months,)，可 reshape 成 (年數, 6) 取平均：
sv850_yearly = sv850_m.reshape(-1, 6).mean(axis=1)
phi_adj_yearly = phi_max_adj.reshape(-1, 6).mean(axis=1)
phi_raw_yearly = phi_max_raw.reshape(-1, 6).mean(axis=1)

# 若你已經有算好的年平均變數，請確認變數名稱對應如下：
time_year = years  # 年份時間軸 (1979, 1980, ..., 2024)
sv_y = sv850_yearly  # 850 hPa shear vorticity 年平均
phi_adj_y = phi_adj_yearly  # Adjusted Phi_max 年平均
phi_raw_y = phi_raw_yearly  # Original Phi_max 年平均


# ==================== 4. 線性趨勢計算 (Linear Regression) ====================
slope_sv, intercept_sv, _, p_sv, _ = linregress(time_year, sv_y)
slope_adj, intercept_adj, _, p_adj, _ = linregress(time_year, phi_adj_y)
slope_raw, intercept_raw, _, p_raw, _ = linregress(time_year, phi_raw_y)




# ==================== 1. 自訂函數：考慮自相關的線性迴歸 (Santer et al. 2000) ====================
def linregress_eff(x, y):
  """計算線性趨勢，並根據殘差 Lag-1 自相關 (AR1) 校正有效自由度與 p-value。

  氣候學標準參考：Santer et al. (2000, JGR)
  """
  res = linregress(x, y)
  n = len(x)
  slope = res.slope
  intercept = res.intercept
  p_raw = res.pvalue

  # 1. 計算殘差 (Residuals)
  residuals = y - (slope * x + intercept)

  # 2. 計算殘差 Lag-1 自相關係數 (r1)
  e_mean = np.mean(residuals)
  r1_num = np.sum((residuals[:-1] - e_mean) * (residuals[1:] - e_mean))
  r1_den = np.sum((residuals - e_mean) ** 2)
  r1 = r1_num / r1_den if r1_den != 0 else 0.0

  # 3. 只有正自相關 (r1 > 0) 會虛增自由度，需校正；負自相關採保守原則不校正
  if r1 > 0:
    n_eff = n * (1.0 - r1) / (1.0 + r1)
    df_eff = max(n_eff - 2.0, 1.0)

    # 殘差自相關導致的標準誤膨脹係數
    se_eff = res.stderr * np.sqrt((1.0 + r1) / (1.0 - r1))
    t_stat = slope / se_eff
    # 依有效自由度重算雙尾 p-value
    p_eff = 2.0 * t.sf(np.abs(t_stat), df=df_eff)
  else:
    p_eff = p_raw
    r1 = max(r1, 0.0)
    se_eff = res.stderr
    df_eff = n - 2.0

  # [review] 95% 信賴區間半寬（與 p_eff 使用相同的有效自由度）
  linregress_eff.ci95 = t.ppf(0.975, df_eff) * se_eff

  return slope, intercept, p_eff, p_raw, r1


# ==================== 2. 年平均計算 (Yearly Mean) ====================
# 1979-2024 共 46 年，每年 6 個月 (6-11月) 取平均
time_year = np.arange(1979, 2025)

sv_y = sv850_m.reshape(-1, 6).mean(axis=1)
phi_adj_y = phi_max_adj.reshape(-1, 6).mean(axis=1)
phi_raw_y = phi_max_raw.reshape(-1, 6).mean(axis=1)

# ==================== 3. 趨勢與有效顯著性計算 ====================
# (a) WNPSHI
slope_sv, intercept_sv, p_sv_eff, p_sv_raw, r1_sv = linregress_eff(
    time_year, sv_y
)

# (b) Adjusted Phi_max
slope_adj, intercept_adj, p_adj_eff, p_adj_raw, r1_adj = linregress_eff(
    time_year, phi_adj_y
)
ci_adj = linregress_eff.ci95

# (c) Original Phi_max (ERA5)
slope_raw, intercept_raw, p_raw_eff, p_raw_raw, r1_raw = linregress_eff(
    time_year, phi_raw_y
)
ci_raw = linregress_eff.ci95

# 讀取 SHAI 資料（[review] 重新計算，真實格點面積；換成 10^6 km²）
ncfile = nc.Dataset(
    OUT_DIR + "SHAI_km2_HGT_Lon_Lat_1979_2024_monthly_hourly_adjust_mean_2004.nc"
)
SHAI_monthly = np.array(ncfile.variables["SHAI_monthly"]) / SHAI_UNIT
ncfile.close()

ncfile = nc.Dataset(
    OUT_DIR + "SHAI_km2_HGT_Lon_Lat_1979_2024_monthly_hourly_ERA5.nc"
)
SHAI_ERA5 = np.array(ncfile.variables["SHAI_monthly"]) / SHAI_UNIT
ncfile.close()

SHAI_yr = SHAI_monthly.reshape(-1, 6).mean(axis=1)
SHAI_ERA5_yr = SHAI_ERA5.reshape(-1, 6).mean(axis=1)

# ----------------- [review] (d) SHAI 1979–2024 全期趨勢與 95% CI (R3.1) -----------------
slope_all_adj, intercept_all_adj, p_all_adj_eff, p_all_adj_raw, r1_all_adj = linregress_eff(
    time_year, SHAI_yr
)
ci_all_adj = linregress_eff.ci95
slope_all_era5, intercept_all_era5, p_all_era5_eff, p_all_era5_raw, r1_all_era5 = linregress_eff(
    time_year, SHAI_ERA5_yr
)
ci_all_era5 = linregress_eff.ci95

SPLIT = ADJ_START_YEAR > 1979   # [revision] 起始年 1979：全期都有調整，不分段
if SPLIT:
    # ----------------- (d) SHAI 分段趨勢計算 -----------------
    # 1. 起始年前遮罩 (1979–起始年)
    mask_pre = time_year <= ADJ_START_YEAR
    time_pre = time_year[mask_pre]
    shai_pre = SHAI_ERA5_yr[mask_pre]  # 起始年前 Adjusted 與 ERA5 相同

    slope_pre, intercept_pre, p_pre_eff, p_pre_raw, r1_pre = linregress_eff(
        time_pre, shai_pre
    )

    # 2. 起始年後遮罩 (起始年–2024)
    mask_post = time_year >= ADJ_START_YEAR
    time_post = time_year[mask_post]
    shai_post_adj = SHAI_yr[mask_post]
    shai_post_era5 = SHAI_ERA5_yr[mask_post]

    # 起始年後 Adjusted
    (
        slope_post_adj,
        intercept_post_adj,
        p_post_adj_eff,
        p_post_adj_raw,
        r1_post_adj,
    ) = linregress_eff(time_post, shai_post_adj)

    # 起始年後 ERA5
    (
        slope_post_era5,
        intercept_post_era5,
        p_post_era5_eff,
        p_post_era5_raw,
        r1_post_era5,
    ) = linregress_eff(time_post, shai_post_era5)

# 在終端機印出完整統計表
print(f"case = {CASE}: {case_label()}")
print("=" * 85)
print(f"{'指標名稱':<25}{'斜率 (/dec)':<18}{'OLS p':<12}{'r1':<8}{'有效 p-eff'}")
print("-" * 85)
print(
    f"{'(a) WNPSHI':<25}{slope_sv * 10:<+18.2e}{p_sv_raw:<12.3e}{r1_sv:<8.2f}{p_sv_eff:<12.3e}"
)
print(
    f"{'(b) Phi_max (Adj)':<25}{slope_adj * 10:<+18.2f}{p_adj_raw:<12.3e}{r1_adj:<8.2f}{p_adj_eff:<12.3e}"
)
print(
    f"{'(c) Phi_max (ERA5)':<25}{slope_raw * 10:<+18.2f}{p_raw_raw:<12.3e}{r1_raw:<8.2f}{p_raw_eff:<12.3e}"
)
if SPLIT:
    print(
        f"{'(d) SHAI (Pre)':<25}{slope_pre * 10:<+18.2e}{p_pre_raw:<12.3e}{r1_pre:<8.2f}{p_pre_eff:<12.3e}"
    )
    print(
        f"{'(d) SHAI (Post-Adj)':<25}{slope_post_adj * 10:<+18.2e}{p_post_adj_raw:<12.3e}{r1_post_adj:<8.2f}{p_post_adj_eff:<12.3e}"
    )
    print(
        f"{'(d) SHAI (Post-ERA5)':<25}{slope_post_era5 * 10:<+18.2e}{p_post_era5_raw:<12.3e}{r1_post_era5:<8.2f}{p_post_era5_eff:<12.3e}"
    )
print("=" * 85)
print(f"Z_max trend (gpm decade^-1, 95% CI): Adjusted {slope_adj * 10:+.2f} ± {ci_adj * 10:.2f}, "
      f"ERA5 {slope_raw * 10:+.2f} ± {ci_raw * 10:.2f}")
# [review] 全期趨勢與 95% CI
print("SHAI 1979–2024 trend (10^6 km² decade^-1, 95% CI, AR1 effective dof):")
print(f"  Adjusted: {slope_all_adj * 10:+.3f} [{(slope_all_adj - ci_all_adj) * 10:+.3f}, "
      f"{(slope_all_adj + ci_all_adj) * 10:+.3f}], p_eff = {p_all_adj_eff:.3e}, r1 = {r1_all_adj:.2f}")
print(f"  ERA5    : {slope_all_era5 * 10:+.3f} [{(slope_all_era5 - ci_all_era5) * 10:+.3f}, "
      f"{(slope_all_era5 + ci_all_era5) * 10:+.3f}], p_eff = {p_all_era5_eff:.3e}, r1 = {r1_all_era5:.2f}")
print(f"  Mean SHAI 1979–2024: Adjusted {SHAI_yr.mean():.2f}, ERA5 {SHAI_ERA5_yr.mean():.2f} (10^6 km²); "
      f"domain (100–180°E, 0–50°N) ≈ 43.4")
print("=" * 85)


# ==================== 4. 繪圖 (4x1 Subplots) ====================
fig, axs = plt.subplots(4, 1, figsize=(10, 14), sharex=True)

# [revision] 圖上同時標有效自由度與 OLS 的 p 值
PEFF, POLS = r'$p_{\mathrm{eff}}$', r'$p_{\mathrm{OLS}}$'


def p_pair(p_eff, p_ols):
    """[revision] 兩種 p 值的標籤；p < 0.01 用科學記號（與 fmt_p 相同）"""
    f = lambda p: f"{p:.2f}" if p >= 0.01 else f"{p:.2e}"
    return f"{PEFF} = {f(p_eff)}, {POLS} = {f(p_ols)}"


# --- Subplot 1: (a) WNPSHI ---
axs[0].plot(
    time_year,
    sv_y,
    ".-",
    color="royalblue",
    linewidth=2,
    markersize=8,
    label=(
        f"Trend: {slope_sv * 10:+.2e} m s$^{{-1}}$ decade$^{{-1}}$ ("
        f"{p_pair(p_sv_eff, p_sv_raw)})"   # [revision]
    ),
)
axs[0].plot(
    time_year,
    time_year * slope_sv + intercept_sv,
    "--",
    color="crimson",
    linewidth=2,
)
axs[0].set_title(
    "(a) WNPSHI (850 hPa shear vorticity)", fontweight="bold", fontsize=16
)
axs[0].set_ylabel("Shear Vorticity (m s$^{-1}$)", fontsize=16)
axs[0].tick_params(axis="both", labelsize=14)
axs[0].set_ylim(top=np.nanmax(sv_y) + 0.30 * (np.nanmax(sv_y) - np.nanmin(sv_y)))   # [revision] 上方留白，避免圖例蓋住資料點
axs[0].legend(fontsize=12, loc="upper right")

# --- Subplot 2: (b) Adjusted Phi_max ---
axs[1].plot(
    time_year,
    phi_adj_y,
    ".-",
    color="darkgreen",
    linewidth=2,
    markersize=8,
    zorder=2,
)
axs[1].plot(
    time_year,
    time_year * slope_adj + intercept_adj,
    "--",
    color="crimson",
    linewidth=2,
    label=(
        f"Trend: {slope_adj * 10:+.2f} gpm decade$^{{-1}}$ ("
        f"{p_pair(p_adj_eff, p_adj_raw)})"   # [revision]
    ),
    zorder=3,
)
axs[1].set_title(
    r"(b) Central Intensity Index ($Z_{max}$) - Adjusted",
    fontweight="bold",
    fontsize=16,
)
axs[1].set_ylabel("Geopotential Height (gpm)", fontsize=16)
axs[1].tick_params(axis="both", labelsize=14)
axs[1].set_ylim(top=np.nanmax(phi_adj_y) + 0.30 * (np.nanmax(phi_adj_y) - np.nanmin(phi_adj_y)))   # [revision] 上方留白，避免圖例蓋住資料點
axs[1].legend(fontsize=12, loc="upper right")

# --- Subplot 3: (c) Original Phi_max ---
axs[2].plot(
    time_year,
    phi_raw_y,
    ".-",
    color="darkgreen",
    linewidth=2,
    markersize=8,
    zorder=2,
)
axs[2].plot(
    time_year,
    time_year * slope_raw + intercept_raw,
    "--",
    color="crimson",
    linewidth=2,
    label=(
        f"Trend: {slope_raw * 10:+.2f} gpm decade$^{{-1}}$ ("
        f"{p_pair(p_raw_eff, p_raw_raw)})"   # [revision]
    ),
    zorder=3,
)
axs[2].set_title(
    r"(c) Central Intensity Index ($Z_{max}$) - ERA5",
    fontweight="bold",
    fontsize=16,
)
axs[2].set_ylabel("Geopotential Height (gpm)", fontsize=16)
axs[2].tick_params(axis="both", labelsize=14)
axs[2].set_ylim(top=np.nanmax(phi_raw_y) + 0.30 * (np.nanmax(phi_raw_y) - np.nanmin(phi_raw_y)))   # [revision] 上方留白，避免圖例蓋住資料點
axs[2].legend(fontsize=12, loc="upper right")

# --- Subplot 4: (d) SHAI ---
# 1. 繪製兩條數據折線
axs[3].plot(
    time_year,
    SHAI_yr,
    ".-",
    color="royalblue",
    linewidth=2,
    markersize=8,
    zorder=2,
)
axs[3].plot(
    time_year,
    SHAI_ERA5_yr,
    ".-",
    color="crimson",
    linewidth=2,
    markersize=8,
    zorder=2,
)

def fmt_p(p):
    """[review] p 值格式：p < 0.01 用科學記號，避免顯示成 0.00"""
    return f"{p:.2f}" if p >= 0.01 else f"{p:.2e}"


if SPLIT:
    # 2. 加入起始年分界垂直參考線
    axs[3].axvline(ADJ_START_YEAR, color="gray", linestyle=":", linewidth=1.5, alpha=0.8)

    # 3. 繪製起始年前的共同趨勢線
    axs[3].plot(
        time_pre,
        time_pre * slope_pre + intercept_pre,
        "--",
        color="dimgray",
        linewidth=2,
        zorder=3,
        label=(
            f"1979–{ADJ_START_YEAR}: {slope_pre * 10:+.2f} $\\times$10$^{{6}}$ km$^{{2}}$ decade$^{{-1}}$ ("
            f"{p_pair(p_pre_eff, p_pre_raw)})"   # [revision]
        ),
    )

    # 4. 繪製起始年後的兩條趨勢線
    axs[3].plot(
        time_post,
        time_post * slope_post_adj + intercept_post_adj,
        "--",
        color="darkblue",
        linewidth=2.5,
        zorder=3,
        label=(
            f"{ADJ_START_YEAR}–2024 (Adj): {slope_post_adj * 10:+.2f} $\\times$10$^{{6}}$ km$^{{2}}$"
            f" decade$^{{-1}}$ ({p_pair(p_post_adj_eff, p_post_adj_raw)})"   # [revision]
        ),
    )
    axs[3].plot(
        time_post,
        time_post * slope_post_era5 + intercept_post_era5,
        "--",
        color="firebrick",
        linewidth=2.5,
        zorder=3,
        label=(
            f"{ADJ_START_YEAR}–2024 (ERA5): {slope_post_era5 * 10:+.2f} $\\times$10$^{{6}}$ km$^{{2}}$"
            f" decade$^{{-1}}$ ({p_pair(p_post_era5_eff, p_post_era5_raw)})"   # [revision]
        ),
    )

# 5. [review] 1979–2024 全期趨勢（含 95% CI；R3.1）
axs[3].plot(
    time_year,
    time_year * slope_all_adj + intercept_all_adj,
    ":" if SPLIT else "--",
    color="darkblue",
    linewidth=2,
    zorder=3,
    label=(
        f"1979–2024 (Adj): {slope_all_adj * 10:+.2f} ± {ci_all_adj * 10:.2f}"
        f" $\\times$10$^{{6}}$ km$^{{2}}$ decade$^{{-1}}$ ({p_pair(p_all_adj_eff, p_all_adj_raw)})"   # [revision]
    ),
)
axs[3].plot(
    time_year,
    time_year * slope_all_era5 + intercept_all_era5,
    ":" if SPLIT else "--",
    color="firebrick",
    linewidth=2,
    zorder=3,
    label=(
        f"1979–2024 (ERA5): {slope_all_era5 * 10:+.2f} ± {ci_all_era5 * 10:.2f}"
        f" $\\times$10$^{{6}}$ km$^{{2}}$ decade$^{{-1}}$ ({p_pair(p_all_era5_eff, p_all_era5_raw)})"   # [revision]
    ),
)

axs[3].set_title(
    r"(d) SHAI",
    fontweight="bold",
    fontsize=16,
)
axs[3].set_xlim(1979, 2024)
axs[3].set_xticks(np.linspace(1979, 2024, 10))
axs[3].set_xlabel("Year", fontsize=16)
axs[3].set_ylabel("SHAI (10$^{6}$ km$^{2}$)", fontsize=16)   # [review]
axs[3].tick_params(axis="both", labelsize=14)

# 圖例置於左上角
axs[3].legend(fontsize=9, loc="upper left", framealpha=0.9)

plt.tight_layout()
plt.savefig(OUT_DIR + "Figure2.png", dpi=600)   # [review]
np.savez(OUT_DIR + "Figure2_series.npz", time_year=time_year, sv_y=sv_y, phi_adj_y=phi_adj_y,
         phi_raw_y=phi_raw_y, SHAI_yr=SHAI_yr, SHAI_ERA5_yr=SHAI_ERA5_yr)   # [revision] 比較圖用
