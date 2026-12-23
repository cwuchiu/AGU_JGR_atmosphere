# -*- coding: utf-8 -*-
"""[revision] 修訂版共用設定 (2026-12-06；同日第二版見下方「第二版」)

以環境變數 REV_CASE 選擇調整方式（預設 adj2004）：
  paper    論文原設定：Tv 距平以 2004–2024 JJASON 擬合，4 階，區域平均不加權；ref = fit[0]；2004 年 6 月起調整
  adj2004  [對照版本] Tv 距平以 2004–2024 JJASON 擬合，階數以 AIC 在 1–8 階中選擇（5 階），
           cos(lat) 面積加權的區域平均；2004 年 6 月起調整；
           基準 ref = 2004 年 6–11 月「觀測」（未擬合）面積加權 Tv 距平的平均
  adj1992  Tv 距平以 1992–2024 JJASON 擬合，固定 21 階（高階的敏感度比較），面積加權；1992 年 6 月起調整；
           基準 ref = 1992 年 6–11 月觀測面積加權 Tv 距平的平均
  adj1979  Tv 距平以 1979–2024 JJASON 擬合，固定 13 階（高階的敏感度比較），面積加權；每個月都調整；
           基準 ref = 1979 年 6–11 月觀測面積加權 Tv 距平的平均
  adj1979bic  [主要版本] 同 adj1979，但階數以 AIC 在 1–8 階中選擇（6 階）。
           名稱沿用第三版的代號（當時以 BIC 在 1–25 階中選階，同樣是 6 階），資料夾與下游檔名不變
調整量 offset[m] = 20.3 × (fit[m] − ref)（gpm），每個月在空間上均勻地從 Z500 扣掉；起始年之前為 0
（起始年本身要調整：offset 從起始年 6 月開始，即 year >= 起始年）。
offset 由 Tvbar_polynomial_fit.py 算好存在 fit_curve.nc 的 offset_gpm（276 個月，1979–2024 JJASON），
下游腳本一律讀這個變數，不再各自計算。

第二版（2026-12-06）：
  * g0 = 9.8 m s^-2：Z500 = z/9.8。逐時檔 Tvbar_hourly.nc 的 hgt500 本來就是 z/9.8，直接使用（HGT_SCALE = 1）；
    AGU_review 以 g0 = 9.80665 算的月平均位勢高度（z/9.80665）乘上 REVIEW_TO_REV = 9.80665/9.8 換算
  * WNPSH 範圍：Z500 − offset >= 5880 gpm（原本 > 5880）
  * 1979 與 1992 起的擬合，階數以 AIC 在 1–25 階中選擇（MAX_DEGREE）；2004 起維持 5 階
其他修正（沿用 AGU_review）：SHAI 用真實格點面積、駛流層 300–850 hPa。

第三版（2026-12-07）：
  * 新增 adj1979bic：1979 起、階數以月資料 BIC 選擇。AIC 的懲罰項較輕（每個參數 2），在 1979–2024 的 276 個月
    選到 13 階；BIC 的懲罰項為 ln(n)（= 5.6），選到 6 階。主要版本改用 adj1979bic，adj2004（5 階，
    2004–2024 月資料的 BIC 也選 5 階）作為對照；paper、adj1992、adj1979 保留作為敏感度比較

第四版（2026-12-07）：
  * 選階準則統一為月資料的 AIC，只測試 1–8 階（MAX_DEGREE = 8）：
    1979–2024 擬合（adj1979bic）為 6 階、2004–2024 擬合（adj2004）為 5 階，與第三版使用的階數相同，
    所以 fit_curve.nc 的擬合曲線與調整量不變，下游的結果都不需要重算
  * adj1979（13 階）與 adj1992（21 階）是第二版以 AIC 在 1–25 階中選到的階數，改為固定階數，
    保留作為高階的敏感度比較（輸出不變）
  * 測試的階數上限會改變 AIC 選到的階數（compare/Revision_main_checks.txt 第 1 節）：
    1979–2024 擬合在上限 6–8 階時為 6 階、9 階時為 9 階、10–12 階時為 10 階、13 階以上為 13 階；
    2004–2024 擬合在上限 5–10 階時為 5 階、11–16 階時為 11 階、17 階以上為 17 階
"""
import os
import numpy as np

BASE_DIR = '/Dellwork4/cwuchiu/AGU_revision/'
COMMON_DIR = BASE_DIR + 'common/'            # 與調整方式無關、各設定共用的中間檔
REVIEW_DIR = '/Dellwork4/cwuchiu/AGU_review/'  # 已完成、與調整無關的圖與分析（唯讀）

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
AREA_WEIGHT = CFG['area_weight']
REF_MODE = CFG['ref']
MAX_DEGREE = 8                              # AIC 選階時測試的最高階數（1–8 階）
THRESHOLD = 5880.0                          # WNPSH：Z500 − offset >= THRESHOLD
COEF_HYPSO = 20.3                           # Rd/g0 × ln(1000/500) = 287.05/9.8 × 0.693 ≈ 20.30 m K^-1
G0 = 9.8
HGT_SCALE = 9.8 / G0                        # Tvbar_hourly.nc 的 hgt500 = z/9.8 → z/g0（g0 = 9.8 時為 1）
G0_REVIEW = 9.80665                         # AGU_review 月平均位勢高度檔所用的 g0
REVIEW_TO_REV = G0_REVIEW / G0              # z/9.80665 → z/9.8
YEARS = np.arange(1979, 2025)
NM = 276
DAYS_IN_MONTH = {6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30}

# 平行進程數與 CPU 範圍：四種設定同時執行時各用 8 核（合計 32 核）
N_WORKERS = int(os.environ.get('REV_NPROC', '6'))
NCPU_BLOCK = int(os.environ.get('REV_NCPU', '8'))
CPU_OFFSET = int(os.environ.get('REV_CPU_OFFSET',
                                {'paper': 0, 'adj2004': 8, 'adj1992': 16, 'adj1979': 24}.get(CASE, 0)))


def month_index(year, month):
    return (int(year) - 1979) * 6 + int(month) - 6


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


def offset_gpm(year, month):
    return float(offsets_monthly()[month_index(year, month)])


def offsets_hourly():
    """每個小時的調整量 (gpm)，長度 202032"""
    off = offsets_monthly()
    return np.concatenate([np.full(DAYS_IN_MONTH[6 + k % 6] * 24, off[k], dtype=np.float32) for k in range(NM)])


def pin_cpus(n=None):
    """把行程限制在本設定的 CPU 範圍內（CPU_OFFSET 起 NCPU_BLOCK 核；各設定同時執行時不互搶）"""
    try:
        os.sched_setaffinity(0, set(range(CPU_OFFSET, CPU_OFFSET + NCPU_BLOCK)))
    except (AttributeError, OSError):
        pass
