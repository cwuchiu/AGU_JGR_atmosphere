# -*- coding: utf-8 -*-
"""[revision 第二版] compare/ 各分析共用的版本清單 (2026-12-06)

g0 = 9.8（Z500 = z/9.8），WNPSH 範圍一律用「Z500 − offset[m] >= thr」。offset 每個月是一個常數，在空間上均勻。

  Tv 調整
    ERA5      不調整
    paper     論文設定：2004–2024 擬合、4 階、區域平均不加權、ref = fit[0]（AGU_revision/paper/fit_curve.nc）
    paper_w   同 paper，但區域平均用 cos(lat) 面積加權（AGU_review/fit_curve_deg4_2004.nc，area_weighted = 1）；
              與 paper 比較即為「擬合時是否加權」的影響
    adj2004   2004–2024、AIC 在 1–8 階中選階（5 階）、面積加權、ref = 2004 年 6–11 月觀測平均
    adj1992   1992–2024、固定 21 階（高階的敏感度比較）、面積加權、ref = 1992 年 6–11 月觀測平均
    adj1979   1979–2024、固定 13 階（高階的敏感度比較）、面積加權、ref = 1979 年 6–11 月觀測平均
    adj1979bic  [主要版本 MAIN] 同 adj1979，但階數以 AIC 在 1–8 階中選擇（6 階）；名稱沿用第三版的代號
  eddy（背景 = 月平均 z500 的全緯圈平均，AGU_review/review_analyses/cache_westward_indices.npz；
        該檔為 z/9.80665，乘上 9.80665/9.8 換成 z/9.8）
    W&W-type eddy       Z − (B − B̄) >= 5880，B = 0–40°N 全緯圈平均
    He-type eddy        Z − B >= 0，等同 Z − (B − B̄) >= B̄
    Tropical-relative   Z − (T − T̄) >= 5880，T = 20°S–20°N 全緯圈平均
"""
import sys
import numpy as np
import netCDF4 as nc

sys.path.insert(0, '/Dellwork4/cwuchiu/AGU_revision/review')
import review_base as ru  # noqa: E402
import revision_config as rc  # noqa: E402

REV = rc.BASE_DIR
OUT = REV + 'compare/'
TV_CASES = ['paper', 'adj2004', 'adj1992', 'adj1979', 'adj1979bic']   # run_revision_pipeline.sh 產生的設定
CFG_TV = ['ERA5', 'paper', 'paper_w', 'adj2004', 'adj1992', 'adj1979', 'adj1979bic']
CFG_EDDY = ['W&W-type eddy', 'He-type eddy', 'Tropical-relative']
CFG = CFG_TV + CFG_EDDY
CFG_MAIN = ['ERA5', 'paper', 'adj2004', 'adj1992', 'adj1979', 'adj1979bic']   # 時間序列圖只畫這幾條
ADJ = ['adj2004', 'adj1992', 'adj1979', 'adj1979bic']
MAIN = 'adj1979bic'                                             # 主要版本（1979 起、AIC 在 1–8 階中選階）
PAPER_W_FIT = rc.REVIEW_DIR + 'fit_curve_deg4_2004.nc'
EDDY_CACHE = rc.REVIEW_DIR + 'review_analyses/cache_westward_indices.npz'
COL = {'ERA5': 'k', 'paper': 'tab:red', 'paper_w': 'tab:pink', 'adj2004': 'darkorange', 'adj1992': 'tab:olive',
       'adj1979': 'tab:blue', 'adj1979bic': 'navy', 'W&W-type eddy': 'tab:green', 'He-type eddy': 'tab:purple',
       'Tropical-relative': 'tab:brown'}
MK = {'ERA5': '^', 'paper': 'D', 'paper_w': 'd', 'adj2004': 'o', 'adj1992': 'P', 'adj1979': 's', 'adj1979bic': 'X',
      'W&W-type eddy': 'v', 'He-type eddy': '<', 'Tropical-relative': '>'}


def load_tv_case(case):
    """AGU_revision/<case>/fit_curve.nc：調整量、擬合曲線、Tv 距平、ref、階數、起始年"""
    with nc.Dataset(REV + case + '/fit_curve.nc') as f:
        assert abs(float(f.g0) - rc.G0) < 1e-9, (case, f.g0)
        return dict(off=np.asarray(f.variables['offset_gpm'][:], float),
                    fit=np.asarray(f.variables['fit_curve'][:], float),
                    tv=np.asarray(f.variables['Tvbar_anomaly_domain_mean'][:], float),
                    ref=float(f.ref_K), deg=int(f.best_degree), start=int(f.adj_start_year))


def build():
    """回傳 (offsets, thresholds, info, desc)：offsets[name] (276,) gpm；thresholds[name] gpm"""
    info = {c: load_tv_case(c) for c in TV_CASES}
    off = {'ERA5': np.zeros(ru.NM)}
    for c in TV_CASES:
        off[c] = info[c]['off']
    off['paper_w'] = np.asarray(ru.monthly_offsets(PAPER_W_FIT), float)
    with np.load(EDDY_CACHE) as z:
        B = np.asarray(z['B500'], float) * rc.REVIEW_TO_REV
        T = np.asarray(z['T500'], float) * rc.REVIEW_TO_REV
    assert B.shape == (ru.NM,) and T.shape == (ru.NM,)
    b_mean, t_mean = float(B.mean()), float(T.mean())
    off['W&W-type eddy'] = B - b_mean
    off['He-type eddy'] = B - b_mean
    off['Tropical-relative'] = T - t_mean
    thr = {c: rc.THRESHOLD for c in CFG}
    thr['He-type eddy'] = b_mean
    d = {c: info[c]['deg'] for c in TV_CASES}
    desc = {'ERA5': 'ERA5 (no adjustment)',
            'paper': f"paper: 2004–2024 fit, deg {d['paper']}, unweighted, ref = fit[0]",
            'paper_w': 'paper_w: as paper but area-weighted domain mean',
            'adj2004': f"2004–2024 fit, deg {d['adj2004']} (AIC 1–{rc.MAX_DEGREE}), area-weighted, ref = obs Jun–Nov 2004",
            'adj1992': f"1992–2024 fit, deg {d['adj1992']} (fixed), area-weighted, ref = obs Jun–Nov 1992",
            'adj1979': f"1979–2024 fit, deg {d['adj1979']} (fixed), area-weighted, ref = obs Jun–Nov 1979",
            'adj1979bic': f"1979–2024 fit, deg {d['adj1979bic']} (AIC 1–{rc.MAX_DEGREE}), area-weighted, ref = obs Jun–Nov 1979",
            'W&W-type eddy': 'Z − Δ[Z]0–40°N ≥ 5880 (monthly zonal-mean background)',
            'He-type eddy': f'Z − [Z]0–40°N ≥ 0 (threshold B̄ = {b_mean:.1f} gpm)',
            'Tropical-relative': 'Z − Δ[Z]20°S–20°N ≥ 5880 (monthly zonal-mean background)'}
    return off, thr, info, desc


def short(c, info):
    """圖例用的短名稱（修訂版設定附上階數）"""
    return f"{c} (deg {info[c]['deg']})" if c in ADJ else c
