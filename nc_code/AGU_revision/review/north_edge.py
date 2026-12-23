# -*- coding: utf-8 -*-
"""
[revision] 北緣的共用讀取函式 (2026-12-06)

北緣 = 所有 >= 門檻格點中最北的格點（論文原定義，包含與主區塊不相連的區塊）。
數值由 Revision_north_allcells.py 產生（compare/Revision_north_allcells.npz）；各分析腳本以 monthly() 讀取，
取代 review_base.region_stats 的主區塊北緣。西緣與 Eq. 7 重心仍用主區塊。
[第二版] (2026-12-06)：g0 = 9.8、門檻 >=；版本清單見 compare_configs.py（含 paper_w、adj1992 與三種 eddy 版本）
"""
import numpy as np

NPZ = '/Dellwork4/cwuchiu/AGU_revision/compare/Revision_north_allcells.npz'


def monthly(name, thr=None):
    """name：compare_configs.CFG 中的版本；thr：門檻 (gpm)，不給時用該版本的門檻（He-type eddy 為 B̄，其餘 5880），
    可用的門檻為該版本門檻 ± 0、10、20 gpm。回傳 1979–2024 年 6–11 月的月平均北緣（276,）"""
    with np.load(NPZ) as z:
        cfg = [str(c) for c in z['cfg']]
        if name not in cfg:
            raise KeyError(name)
        ic = cfg.index(name)
        base = float(z['base_thr'][ic])
        dthr = np.asarray(z['dthr'], dtype=float)
        dt = 0.0 if thr is None else float(thr) - base
        it = int(np.argmin(np.abs(dthr - dt)))
        if abs(dthr[it] - dt) > 1e-3:
            raise ValueError(f'north edge of {name} not available for threshold {thr}')
        return np.asarray(z['north_monthly'][ic, it], dtype=float)
