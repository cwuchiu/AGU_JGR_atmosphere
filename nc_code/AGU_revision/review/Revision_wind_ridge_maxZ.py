#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[revision] 整個 WNP 的風場脊線：同一經度有多個 u500 = 0 交點時取 Z500 最高的交點 (2026-12-06)

Revision_hourly_configs.py 的風場脊線在同一經度有多個交點（u500 由負轉非負、∂u/∂y > 0）時取 ∂u/∂y 最大者。
逐時資料中 5–45°N 常有多個交點（測試月份約 50–65% 的時間與經度），∂u/∂y 最大的交點有 28–54% 離月平均場的
脊線超過 5°（受颱風、槽脊等短期系統影響）。這裡改取交點處 Z500 最高者，即副高位勢高度脊上的交點：
  ridge_wnp   100–180°E、5–45°N；交點上下兩列都在 Z500 − offset >= 門檻內；經度平均（略過沒有脊線的經度）
  ridge_w110  同上，只取 110–150°E
  另算不設門檻（不限 5880）的版本，與調整量無關（config = 'no threshold'）
逐時 → 月平均（略過沒有脊線的小時）；另由月平均場（Z500、u500 的月平均）求得逐月脊線。
版本：ERA5、paper、adj2004、adj1992、adj1979（compare_configs.py）。
用法：REV_NPROC=24 python Revision_wind_ridge_maxZ.py
輸出：compare/Revision_wind_ridge_WNP_maxZ.nc、Revision_wind_ridge_maxZ.txt、Revision_wind_ridge_maxZ.png
"""
import os
import sys
import warnings

os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np  # noqa: E402
import netCDF4 as nc  # noqa: E402
from multiprocessing import Pool  # noqa: E402

sys.path.insert(0, '/Dellwork4/cwuchiu/AGU_revision/review')
import review_base as ru  # noqa: E402
import compare_configs as cc  # noqa: E402

N_WORKERS = min(int(os.environ.get('REV_NPROC', '24')), 32)
OUT = cc.OUT
NC_OUT = OUT + 'Revision_wind_ridge_WNP_maxZ.nc'
CFGS = ['ERA5', 'paper', 'adj2004', 'adj1992', 'adj1979', 'adj1979bic']
NAMES = ['no threshold'] + CFGS
OFF, THR, INFO, _ = cc.build()
OFF_ARR = np.stack([OFF[c] for c in CFGS]).astype(np.float32)
THR_ARR = np.array([THR[c] for c in CFGS], dtype=np.float32)
STARTS, LENGTHS = ru.hourly_month_starts()
NT = int(LENGTHS.sum())
LON = np.asarray(ru.LON, float)
NLON = len(LON)
LA = ru.LAT[::-1].astype(np.float32)                 # 由南往北
LA0, LA1 = LA[:-1], LA[1:]
ROWS = (LA0 >= 5.0) & (LA1 <= 45.0)
BANDS = {'wnp': np.ones(NLON, bool), 'w110': (LON >= 110) & (LON <= 150)}
HGT_SCALE = np.float32(ru.HGT_SCALE)


def ridge_fields(Z, U, idx):
    """Z、U: (T, nlat, nlon)，緯度由北往南；idx：月份索引（取該月的調整量）。
    回傳 (版本數 + 1, T, nlon) 各經度的脊線緯度（取 Z 最高的交點）"""
    zz, uu = Z[:, ::-1, :], U[:, ::-1, :]
    u0, u1 = uu[:, :-1, :], uu[:, 1:, :]
    z0, z1 = zz[:, :-1, :], zz[:, 1:, :]
    cross = (u0 < 0) & (u1 >= 0) & ROWS[None, :, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        w = np.where(cross, -u0 / (u1 - u0), 0.0).astype(np.float32)
    latc = LA0[None, :, None] + w * (LA1 - LA0)[None, :, None]
    zc = np.where(cross, z0 + w * (z1 - z0), -np.inf)
    zlow = np.minimum(z0, z1)

    def pick(ok):
        sc = np.where(ok, zc, -np.inf)
        k = sc.argmax(axis=1)[:, None, :]
        has = np.isfinite(np.take_along_axis(sc, k, axis=1)[:, 0, :])
        return np.where(has, np.take_along_axis(latc, k, axis=1)[:, 0, :], np.nan).astype(np.float32)

    out = [pick(cross)]
    for off, thr in zip(OFF_ARR[:, idx], THR_ARR):
        out.append(pick(cross & (zlow - off >= thr)))
    return np.stack(out)


def band_means(col):
    """col: (n, T, nlon) → (n, 2, T)"""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.stack([np.nanmean(col[:, :, b], axis=2) for b in BANDS.values()], axis=1)


def month_worker(idx):
    s0, nh = int(STARTS[idx]), int(LENGTHS[idx])
    with nc.Dataset(ru.TV_FILE) as d:
        Z = np.asarray(d.variables['hgt500'][s0:s0 + nh], dtype=np.float32) * HGT_SCALE
    with nc.Dataset(ru.UV500_FILE) as d:
        U = np.asarray(d.variables['U'][s0:s0 + nh], dtype=np.float32)
    col = ridge_fields(Z, U, idx)                             # (6, nh, nlon)
    colm = ridge_fields(Z.mean(axis=0)[None], U.mean(axis=0)[None], idx)[:, 0]     # (6, nlon)
    hb = band_means(col)                                      # (6, 2, nh)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mb = np.nanmean(hb, axis=2)                           # (6, 2)
        lon_m = np.nanmean(col, axis=1)                       # (6, nlon)
        fb = np.stack([np.nanmean(colm[:, b], axis=1) for b in BANDS.values()], axis=1)   # (6, 2)
        miss = np.mean(~np.isfinite(hb), axis=2)              # (6, 2) 沒有脊線的時數比例
    return idx, hb.astype(np.float32), mb, lon_m.astype(np.float32), fb, colm.astype(np.float32), miss


def time_stamps():
    out = []
    for y in ru.YEARS:
        for m in ru.MONTHS:
            for dd in range(1, ru.DAYS_IN_MONTH[m] + 1):
                for hh in range(24):
                    out.append(((y * 100 + m) * 100 + dd) * 100 + hh)
    return np.array(out, dtype=np.int64)


def trend_txt(y):
    s, _, p, ci = ru.trend_eff(ru.YEARS, y)
    return f'{s * 10:+.3f} ± {ci * 10:.3f} (p={p:.2g}){"*" if p < 0.05 else " "}'


if __name__ == '__main__':
    n = len(NAMES)
    HB = np.full((n, 2, NT), np.nan, dtype=np.float32)
    MB = np.full((ru.NM, n, 2), np.nan)
    LONM = np.full((n, ru.NM, NLON), np.nan, dtype=np.float32)
    FB = np.full((ru.NM, n, 2), np.nan)
    LONF = np.full((n, ru.NM, NLON), np.nan, dtype=np.float32)
    MISS = np.full((ru.NM, n, 2), np.nan)
    with Pool(N_WORKERS) as pool:
        for k, (i, hb, mb, lm, fb, cm, ms) in enumerate(pool.imap_unordered(month_worker, range(ru.NM), chunksize=1)):
            HB[:, :, STARTS[i]:STARTS[i] + LENGTHS[i]] = hb
            MB[i], LONM[:, i], FB[i], LONF[:, i], MISS[i] = mb, lm, fb, cm, ms
            if (k + 1) % 23 == 0:
                print(f'{k + 1}/{ru.NM} months', flush=True)

    with nc.Dataset(NC_OUT, 'w', format='NETCDF4') as d:
        d.createDimension('config', n)
        d.createDimension('time', NT)
        d.createDimension('month', ru.NM)
        d.createDimension('lon', NLON)
        v = d.createVariable('time', 'i8', ('time',))
        v[:] = time_stamps()
        v.long_name = 'YYYYMMDDHH (UTC), Jun-Nov 1979-2024'
        d.createVariable('year', 'i4', ('month',))[:] = np.repeat(ru.YEARS, 6)
        d.createVariable('calendar_month', 'i4', ('month',))[:] = np.tile(ru.MONTHS, ru.NY)
        v = d.createVariable('lon', 'f4', ('lon',))
        v[:] = LON
        v.units = 'degrees_east'
        v = d.createVariable('threshold', 'f8', ('config',))
        v[:] = np.r_[np.nan, THR_ARR]
        v.units = 'gpm'
        v = d.createVariable('offset_gpm', 'f4', ('config', 'month'))
        v[:] = np.vstack([np.zeros((1, ru.NM), np.float32), OFF_ARR])
        rule = ('u500 = 0 with du/dy > 0 (u < 0 to the south, u >= 0 to the north), 5-45N; where a longitude has '
                'several crossings, the one with the highest Z500; inside Z500 - offset >= threshold (both adjacent '
                'rows) except for config "no threshold"')
        for j, b in enumerate(BANDS):
            lon_txt = '100-180E' if b == 'wnp' else '110-150E'
            v = d.createVariable(f'ridge_{b}_hourly', 'f4', ('config', 'time'), zlib=True, complevel=4)
            v[:] = HB[:, j]
            v.units = 'degrees_north'
            v.description = f'{rule}; mean over the longitudes {lon_txt} that have a ridge; NaN when none'
            v = d.createVariable(f'ridge_{b}_monthly', 'f4', ('config', 'month'))
            v[:] = MB[:, :, j].T
            v.units = 'degrees_north'
            v.description = 'monthly mean of the hourly series (hours without a ridge excluded)'
            v = d.createVariable(f'ridge_{b}_monthly_field', 'f4', ('config', 'month'))
            v[:] = FB[:, :, j].T
            v.units = 'degrees_north'
            v.description = 'same rule applied to the monthly-mean Z500 - offset and u500'
            v = d.createVariable(f'no_ridge_{b}_monthly', 'f4', ('config', 'month'))
            v[:] = MISS[:, :, j].T
            v.description = 'fraction of hours without any ridge in the band'
        v = d.createVariable('ridge_lon_monthly', 'f4', ('config', 'month', 'lon'), zlib=True)
        v[:] = LONM
        v.units = 'degrees_north'
        v.description = 'per-longitude ridge latitude, monthly mean of the hourly values (NaN: no ridge that month)'
        v = d.createVariable('ridge_lon_monthly_field', 'f4', ('config', 'month', 'lon'), zlib=True)
        v[:] = LONF
        v.units = 'degrees_north'
        v.description = 'per-longitude ridge latitude from the monthly-mean fields'
        d.configs = ','.join(NAMES)
        d.gravity_for_gpm = 9.8
        d.note = ('Hourly ERA5 Z500 (Tvbar_hourly.nc, z/9.8) and u500 (UV_hourly_500.nc). Crossing rule differs from '
                  'Revision_wind_ridge_WNP.nc (largest du/dy there).')
    print('saved', NC_OUT, flush=True)

    # ---------- 趨勢 ----------
    H = np.load(OUT + 'Revision_hourly_configs.npz')
    hc, hk = list(H['cfg']), list(H['keys'])
    lines = ['Wind ridge over the WNP: u500 = 0 (∂u/∂y > 0, 5–45°N), crossing with the highest Z500 where there are '
             'several; trend 1979–2024 per decade ± 95% CI (effective-dof p; * p < 0.05)',
             'hourly → monthly (hours without a ridge skipped) → Jun–Nov; "monthly field" = same rule on the monthly-mean '
             'fields; "largest ∂u/∂y" = Revision_hourly_configs.py (inside the threshold only)', '']
    hdr = f"{'version':<14}{'band':<10}{'max-Z, hourly':>30}{'max-Z, monthly field':>30}{'largest ∂u/∂y, hourly':>30}" \
          f"{'largest ∂u/∂y, monthly f.':>30}{'mean (max-Z hourly)':>21}{'no-ridge hours':>16}"
    lines.append(hdr)
    for i, name in enumerate(NAMES):
        for j, b in enumerate(BANDS):
            yh = ru.yearly_mean(MB[:, i, j])
            yf = ru.yearly_mean(FB[:, i, j])
            if name in hc:
                kh = 'ridge_wnp' if b == 'wnp' else 'ridge_w110'
                old_h = trend_txt(ru.yearly_mean(H['S'][:, hc.index(name), hk.index(kh)]))
                old_f = trend_txt(ru.yearly_mean(H['S'][:, hc.index(name), hk.index(kh + '_mf')]))
            else:
                old_h = old_f = '-'
            band = '100–180°E' if b == 'wnp' else '110–150°E'
            lines.append(f'{name:<14}{band:<10}{trend_txt(yh):>30}{trend_txt(yf):>30}{old_h:>30}{old_f:>30}'
                         f'{np.nanmean(yh):>19.2f}°N{np.nanmean(MISS[:, i, j]) * 100:>15.2f}%')
    lines.append('')
    lines.append('Per-longitude trend of the max-Z wind ridge (hourly-based, ° per decade, * p < 0.05)')
    jj = [int(np.argmin(np.abs(LON - v))) for v in range(100, 181, 10)]
    lines.append(f"{'version':<14}" + ''.join(f'{LON[j]:>9.0f}' for j in jj))
    for i, name in enumerate(NAMES):
        y = ru.yearly_mean(LONM[i])
        row = f'{name:<14}'
        for j in jj:
            if np.isfinite(y[:, j]).sum() >= 30:
                s, _, p, _ = ru.trend_eff(ru.YEARS, y[:, j])
                row += f'{s * 10:>+8.2f}{"*" if p < 0.05 else " "}'
            else:
                row += f'{"-":>9}'
        lines.append(row)
    lines.append('')
    gp = {c: ru.yearly_mean(H['S'][:, hc.index(c), hk.index('ridge_gph')]) for c in CFGS}
    lines.append('Yearly correlation of the max-Z wind ridge (100–180°E, hourly-based) with the GPH ridge (paper '
                 'algorithm), r (detrended r)')
    for i, name in enumerate(CFGS, start=1):
        a = ru.yearly_mean(MB[:, i, 0])
        r1, _ = ru.corr(a, gp[name])
        r2, _ = ru.corr(a, gp[name], detrend=True)
        lines.append(f'  {name:<10} {r1:.2f} ({r2:.2f})')
    txt = '\n'.join(lines)
    print(txt)
    with open(OUT + 'Revision_wind_ridge_maxZ.txt', 'w') as f:
        f.write(txt + '\n')

    # ---------- 圖 ----------
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    col = {'no threshold': 'gray', **cc.COL}
    fig, axs = plt.subplots(1, 2, figsize=(20, 7))
    ax = axs[0]
    for i, name in enumerate(NAMES):
        y = ru.yearly_mean(MB[:, i, 0])
        s, b0, p, ci = ru.trend_eff(ru.YEARS, y)
        lab = cc.short(name, INFO) if name in CFGS else name
        ax.plot(ru.YEARS, y, '-o', ms=2.5, lw=1.4, color=col[name],
                label=f'{lab}: {s * 10:+.2f} ± {ci * 10:.2f} /10 yr (p={p:.2g})')
        ax.plot(ru.YEARS, s * ru.YEARS + b0, '--', lw=1.0, color=col[name])
    ax.set_xlim(1979, 2024)
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel('Latitude (°N)', fontsize=12)
    ax.grid(ls=':', alpha=0.6)
    ax.legend(fontsize=9, loc='upper left')
    ax.set_title('(a) Wind ridge 100–180°E (u500 = 0, crossing with the highest Z500), hourly → Jun–Nov',
                 fontsize=12, fontweight='bold', loc='left')
    ax = axs[1]
    for i, name in enumerate(NAMES):
        y = ru.yearly_mean(LONM[i])
        s = np.full(NLON, np.nan)
        pv = np.full(NLON, np.nan)
        for j in range(NLON):
            if np.isfinite(y[:, j]).sum() >= 30:
                s_, _, p_, _ = ru.trend_eff(ru.YEARS, y[:, j])
                s[j], pv[j] = s_ * 10, p_
        ax.plot(LON, s, '-', color=col[name], lw=2.0 if i == 0 else 1.3,
                label=cc.short(name, INFO) if name in CFGS else name)
        sig = pv < 0.05
        ax.plot(LON[sig], s[sig], '.', color=col[name], ms=4)
    ax.axhline(0, color='k', lw=0.8)
    for xv in (110, 150):
        ax.axvline(xv, color='k', ls=':', lw=1.0)
    ax.set_xlim(100, 180)
    ax.set_xlabel('Longitude (°E)', fontsize=12)
    ax.set_ylabel('Ridge-latitude trend (° decade$^{-1}$)', fontsize=12)
    ax.grid(ls=':', alpha=0.6)
    ax.legend(fontsize=9)
    ax.set_title('(b) Trend at each longitude (hourly-based; dots p < 0.05)', fontsize=12, fontweight='bold',
                 loc='left')
    plt.tight_layout()
    plt.savefig(OUT + 'Revision_wind_ridge_maxZ.png', dpi=200, bbox_inches='tight')
    plt.close()
    print('saved', OUT + 'Revision_wind_ridge_maxZ.png')
