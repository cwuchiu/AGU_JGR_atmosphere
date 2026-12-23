# -*- coding: utf-8 -*-
"""
Fields of Figure 7 and Figure S11 with type frequencies from the TC-present time steps
  frequencies from compare/Revision_type_freq_TC_time.npz (check_type_freq_TC_time.py):
    A every Jun-Nov hour, months weighted (as A1_WNPSH_types.py)
    B TC hours only, proportion of each month, months weighted
    C TC hours only, proportion of the year
  regression, smoothing, WPG part and DGPI factors as in AGU-response-final-261213/figures_python/data/A1_WNPSH_types.py
Output: compare/Revision_type_freq_TC_time_maps.npz, .txt
"""
import warnings
from multiprocessing import Pool

import numpy as np
import netCDF4 as nc
from scipy.ndimage import gaussian_filter

DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'
CMP = '/Dellwork4/cwuchiu/AGU_revision/compare/'
ERA5_W_MONTHLY = '/Dellwork5/cwuchiu/SH/Monthly_W_1979-2024_pre.nc'
ERA5_SFC_MONTHLY = '/Dellwork5/cwuchiu/SH/Monthly_1979-2024_sfc.nc'
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
LON2D, LAT2D = np.meshgrid(LON, LAT)
YEARS = np.arange(1979, 2025)
MONTHS = np.arange(6, 12)
NY, NM = 46, 276
DAYS = np.array([30, 31, 31, 30, 31, 30])
HOURS = np.tile(DAYS * 24, NY)
START = np.concatenate([[0], np.cumsum(HOURS)[:-1]])
R_EARTH = 6371.0
T = YEARS - YEARS.mean()
W45 = T / np.sum(T ** 2) * 45
YD = np.deg2rad(LAT) * R_EARTH * 1000
CORI = 2 * 7.2921e-5 * np.sin(np.deg2rad(LAT2D))
import scipy.sparse as sp
BOX = (np.minimum(np.floor(LAT2D).astype(int), 49) * 80 + np.minimum(np.floor(LON2D - 100).astype(int), 79)).ravel()
TO_BOX = sp.csr_matrix((1 / np.bincount(BOX, minlength=4000)[BOX], (BOX, np.arange(BOX.size))), shape=(4000, BOX.size))
lines = []


def out(s=''):
    print(s, flush=True)
    lines.append(s)


def month_index(year, month):
    return (int(year) - 1979) * 6 + int(month) - 6


def wnp_index(lat, lon):
    j, i = int(np.argmin(np.abs(lat - LAT[0]))), int(np.argmin(np.abs(lon - LON[0])))
    return slice(j, j + len(LAT)), slice(i, i + len(LON))


def smooth(x, s):
    return gaussian_filter(x.reshape(x.shape[:-1] + (50, 80)), [0] * (x.ndim - 1) + [s, s]).reshape(x.shape)


def sst_box(s, n, w, e):
    with nc.Dataset(ERA5_SFC_MONTHLY) as d:
        la, lo = np.array(d['latitude'][:]), np.array(d['longitude'][:]) % 360
        j, i = np.where((la >= s) & (la <= n))[0], np.where((lo >= w) & (lo <= e))[0]
        x = np.ma.filled(d['sst'][:, j[0]:j[-1] + 1, i[0]:i[-1] + 1], np.nan).astype(float)
    weight = np.cos(np.deg2rad(la[j]))[:, None] * np.isfinite(x[0])
    return (np.nansum(x * weight, axis=(1, 2)) / weight.sum()).reshape(NY, 12)[:, 5:11].mean(axis=1)


with nc.Dataset(ERA5_W_MONTHLY) as d:
    jj, ii = wnp_index(d.variables['latitude'][:], d.variables['longitude'][:])
    kk = int(np.argmin(np.abs(d.variables['pressure_level'][:] - 500)))
    OMEGA = np.array(d.variables['w'][:, kk, jj, ii], float).reshape(NY, 12, 201, 321)[:, 5:11].reshape(NM, 201, 321)
with nc.Dataset(DATA + 'TC_time_1979_2024_not_set_noET_34kt.nc') as d:
    TIME = np.unique(np.array(d.variables['time'][:]))
MONTH, TIME_YEAR = TIME // 10000, TIME // 10 ** 6 - 1979


def dgpi_year(y):
    """1-degree DGPI factors at the TC times of one year (as A1_WNPSH_types.py)"""
    index, res = [], []
    with nc.Dataset(DATA + 'TC_time_VWS_noET_34kt.nc') as sh, nc.Dataset(DATA + 'TC_time_vorticity_noET_34kt.nc') as vo, \
            nc.Dataset(DATA + 'UV_hourly_500.nc') as w:
        for m in MONTHS:
            k = np.where(MONTH == y * 100 + m)[0]
            if not len(k):
                continue
            im = month_index(y, m)
            hh = (TIME[k] // 100 % 100 - 1) * 24 + TIME[k] % 100
            s = slice(k[0], k[-1] + 1)
            dudy = np.gradient(np.array(w.variables['U'][START[im] + hh], float), YD, axis=1)
            a = np.stack([np.array(sh.variables['vws'][s], float), (np.array(vo.variables['vort_850'][s], float) + CORI) * 1e5,
                          np.broadcast_to(OMEGA[im], dudy.shape), dudy * 1e5], axis=1).reshape(len(k) * 4, -1)
            res.append(np.asarray((TO_BOX @ a.T).T).reshape(len(k), 4, 4000).astype(np.float32))
            index.append(k)
    return np.concatenate(index), np.concatenate(res)


def ln_terms(x):
    vws, eta, omega, dudy = np.moveaxis(x, -2, 0)
    t = np.stack([2 + 0.1 * vws, 5.5 + np.abs(eta), 5 - 20 * omega, 5.5 - dudy], -2)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        terms = np.array([-1.7, 2.4, 3.3, 2.3])[:, None] * np.log(np.where(t > 0.05, t, np.nan))
    return np.concatenate([terms, terms.sum(-2, keepdims=True)], -2)


def regression(x, f):
    x2 = x.reshape(NY, -1)
    fit = np.zeros_like(x2)
    for y in range(NY):
        o = np.delete(np.arange(NY), y)
        a = np.column_stack([np.ones(NY - 1), (f[o] - f[o].mean(axis=0))[:, :3]])
        fit[y] = np.r_[1, (f[y] - f[o].mean(axis=0))[:3]] @ np.linalg.lstsq(a, x2[o], rcond=None)[0]
    return fit.reshape(x.shape)


def amp_pcc(change, observed):
    return np.sqrt(np.mean(change ** 2)) / np.sqrt(np.mean(observed ** 2)), np.corrcoef(change, observed)[0, 1]


if __name__ == '__main__':
    Z = np.load(DATA + 'A1_WNPSH_types.npz')
    q = np.load(CMP + 'Revision_type_freq_TC_time.npz')
    FREQ = {'A': q['A every hour, months weighted'], 'B': q['B TC hours, months weighted'], 'C': q['C TC hours, whole year']}
    assert np.allclose(FREQ['A'], Z['S'])

    trend_matrix = np.column_stack([np.ones(NY), T])
    detrend = lambda y: y - trend_matrix @ np.linalg.lstsq(trend_matrix, y, rcond=None)[0]
    std = lambda a: (a - a.mean()) / a.std()
    wpg = std(sst_box(-5, 5, 160, 210)) - std(sst_box(0, 10, 130, 150))
    wpg_detrended = detrend(wpg)

    def wpg_part(y, fitted):
        return np.outer(wpg - wpg.mean(), wpg_detrended @ detrend(y - fitted) / (wpg_detrended @ wpg_detrended))

    with nc.Dataset(DATA + 'TC_time_1979_2024_not_set_noET_34kt.nc') as d:
        lon, lat = (np.array(d.variables[v][:], float) for v in ('lon', 'lat'))
        time, lifetime = np.array(d.variables['time'][:]).astype(np.int64), np.array(d.variables['lifetime'][:])
    year = time // 10 ** 6 - 1979
    genesis = np.where(lifetime == 0)[0]
    box = lambda x, y: np.where((y >= 0) & (y < 50) & (x >= 100) & (x < 180), np.floor(y).astype(int) * 80 + np.floor(x - 100).astype(int), -1)
    hist = lambda b: np.bincount(b[b >= 0], minlength=4000).astype(float)
    g_box, p_box, g_year = box(lon[genesis], lat[genesis]), box(lon, lat), year[genesis]
    density = {'MAPS_g': np.array([hist(g_box[g_year == i]) / np.sum(g_year == i) for i in range(NY)]),
               'MAPS_t': np.array([hist(p_box[year == i]) / np.sum(year == i) for i in range(NY)])}

    with Pool(16) as pool:
        res = pool.map(dgpi_year, YEARS, chunksize=1)
    factor = np.empty((len(TIME), 4, 4000), np.float32)
    factor[np.concatenate([r[0] for r in res])] = np.concatenate([r[1] for r in res])
    del res
    obs_f = np.array([factor[TIME_YEAR == i].mean(axis=0, dtype=np.float64) for i in range(NY)])
    del factor

    save = {}
    for v, f in FREQ.items():
        for key, y in density.items():
            o, fitted = smooth(y, 6), smooth(regression(y, f), 6)
            part = wpg_part(o, fitted)
            save[f'{v}|{key}'] = np.array([W45 @ o, W45 @ fitted, W45 @ part, W45 @ (fitted + part)])
        fitted = regression(np.nan_to_num(obs_f), f)
        ln_obs, ln_fit = ln_terms(obs_f), ln_terms(fitted)
        for name, y, ff in (('lnDGPI', ln_obs[:, 4], ln_fit[:, 4]), ('VWS', obs_f[:, 0], fitted[:, 0]), ('eta850', obs_f[:, 1], fitted[:, 1]),
                            ('omega500', obs_f[:, 2], fitted[:, 2]), ('dudy500', obs_f[:, 3], fitted[:, 3])):
            y2, f2 = smooth(np.nan_to_num(y), 2), smooth(np.nan_to_num(ff), 2)
            part = wpg_part(y2, f2)
            save[f'{v}|DG_{name}'] = np.array([W45 @ y2, W45 @ f2, W45 @ part, W45 @ (f2 + part)])
    for k in [k for k in save if k.startswith('A|')]:
        assert np.allclose(save[k], Z[k[2:]], rtol=1e-5, atol=1e-12), k

    out('Figure 7 and Figure S11 fields with type frequencies A (every hour, current), B (TC hours, months weighted), C (TC hours, whole year)')
    out('check: A reproduces A1_WNPSH_types.npz for all fields')
    out('amp = RMS ratio with the observed change, PCC with the observed change, and PCC with the same column of A')
    out(f'{"field":<14}{"column":<12}' + ''.join(f'{"A amp/PCC":>16}{"B amp/PCC":>16}{"B vs A":>8}{"C amp/PCC":>16}{"C vs A":>8}'[i:i + 0] for i in [0]) +
        f'{"A amp / PCC":>16}{"B amp / PCC":>16}{"B vs A":>9}{"C amp / PCC":>16}{"C vs A":>9}')
    for key in ('MAPS_g', 'MAPS_t', 'DG_lnDGPI', 'DG_VWS', 'DG_eta850', 'DG_omega500', 'DG_dudy500'):
        for col, cname in ((1, 'WNPSH'), (2, 'WPG'), (3, 'WNPSH+WPG')):
            row = f'{key:<14}{cname:<12}'
            for v in 'ABC':
                a, p = amp_pcc(save[f'{v}|{key}'][col], save[f'{v}|{key}'][0])
                row += f'{f"{100 * a:.0f}% / {p:.2f}":>16}'
                if v != 'A':
                    row += f'{np.corrcoef(save[f"{v}|{key}"][col], save[f"A|{key}"][col])[0, 1]:>9.2f}'
            out(row)
    np.savez(CMP + 'Revision_type_freq_TC_time_maps.npz', **save)
    with open(CMP + 'Revision_type_freq_TC_time_maps.txt', 'w') as fo:
        fo.write('\n'.join(lines) + '\n')
    print('saved', CMP + 'Revision_type_freq_TC_time_maps.npz')