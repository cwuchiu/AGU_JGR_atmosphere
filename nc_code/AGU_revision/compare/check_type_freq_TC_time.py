# -*- coding: utf-8 -*-
"""
Type frequencies from the TC-present time steps only, compared with the frequencies of A1_WNPSH_types.py (every Jun-Nov hour)
  types: same features, scaler and K-means as A1_WNPSH_types.py (fitted at the TC track points)
  A  every Jun-Nov hour, months weighted (A1_WNPSH_types.npz, S)
  B  TC hours only: proportion in each month, then the same month weights (months without TC hours left out)
  C  TC hours only: proportion of the year
  D  TC track points: proportion of the year (as the earlier composite method)
  also checks of the regression: centering, reference type, intercept part
Input : AGU-response-final-261213/data/ (Tvbar_hourly.nc, fit_curve.nc, shear_vorticity_hourly_new.nc,
        TC_time_1979_2024_not_set_noET_34kt.nc, A1_WNPSH_types.npz)
Output: compare/Revision_type_freq_TC_time.txt, .npz
"""
import warnings
from datetime import datetime
from multiprocessing import Pool

import numpy as np
import netCDF4 as nc
from scipy import stats
from scipy.ndimage import gaussian_filter, label
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'
OUT = '/Dellwork4/cwuchiu/AGU_revision/compare/Revision_type_freq_TC_time'
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
YEARS = np.arange(1979, 2025)
NY, NM = 46, 276
DAYS = np.array([30, 31, 31, 30, 31, 30])
HOURS = np.tile(DAYS * 24, NY)
START = np.concatenate([[0], np.cumsum(HOURS)[:-1]])
THRESHOLD = 5880.0
MONTH_WEIGHT = np.array([8, 19, 24, 24, 17, 9]) / 100
T = YEARS - YEARS.mean()
W45 = T / np.sum(T ** 2) * 45
lines = []


def out(s=''):
    print(s, flush=True)
    lines.append(s)


def main_component(field, threshold=THRESHOLD):
    mask = field >= threshold
    if not mask.any():
        return None
    labeled, _ = label(mask, structure=np.ones((3, 3), int))
    j = np.argmax(field.max(axis=0))
    return labeled == labeled[np.argmax(field[:, j]), j]


def ridge_latitude(column_max, column_lat, threshold, max_jump=1.0):
    inside = column_max >= threshold
    if not inside.any():
        return np.nan
    start = int(np.argmax(np.where(inside, column_max, -np.inf)))
    ridge = [column_lat[start]]
    for columns in (range(start + 1, len(LON)), range(start - 1, -1, -1)):
        last = column_lat[start]
        for j in columns:
            if not inside[j] or abs(column_lat[j] - last) > max_jump:
                break
            last = column_lat[j]
            ridge.append(last)
    return np.mean(ridge)


def count(lon, lat):
    return np.histogram2d(lat, lon, bins=(np.arange(52.0), np.arange(100.0, 182.0)))[0][:50, :80]


with nc.Dataset(DATA + 'fit_curve.nc') as d:
    OFFSET = np.array(d.variables['offset_1979'][:], float)
with nc.Dataset(DATA + 'TC_time_1979_2024_not_set_noET_34kt.nc') as d:
    lon, lat = (np.array(d.variables[v][:], float) for v in ('lon', 'lat'))
    time, lifetime = np.array(d.variables['time'][:]).astype(np.int64), np.array(d.variables['lifetime'][:])
year = time // 10 ** 6 - 1979
hour = np.array([(t // 10 ** 6 - 1979) * 183 * 24 + (datetime(t // 10 ** 6, t // 10 ** 4 % 100, t // 100 % 100) - datetime(t // 10 ** 6, 6, 1)).days * 24
                 + t % 100 for t in time])
TC_HOURS = np.unique(hour)


def feat_month(idx):
    """northern edge and ridge latitude at the TC hours of one month"""
    h = TC_HOURS[(TC_HOURS >= START[idx]) & (TC_HOURS < START[idx] + HOURS[idx])]
    res = np.full((len(h), 2), np.nan)
    if not len(h):
        return h, res
    with nc.Dataset(DATA + 'Tvbar_hourly.nc') as d:
        z500 = np.asarray(d.variables['hgt500'][h], np.float32) - np.float32(OFFSET[idx])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for i, z in enumerate(z500):
            if main_component(z) is None:
                continue
            res[i] = LAT[(z >= THRESHOLD).any(axis=1).argmax()], ridge_latitude(z.max(axis=0), LAT[z.argmax(axis=0)], THRESHOLD)
    return h, res


def smooth(x):
    return gaussian_filter(x.reshape(-1, 50, 80), [0, 6, 6]).reshape(x.shape)


def loo(x, f, center='rest', cols=slice(0, 3)):
    """fitted values, each year left out of its own fit; center: mean of the other 45 years ('rest') or of all 46 ('all')"""
    fit = np.zeros_like(x)
    for y in range(NY):
        o = np.delete(np.arange(NY), y)
        m = f[o].mean(axis=0) if center == 'rest' else f.mean(axis=0)
        a = np.column_stack([np.ones(NY - 1), (f[o] - m)[:, cols]])
        fit[y] = np.r_[1, (f[y] - m)[cols]] @ np.linalg.lstsq(a, x[o], rcond=None)[0]
    return fit


def pcc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return a @ b / np.sqrt((a @ a) * (b @ b))


if __name__ == '__main__':
    z = np.load(DATA + 'A1_WNPSH_types.npz')
    with Pool(16) as pool:
        res = pool.map(feat_month, range(NM), chunksize=1)
    hrs = np.concatenate([r[0] for r in res])
    assert np.array_equal(hrs, TC_HOURS)
    with nc.Dataset(DATA + 'shear_vorticity_hourly_new.nc') as d:
        sv = np.array(d['SV850'][:], float)
    feat_u = np.column_stack([np.concatenate([r[1] for r in res]), sv[TC_HOURS]])
    pos = np.searchsorted(TC_HOURS, hour)
    feat_pt = feat_u[pos]

    # same K-means as A1_WNPSH_types.py
    ok_tc = np.isfinite(feat_pt).all(axis=1)
    scaler = StandardScaler().fit(feat_pt[ok_tc])
    kmeans = KMeans(4, random_state=42, n_init=10).fit(scaler.transform(feat_pt[ok_tc]))
    ok_u = np.isfinite(feat_u).all(axis=1)
    lab = np.full(len(TC_HOURS), -1)
    lab[ok_u] = kmeans.predict(scaler.transform(feat_u[ok_u]))
    rank = np.empty(4, int)
    rank[np.argsort([np.nanmean(feat_u[lab == k, 1]) for k in range(4)])] = np.arange(4)
    lab[ok_u] = rank[lab[ok_u]]
    label_tc = lab[pos]
    npt = np.array([np.sum(label_tc == k) for k in range(4)])
    trk = np.array([count(lon[label_tc == k], lat[label_tc == k]) / np.sum(label_tc == k) for k in range(4)])
    out('Type frequencies from the TC-present time steps only vs every Jun-Nov hour (A1_WNPSH_types.py)')
    out(f'check: track points per type {npt.tolist()} vs npz {z["npt_k"].tolist()}: {np.array_equal(npt, z["npt_k"])}; '
        f'track density per type equal: {np.allclose(trk, z["TRK"])}')
    out(f'TC track points {len(hour)}, Cluster 0 {np.sum(~ok_tc)} ({100 * np.mean(~ok_tc):.2f}%); '
        f'unique TC hours {len(TC_HOURS)}, Cluster 0 {np.sum(~ok_u)} ({100 * np.mean(~ok_u):.2f}%)')

    # frequencies
    uy = TC_HOURS // (183 * 24)
    um = (np.searchsorted(START, TC_HOURS, side='right') - 1) % 6
    m = lab >= 0
    P = np.zeros((NY, 6, 4))
    np.add.at(P, (uy[m], um[m], lab[m]), 1.0)
    nmon = P.sum(axis=2)
    p = np.divide(P, nmon[..., None], out=np.zeros_like(P), where=nmon[..., None] > 0)
    w = MONTH_WEIGHT[None, :] * (nmon > 0)
    F = {'A every hour, months weighted': z['S'],
         'B TC hours, months weighted': np.einsum('ym,ymk->yk', w, p) / w.sum(axis=1, keepdims=True)}
    c = np.zeros((NY, 4))
    np.add.at(c, (uy[m], lab[m]), 1.0)
    F['C TC hours, whole year'] = c / c.sum(axis=1, keepdims=True)
    c = np.zeros((NY, 4))
    mp = label_tc >= 0
    np.add.at(c, (year[mp], label_tc[mp]), 1.0)
    F['D TC track points, whole year'] = c / c.sum(axis=1, keepdims=True)
    out(f'year-months without TC hours: {np.sum(nmon == 0)} of {NY * 6} (B leaves them out and renormalizes the weights); '
        f'median TC hours per year-month {np.median(nmon):.0f}, per year {np.median(nmon.sum(1)):.0f}')
    out('')
    out('1. Type frequencies: mean (%), trend (% per decade, p-value), correlation with A (yearly values / detrended)')
    fa = F['A every hour, months weighted']
    det = lambda y: y - np.polyval(np.polyfit(YEARS, y, 1), YEARS)
    for name, f in F.items():
        out(f'   {name}')
        for k in range(4):
            r = stats.linregress(YEARS, f[:, k] * 100)
            out(f'      Cluster {k + 1}: mean {100 * f[:, k].mean():5.1f}, trend {r.slope * 10:+.2f} (p-value {r.pvalue:.3f}), '
                f'r with A {np.corrcoef(f[:, k], fa[:, k])[0, 1]:.2f} / {np.corrcoef(det(f[:, k]), det(fa[:, k]))[0, 1]:.2f}')

    # densities
    g = lifetime == 0
    box = lambda x, y: np.where((y >= 0) & (y < 50) & (x >= 100) & (x < 180), np.floor(y).astype(int) * 80 + np.floor(x - 100).astype(int), -1)
    hist = lambda b: np.bincount(b[b >= 0], minlength=4000).astype(float)
    den = {'genesis': np.array([hist(box(lon[g & (year == i)], lat[g & (year == i)])) / np.sum(g & (year == i)) for i in range(NY)]),
           'track': np.array([hist(box(lon[year == i], lat[year == i])) / np.sum(year == i) for i in range(NY)])}
    rng = np.random.default_rng(1)
    perms = [rng.permutation(NY) for _ in range(500)]
    out('')
    out('2. Regression on the type frequencies (one year left out), 6-degree smoothing, change over 1979-2024')
    out('   PCC and amplitude (std ratio) with the observed change; PCC with the A reconstruction; '
        'frequencies shuffled over years 500 times: 95th percentile and p-value of the PCC')
    save = {}
    for kind, x in den.items():
        obs = W45 @ smooth(x)
        key = 'MAPS_g' if kind == 'genesis' else 'MAPS_t'
        assert np.allclose(obs, z[key][0])
        out(f'   {kind} density')
        rec_a = None
        for name, f in F.items():
            rec = W45 @ smooth(loo(x, f))
            if rec_a is None:
                rec_a = rec
                assert np.allclose(rec, z[key][1])
            null = np.array([pcc(W45 @ smooth(loo(x, f[q])), obs) for q in perms])
            pc = pcc(rec, obs)
            out(f'      {name:<32} PCC {pc:.3f}, amplitude {np.std(rec) / np.std(obs):.2f}, PCC with A {pcc(rec, rec_a):.3f}, '
                f'null 95th pct {np.percentile(null, 95):+.3f}, p-value {(1 + np.sum(null >= pc)) / (1 + len(null)):.3f}')
            save[f'{kind}|{name[0]}'] = rec
        save[f'{kind}|obs'] = obs

    # regression checks with the A frequencies
    out('')
    out('3. Checks of the regression (A frequencies)')
    for kind, x in den.items():
        a = loo(x, fa)
        b = loo(x, fa, center='all')
        r1 = loo(x, fa, cols=slice(1, 4))
        icpt = np.array([np.delete(x, y, axis=0).mean(axis=0) for y in range(NY)])
        obs, rec, ic = W45 @ smooth(x), W45 @ smooth(a), W45 @ smooth(icpt)
        out(f'   {kind}: max |difference| of fitted values, anomalies from the 46-year mean: {np.max(np.abs(a - b)):.1e}; '
            f'Cluster 1 as reference: {np.max(np.abs(a - r1)):.1e} (max |fitted| {np.max(np.abs(a)):.1e})')
        out(f'      intercept part (mean of the other 45 years): change = {np.mean(ic / np.where(obs != 0, obs, np.nan)):+.4f} x observed '
            f'(expected {-1 / 45:+.4f}); share of the reconstructed change, projection {100 * (ic @ rec) / (rec @ rec):+.1f}%')
    with open(OUT + '.txt', 'w') as fo:
        fo.write('\n'.join(lines) + '\n')
    np.savez(OUT + '.npz', label_tc_hours=lab, tc_hours=TC_HOURS, **{k: v for k, v in F.items()}, **save)
    print('saved', OUT)