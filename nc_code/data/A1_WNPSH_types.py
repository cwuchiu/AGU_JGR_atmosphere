# -*- coding: utf-8 -*-
"""
WNPSH types from the northern edge latitude, ridge latitude and WNPSHI (K-means, 4 clusters, fitted at the TC-present time steps),
type of every Jun-Nov hour, yearly type frequencies, and the fields of Figures 6, 7, R16, R18, R20 and S6:
  track density and WNPSH occurrence frequency of each type, long-term changes of TC genesis / track density and of the DGPI factors
  (observed, regression on the type frequencies with one year left out, WPG part from the detrended remainder),
  DGPI factor contributions of each type, environment anomalies of each type, silhouette score and inertia for 2-8 clusters
Input : data/Tvbar_hourly.nc, fit_curve.nc, shear_vorticity_hourly_new.nc, TC_time_1979_2024_not_set_noET_34kt.nc,
        TC_time_VWS_noET_34kt.nc, TC_time_vorticity_noET_34kt.nc, TC_time_MT_noET_34kt.nc, UV_hourly_500.nc,
        ERA5 monthly omega and SST
Output: data/A1_WNPSH_types.npz
"""

import os
import warnings
from datetime import datetime
from multiprocessing import Pool

import numpy as np
import netCDF4 as nc
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from global_land_mask import globe
from scipy.ndimage import label


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
ERA5_W_MONTHLY = '/Dellwork5/cwuchiu/SH/Monthly_W_1979-2024_pre.nc'
ERA5_SFC_MONTHLY = '/Dellwork5/cwuchiu/SH/Monthly_1979-2024_sfc.nc'
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
LON2D, LAT2D = np.meshgrid(LON, LAT)
YEARS = np.arange(1979, 2025)
MONTHS = np.arange(6, 12)
NY, NM = len(YEARS), len(YEARS) * 6
DAYS = np.array([30, 31, 31, 30, 31, 30])                # days of each month, Jun-Nov
HOURS = np.tile(DAYS * 24, NY)                           # hours of each month in the hourly files
START = np.concatenate([[0], np.cumsum(HOURS)[:-1]])     # first hour of each month
R_EARTH = 6371.0          # km
THRESHOLD = 5880.0        # gpm


def month_index(year, month):
    """index of a month in the 276 Jun-Nov months of 1979-2024"""
    return (int(year) - 1979) * 6 + int(month) - 6


def nanmean(a, axis=None):
    """mean without missing values, NaN where all values are missing"""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a, axis=axis)


def wnp_index(lat, lon):
    """slices of a global 0.25-degree grid (north to south) for 100E-180, 0-50N"""
    j, i = int(np.argmin(np.abs(lat - LAT[0]))), int(np.argmin(np.abs(lon - LON[0])))
    return slice(j, j + len(LAT)), slice(i, i + len(LON))


def tv_offset(start=1979):
    """virtual temperature adjustment of each month (276,) in gpm; start: first year of the adjustment, 1979 or 2004"""
    with nc.Dataset(DATA + 'fit_curve.nc') as d:
        return np.array(d.variables[f'offset_{start}'][:], float)


def main_component(field, threshold=THRESHOLD):
    """mask of the 8-connected region at or above the threshold that holds the highest grid point; None without one"""
    mask = field >= threshold
    if not mask.any():
        return None
    labeled, _ = label(mask, structure=np.ones((3, 3), int))
    j = np.argmax(field.max(axis=0))
    return labeled == labeled[np.argmax(field[:, j]), j]


def ridge_latitude(column_max, column_lat, threshold, max_jump=1.0):
    """mean latitude of the ridge followed east and west from the highest column; steps between columns up to max_jump"""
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
    """number of points in each 1-degree box of 100E-180, 0-50N"""
    return np.histogram2d(lat, lon, bins=(np.arange(52.0), np.arange(100.0, 182.0)))[0][:50, :80]


# ==================== main ====================


N_WORKERS = 24
MONTH_WEIGHT = np.array([8, 19, 24, 24, 17, 9]) / 100       # share of the TC track points in Jun-Nov
T = YEARS - YEARS.mean()
W45 = T / np.sum(T ** 2) * 45                                # linear change over 1979-2024 = W45 @ yearly values
LA, LO = (a.ravel() for a in np.meshgrid(np.arange(0.5, 50), np.arange(100.5, 180), indexing='ij'))   # 1-degree box centres
YD = np.deg2rad(LAT) * R_EARTH * 1000
CORI = 2 * 7.2921e-5 * np.sin(np.deg2rad(LAT2D))
BOX = (np.minimum(np.floor(LAT2D).astype(int), 49) * 80 + np.minimum(np.floor(LON2D - 100).astype(int), 79)).ravel()
TO_BOX = sp.csr_matrix((1 / np.bincount(BOX, minlength=4000)[BOX], (BOX, np.arange(BOX.size))), shape=(4000, BOX.size))   # 0.25 degree -> 1 degree

# TC track points and the hour of each point in the hourly files
with nc.Dataset(DATA + 'TC_time_1979_2024_not_set_noET_34kt.nc') as d:
    lon, lat = (np.array(d.variables[v][:], float) for v in ('lon', 'lat'))
    time, lifetime = np.array(d.variables['time'][:]).astype(np.int64), np.array(d.variables['lifetime'][:])
year = time // 10 ** 6 - 1979
hour = np.array([(t // 10 ** 6 - 1979) * 183 * 24 + (datetime(t // 10 ** 6, t // 10 ** 4 % 100, t // 100 % 100) - datetime(t // 10 ** 6, 6, 1)).days * 24
                 + t % 100 for t in time])
TC_HOURS = np.unique(hour)
OFFSET = tv_offset(1979)


def smooth(x, s):
    """Gaussian smoothing (s in degrees) of 1-degree fields (..., 4000)"""
    return gaussian_filter(x.reshape(x.shape[:-1] + (50, 80)), [0] * (x.ndim - 1) + [s, s]).reshape(x.shape)


def edges_month(idx):
    """northern edge and ridge latitude of every hour of one month, and the WNPSH mask (every 4th grid point) at the TC hours"""
    with nc.Dataset(DATA + 'Tvbar_hourly.nc') as d:
        z500 = np.asarray(d.variables['hgt500'][START[idx]:START[idx] + HOURS[idx]], np.float32) - np.float32(OFFSET[idx])
    out = np.full((len(z500), 2), np.nan)
    hours = np.arange(START[idx], START[idx] + HOURS[idx])
    tc_hour = np.isin(hours, TC_HOURS)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for i, z in enumerate(z500):
            if main_component(z) is None:
                continue
            out[i] = LAT[(z >= THRESHOLD).any(axis=1).argmax()], ridge_latitude(z.max(axis=0), LAT[z.argmax(axis=0)], THRESHOLD)
    return out, hours[tc_hour], (z500[tc_hour][:, ::4, ::4] >= THRESHOLD).astype(np.uint8)


def sst_box(s, n, w, e):
    """Jun-Nov mean SST of each year in a box"""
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
    TIME = np.unique(np.array(d.variables['time'][:]))         # TC times, YYYYMMDDHH
MONTH, TIME_YEAR = TIME // 10000, TIME // 10 ** 6 - 1979


def dgpi_year(y):
    """1-degree DGPI factors at the TC times of one year: VWS (m s-1), eta850 (1e-5 s-1), omega500 (Pa s-1), du500/dy (1e-5 s-1)"""
    index, out = [], []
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
            out.append(np.asarray((TO_BOX @ a.T).T).reshape(len(k), 4, 4000).astype(np.float32))
            index.append(k)
    return np.concatenate(index), np.concatenate(out)


def ln_terms(x):
    """the four terms of ln(DGPI + 1) and their sum (Wang & Murakami 2020); x: (..., 4, n)"""
    vws, eta, omega, dudy = np.moveaxis(x, -2, 0)
    t = np.stack([2 + 0.1 * vws, 5.5 + np.abs(eta), 5 - 20 * omega, 5.5 - dudy], -2)
    terms = np.array([-1.7, 2.4, 3.3, 2.3])[:, None] * np.log(np.where(t > 0.05, t, np.nan))
    return np.concatenate([terms, terms.sum(-2, keepdims=True)], -2)


if __name__ == '__main__':
    # features of every hour: northern edge, ridge latitude, WNPSHI
    with Pool(N_WORKERS) as pool:
        res = pool.map(edges_month, range(NM), chunksize=1)
    edge = np.concatenate([r[0] for r in res])
    mask_hour = np.concatenate([r[1] for r in res])
    mask = np.concatenate([r[2] for r in res])
    with nc.Dataset(DATA + 'shear_vorticity_hourly_new.nc') as d:
        feature = np.column_stack([edge, np.array(d['SV850'][:len(edge)], float)])
    n_hour = len(feature)
    season_month = (np.searchsorted(START, np.arange(n_hour), side='right') - 1) % 6

    # K-means at the TC-present time steps; every hour gets the type of the nearest centroid; types ordered by ridge latitude
    ok_tc = np.isfinite(feature[hour]).all(axis=1)
    scaler = StandardScaler().fit(feature[hour][ok_tc])
    x_tc = scaler.transform(feature[hour][ok_tc])
    kmeans = KMeans(4, random_state=42, n_init=10).fit(x_tc)
    ok = np.isfinite(feature).all(axis=1)
    label = np.full(n_hour, -1)
    label[ok] = kmeans.predict(scaler.transform(feature[ok]))
    rank = np.empty(4, int)
    rank[np.argsort([np.nanmean(feature[label == k, 1]) for k in range(4)])] = np.arange(4)
    label[ok] = rank[label[ok]]
    label_tc = label[hour]

    # yearly type frequencies, each month weighted by its share of the TC track points
    freq = np.zeros((NY, 4))
    m = label >= 0
    np.add.at(freq, (np.arange(n_hour)[m] // (n_hour // NY), label[m]), MONTH_WEIGHT[season_month[m]])
    freq /= freq.sum(axis=1, keepdims=True)

    # Figure 6: track density and WNPSH occurrence frequency (weighted by the TC points of each hour) of each type
    n_points = np.array([np.sum(label_tc == k) for k in range(4)])
    weight, type_hour = np.bincount(hour, minlength=n_hour)[mask_hour].astype(float), label[mask_hour]
    occurrence = np.array([np.tensordot(weight * (type_hour == k), mask, 1) / np.sum(weight * (type_hour == k)) for k in range(4)])
    track = np.array([count(lon[label_tc == k], lat[label_tc == k]) / np.sum(label_tc == k) for k in range(4)])

    def regression(x, f=freq):
        """yearly fields fitted by the frequency anomalies of types 1-3 (type 4 as reference), each year left out of its own fit"""
        x2 = x.reshape(NY, -1)
        fit = np.zeros_like(x2)
        for y in range(NY):
            o = np.delete(np.arange(NY), y)
            a = np.column_stack([np.ones(NY - 1), (f[o] - f[o].mean(axis=0))[:, :3]])
            fit[y] = np.r_[1, (f[y] - f[o].mean(axis=0))[:3]] @ np.linalg.lstsq(a, x2[o], rcond=None)[0]
        return fit.reshape(x.shape)

    # WPG: standardized central minus western Pacific SST; part of the detrended remainder that follows the detrended WPG
    trend_matrix = np.column_stack([np.ones(NY), T])
    detrend = lambda y: y - trend_matrix @ np.linalg.lstsq(trend_matrix, y, rcond=None)[0]
    std = lambda a: (a - a.mean()) / a.std()
    wpg = std(sst_box(-5, 5, 160, 210)) - std(sst_box(0, 10, 130, 150))
    wpg_detrended = detrend(wpg)

    def wpg_part(y, fitted):
        return np.outer(wpg - wpg.mean(), wpg_detrended @ detrend(y - fitted) / (wpg_detrended @ wpg_detrended))

    # Figure 7: genesis and track density of each year on 1-degree boxes, 6-degree smoothing
    genesis = np.where(lifetime == 0)[0]
    box = lambda x, y: np.where((y >= 0) & (y < 50) & (x >= 100) & (x < 180), np.floor(y).astype(int) * 80 + np.floor(x - 100).astype(int), -1)
    hist = lambda b: np.bincount(b[b >= 0], minlength=4000).astype(float)
    g_box, p_box, g_year = box(lon[genesis], lat[genesis]), box(lon, lat), year[genesis]
    density = {'genesis': np.array([hist(g_box[g_year == i]) / np.sum(g_year == i) for i in range(NY)]),
               'track': np.array([hist(p_box[year == i]) / np.sum(year == i) for i in range(NY)])}
    maps = {}
    for name, y in density.items():
        obs, fitted = smooth(y, 6), smooth(regression(y), 6)
        part = wpg_part(obs, fitted)
        maps[name] = np.array([W45 @ obs, W45 @ fitted, W45 @ part, W45 @ (fitted + part)])

    # DGPI factors at the TC times (Figure S11), 2-degree smoothing
    hour_of_time = np.array([START[month_index(t // 10 ** 6, t // 10 ** 4 % 100)] + (t // 100 % 100 - 1) * 24 + t % 100 for t in TIME])
    label_time = label[hour_of_time]
    with Pool(16) as pool:
        res = pool.map(dgpi_year, YEARS, chunksize=1)
    factor = np.empty((len(TIME), 4, 4000), np.float32)
    factor[np.concatenate([r[0] for r in res])] = np.concatenate([r[1] for r in res])
    del res
    obs = np.array([factor[TIME_YEAR == i].mean(axis=0, dtype=np.float64) for i in range(NY)])
    fitted = regression(np.nan_to_num(obs))
    ln_obs, ln_fit = ln_terms(obs), ln_terms(fitted)
    dgpi = {}
    for name, y, f in (('lnDGPI', ln_obs[:, 4], ln_fit[:, 4]), ('VWS', obs[:, 0], fitted[:, 0]), ('eta850', obs[:, 1], fitted[:, 1]),
                       ('omega500', obs[:, 2], fitted[:, 2]), ('dudy500', obs[:, 3], fitted[:, 3])):
        y2, f2 = smooth(np.nan_to_num(y), 2), smooth(np.nan_to_num(f), 2)
        part = wpg_part(y2, f2)
        dgpi[f'DG_{name}'] = np.array([W45 @ y2, W45 @ f2, W45 @ part, W45 @ (f2 + part)])

    # Figure R18: DGPI factor contributions of each type (type mean minus the mean of all TC times), years resampled 1000 times
    rng = np.random.default_rng(2026)
    for _ in range(200):
        rng.permutation(NY)                                 # random generator state of the confidence intervals
    sums, counts = np.zeros((NY, 4, 4, 4000)), np.zeros((NY, 4))
    for i in range(NY):
        for k in range(4):
            s = (TIME_YEAR == i) & (label_time == k)
            sums[i, k], counts[i, k] = factor[s].sum(axis=0, dtype=np.float64), s.sum()
    box_weight = np.where((LA < 30) & ~globe.is_land(LA, LO), np.cos(np.deg2rad(LA)), 0.0)

    def contribution(s, n):
        tot, num = s.sum(axis=0), n.sum(axis=0)
        return ln_terms(tot / num[:, None, None]) - ln_terms(tot.sum(axis=0) / num.sum())[None]

    box_mean = lambda x: np.nansum(x * box_weight, -1) / box_weight.sum()
    contrib = contribution(sums, counts)
    boot_mean, boot_diff = [], []
    for _ in range(1000):
        w = np.bincount(rng.integers(0, NY, NY), minlength=NY).astype(float)
        c = contribution(sums * w[:, None, None, None], counts * w[:, None])
        boot_mean.append(box_mean(c))
        boot_diff.append(c[3, 2:4] - c[0, 2:4])
    genesis_type = label_tc[genesis]
    gen = np.array([count(lon[genesis][genesis_type == k], lat[genesis][genesis_type == k]) / max(np.sum(genesis_type == k), 1) for k in range(4)])
    gen_all = count(lon[genesis][genesis_type >= 0], lat[genesis][genesis_type >= 0]) / np.sum(genesis_type >= 0)

    # Figure R20: environment at the TC times of each type and the monsoon trough axis
    days = np.array([len(np.unique(TIME[label_time == k] // 100)) for k in range(4)])
    means = np.array([factor[label_time == k].mean(axis=0, dtype=np.float64) for k in range(4)])
    variances = np.array([factor[label_time == k].var(axis=0, dtype=np.float64) for k in range(4)])
    mean_all = factor[label_time >= 0].mean(axis=0, dtype=np.float64)
    with nc.Dataset(DATA + 'TC_time_MT_noET_34kt.nc') as d:
        mt = np.array(d.variables['mt_lat'][:], float)
    mt_type = np.array([np.where(np.isfinite(mt[label_time == k]).sum(axis=0) >= 10, nanmean(mt[label_time == k], axis=0), np.nan) for k in range(4)])
    mt_all = nanmean(mt[label_time >= 0], axis=0)

    # Figure R16: silhouette score (20000 sampled cases) and inertia for 2-8 clusters
    sample = np.random.default_rng(0).choice(len(x_tc), size=20000, replace=False)
    k_number, inertia, silhouette = np.arange(2, 9), [], []
    for n in k_number:
        km = KMeans(n, random_state=42, n_init=10).fit(x_tc)
        inertia.append(km.inertia_)
        silhouette.append(silhouette_score(x_tc[sample], km.labels_[sample]))

    out = DATA + 'A1_WNPSH_types.npz'
    np.savez_compressed(out + '.tmp.npz', S=freq, npt_k=n_points, OCC=occurrence.astype(np.float32), TRK=track,
                        MAPS_g=maps['genesis'], MAPS_t=maps['track'], **dgpi,
                        CON=contrib, BM=box_mean(contrib), BCI=np.nanpercentile(np.array(boot_mean), [2.5, 97.5], 0),
                        DSTD=np.nanstd(np.array(boot_diff), 0, ddof=1), GEN=gen, GALL=gen_all,
                        MEANS=means, MALL=mean_all, VARS=variances, q_days=days, MT_T=mt_type, MT_A=mt_all,
                        KN=k_number, INE=np.array(inertia), SIL=np.array(silhouette))
    os.replace(out + '.tmp.npz', out)
    print('saved', out)
