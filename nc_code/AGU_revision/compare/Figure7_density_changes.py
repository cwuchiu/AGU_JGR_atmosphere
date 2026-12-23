# -*- coding: utf-8 -*-
"""
Changes in TC genesis and track density for Figure 7 (1-degree grid, no smoothing)
  columns: observed, WNPSH-related, WPG-related, WNPSH + WPG; change over 1979-2024 (trend x 45 years)
  WNPSH part: regression on the type frequencies at the TC-present time steps, one year left out
  WPG part: observed minus WNPSH part, detrended, regressed on the detrended WPG (difference of the standardized SST)
Input : TC_time_1979_2024_not_set_noET_34kt.nc, compare/Revision_type_freq_TC_time.npz (check_type_freq_TC_time.py), monthly SST
Output: compare/Revision_Figure7_changes.npz (changes, and the yearly fields)
"""
import netCDF4 as nc
import numpy as np

DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'
CMP = '/Dellwork4/cwuchiu/AGU_revision/compare/'
ERA5_SFC_MONTHLY = '/Dellwork5/cwuchiu/SH/Monthly_1979-2024_sfc.nc'
YEARS = np.arange(1979, 2025)
NY = 46
T = YEARS - YEARS.mean()
W45 = T / np.sum(T ** 2) * 45                       # linear change over 1979-2024 = W45 @ yearly values


def yearly_density():
    """genesis and track density of each year: points in each box / all points of the year"""
    with nc.Dataset(DATA + 'TC_time_1979_2024_not_set_noET_34kt.nc') as d:
        lon, lat = (np.array(d.variables[v][:], float) for v in ('lon', 'lat'))
        time, lifetime = np.array(d.variables['time'][:]).astype(np.int64), np.array(d.variables['lifetime'][:])
    year = time // 10 ** 6
    inside = (lat >= 0) & (lat < 50) & (lon >= 100) & (lon < 180)
    box = np.where(inside, np.floor(lat).astype(int) * 80 + np.floor(lon - 100).astype(int), -1)

    def density(sel):
        n = [np.bincount(box[sel & inside & (year == y)], minlength=4000) / np.sum(sel & (year == y)) for y in YEARS]
        return np.array(n, float)
    return {'genesis': density(lifetime == 0), 'track': density(np.ones(len(lon), bool))}


def regression(x, f):
    """fitted values, each year left out of its own fit (types 1-3 as predictors, type 4 as reference)"""
    fit = np.zeros_like(x)
    for y in range(NY):
        o = np.delete(np.arange(NY), y)
        m = f[o].mean(axis=0)
        a = np.column_stack([np.ones(NY - 1), (f[o] - m)[:, :3]])
        fit[y] = np.r_[1, (f[y] - m)[:3]] @ np.linalg.lstsq(a, x[o], rcond=None)[0]
    return fit


def sst_box(s, n, w, e):
    """Jun-Nov mean SST of a box"""
    with nc.Dataset(ERA5_SFC_MONTHLY) as d:
        la, lo = np.array(d['latitude'][:]), np.array(d['longitude'][:]) % 360
        j, i = np.where((la >= s) & (la <= n))[0], np.where((lo >= w) & (lo <= e))[0]
        x = np.ma.filled(d['sst'][:, j[0]:j[-1] + 1, i[0]:i[-1] + 1], np.nan).astype(float)
    weight = np.cos(np.deg2rad(la[j]))[:, None] * np.isfinite(x[0])
    return (np.nansum(x * weight, axis=(1, 2)) / weight.sum()).reshape(NY, 12)[:, 5:11].mean(axis=1)


def wpg_index():
    """central minus western Pacific, each box standardized"""
    std = lambda a: (a - a.mean()) / a.std()
    return std(sst_box(-5, 5, 160, 210)) - std(sst_box(0, 10, 130, 150))


def detrend(y):
    a = np.column_stack([np.ones(NY), T])
    return y - a @ np.linalg.lstsq(a, y, rcond=None)[0]


def wpg_part(y, fitted, wpg):
    wd = detrend(wpg)
    return np.outer(wpg - wpg.mean(), wd @ detrend(y - fitted) / (wd @ wd))


if __name__ == '__main__':
    freq = np.load(CMP + 'Revision_type_freq_TC_time.npz')['C TC hours, whole year']
    wpg = wpg_index()
    res = {}
    for name, y in yearly_density().items():
        fitted = regression(y, freq)
        part = wpg_part(y, fitted, wpg)
        res[name] = np.array([W45 @ y, W45 @ fitted, W45 @ part, W45 @ (fitted + part)]).reshape(4, 50, 80)
        res[name + '_yearly'] = np.array([y, fitted])
    np.savez_compressed(CMP + 'Revision_Figure7_changes.npz', wpg=wpg, **res)
    print('saved', CMP + 'Revision_Figure7_changes.npz')