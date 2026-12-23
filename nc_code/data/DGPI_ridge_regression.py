# -*- coding: utf-8 -*-
"""
Dynamic genesis potential index (DGPI, Wang and Murakami 2020) and its regression on the WNPSH ridge latitude
  DGPI = (2 + 0.1 VWS)^-1.7 (5.5 - du500/dy 1e5)^2.3 (5 - 20 omega500)^3.3 (5.5 + |eta850 1e5|)^2.4 e^-11.8 - 1
  sum of Jun-Nov in each year, 1-degree grid, ocean of 0-30N, 100-180E
Input : data/monthly_1deg.npz, data/WNPSH_index.nc, data/TC_time_1979_2024_not_set_noET_34kt.nc, land mask
Output: data/DGPI_ridge.npz
  genesis_lat         yearly mean TC genesis latitude
  centroid_all        yearly centroid latitude of the DGPI
  centroid_<factor>   the same with one factor of the year and the monthly climatology of the others
  slope_, p_          regression of DGPI and genesis density on the ridge latitude (per degree, linear trends removed)
"""

import os

import numpy as np
import netCDF4 as nc
from scipy import stats
from scipy.ndimage import gaussian_filter


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
LAND_MASK = '/Dellwork4/cwuchiu/land.nc'
YEARS = np.arange(1979, 2025)
NY, NM = len(YEARS), len(YEARS) * 6


def wnpsh_index(definition, name):
    """monthly mean (276,) of an hourly WNPSH index; names in data/calc_hourly_WNPSH.py"""
    with nc.Dataset(DATA + 'WNPSH_index.nc') as d:
        return np.array(d.variables[name][d.definitions.split(',').index(definition)], float)


def yearly_ridge(definition):
    """mean ridge latitude of all Jun-Nov hours of each year (46,)"""
    lat, hours = (wnpsh_index(definition, name).reshape(NY, 6) for name in ('ridge_lat', 'ridge_hours'))
    return np.nansum(lat * hours, axis=1) / hours.sum(axis=1)


def read_points():
    """all track points sorted by time: lon, lat, year, genesis (True at the first point of a TC)"""
    with nc.Dataset(DATA + 'TC_time_1979_2024_not_set_noET_34kt.nc') as d:
        lon, lat, time, lifetime = (np.array(d.variables[name][:]) for name in ('lon', 'lat', 'time', 'lifetime'))
    return lon, lat, time // 10 ** 6, lifetime == 0


# ==================== main ====================


A_E, OMEGA = 6.371e6, 7.292e-5                             # m, s-1
LAT, LON = np.arange(40, -1, -1.0), np.arange(100, 181, 1.0)
LAT2D = np.repeat(LAT[:, None], len(LON), axis=1)
YEAR = (YEARS - YEARS.mean())[:, None, None]

# ==================== monthly factors of the DGPI ====================
with np.load(DATA + 'monthly_1deg.npz') as z:
    u850, v850, u200, v200, u500, omega500 = (z[k] for k in ('u850', 'v850', 'u200', 'v200', 'u500', 'omega500'))


def absolute_vorticity(u, v):
    phi, lam = np.deg2rad(np.arange(41, -2, -1.0)), np.deg2rad(np.arange(99, 182, 1.0))
    cos = np.cos(phi)[:, None]
    dvdx = np.gradient(v, lam, axis=-1) / (A_E * cos)
    dudy = np.gradient(u * cos, phi, axis=-2) / (A_E * cos)
    return (dvdx - dudy + 2 * OMEGA * np.sin(phi)[:, None])[:, 1:-1, 1:-1]


FACTORS = {'vws': np.hypot(u200 - u850, v200 - v850)[:, 1:-1, 1:-1],
           'dudy500': np.gradient(u500.astype(float), np.deg2rad(np.arange(41, -1, -1.0)) * A_E, axis=1)[:, 1:],
           'omega500': omega500,
           'eta850': absolute_vorticity(u850, v850)}
with nc.Dataset(LAND_MASK) as d:
    ocean = np.asarray(d.variables['lsm'][0])[40::4, ::4] < 0.5
DOMAIN = ocean & (LAT2D <= 30)


def dgpi(f):
    """sum of the monthly DGPI in each year"""
    log = (-1.7 * np.log(2.0 + 0.1 * f['vws'])
           + 2.3 * np.log(np.clip(5.5 - f['dudy500'] * 1e5, 0.05, None))
           + 3.3 * np.log(np.clip(5.0 - 20.0 * f['omega500'], 0.05, None))
           + 2.4 * np.log(5.5 + np.abs(f['eta850'] * 1e5)) - 11.8)
    return np.where(DOMAIN, np.maximum(np.exp(log) - 1.0, 0.0), 0.0).reshape(NY, 6, *DOMAIN.shape).sum(axis=1)


def centroid_lat(field):
    w = field * np.cos(np.deg2rad(LAT2D))
    return np.sum(w * LAT2D, axis=(1, 2)) / np.sum(w, axis=(1, 2))


climatology = {k: np.tile(f.reshape(NY, 6, *DOMAIN.shape).mean(axis=0), (NY, 1, 1)) for k, f in FACTORS.items()}
DGPI = dgpi(FACTORS)
out = {'lat': LAT, 'lon': LON, 'centroid_all': centroid_lat(DGPI)}
for k, f in FACTORS.items():
    out['centroid_' + k] = centroid_lat(dgpi(climatology | {k: f}))

# ==================== TC genesis ====================
lon, lat, year, first = read_points()
lon, lat, year = lon[first], lat[first], year[first]
out['genesis_lat'] = np.array([lat[year == y].mean() for y in YEARS])
edges = np.append(LAT[::-1], 41) - 0.5, np.append(LON, 181) - 0.5
genesis = np.stack([gaussian_filter(np.histogram2d(lat[year == y], lon[year == y], bins=edges)[0][::-1], 1.5, mode='constant')
                    for y in YEARS])

# ==================== regression on the ridge latitude ====================
ridge = yearly_ridge('Tv1979')


def detrend(y):
    y = y - y.mean(axis=0)
    return y - np.sum(YEAR * y, axis=0) / np.sum(YEAR ** 2) * YEAR


def regression(field):
    """slope per degree of ridge latitude and p-value at each grid point, linear trends removed"""
    x, y = detrend(ridge[:, None, None]), detrend(field)
    slope = np.sum(x * y, axis=0) / np.sum(x ** 2)
    with np.errstate(invalid='ignore', divide='ignore'):
        r = np.sum(x * y, axis=0) / np.sqrt(np.sum(x ** 2) * np.sum(y ** 2, axis=0))
        t = np.nan_to_num(r * np.sqrt((NY - 3) / (1 - r ** 2)))
    return slope, 2 * stats.t.sf(np.abs(t), NY - 3)


out['slope_DGPI'], out['p_DGPI'] = regression(DGPI)
out['slope_genesis'], out['p_genesis'] = regression(genesis)

path = DATA + 'DGPI_ridge.npz'
np.savez(path + '.tmp.npz', **out)
os.replace(path + '.tmp.npz', path)
print('saved', path)
