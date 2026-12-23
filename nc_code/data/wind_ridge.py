# -*- coding: utf-8 -*-
"""
Monthly mean latitude of the WNPSH wind ridge
  zero of the hourly u500 from easterly (south) to westerly (north) over 5-45N, the one with the highest Z500 at each longitude,
  averaged over the longitudes 100E-180 and the hours of each month
Input : data/Tvbar_hourly.nc (Z500), data/UV_hourly_500.nc
Output: data/wind_ridge.nc
"""
import os
from multiprocessing import Pool

os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
import netCDF4 as nc

import warnings


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
cm_LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
YEARS = np.arange(1979, 2025)
NY, NM = len(YEARS), len(YEARS) * 6
DAYS = np.array([30, 31, 31, 30, 31, 30])                # days of each month, Jun-Nov
HOURS = np.tile(DAYS * 24, NY)                           # hours of each month in the hourly files
START = np.concatenate([[0], np.cumsum(HOURS)[:-1]])     # first hour of each month


def nanmean(a, axis=None):
    """mean without missing values, NaN where all values are missing"""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a, axis=axis)


# ==================== main ====================


N_PROC = 24
ROWS = slice(20, 181)                                      # 45-5N
LAT = cm_LAT[ROWS][::-1].astype(np.float32)                # south to north


def ridge_month(idx):
    """monthly mean ridge latitude"""
    s = slice(START[idx], START[idx] + HOURS[idx])
    with nc.Dataset(DATA + 'Tvbar_hourly.nc') as d:
        z = np.asarray(d.variables['hgt500'][s, ROWS], np.float32)[:, ::-1]
    with nc.Dataset(DATA + 'UV_hourly_500.nc') as d:
        u = np.asarray(d.variables['U'][s, ROWS], np.float32)[:, ::-1]
    u0, u1, z0, z1 = u[:, :-1], u[:, 1:], z[:, :-1], z[:, 1:]
    zero = (u0 < 0) & (u1 >= 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        w = np.where(zero, -u0 / (u1 - u0), 0)
    z_zero = np.where(zero, z0 + w * (z1 - z0), -np.inf)
    k = z_zero.argmax(axis=1)[:, None]
    lat = LAT[:-1, None] + w * np.diff(LAT)[:, None]
    lat = np.where(zero.any(axis=1), np.take_along_axis(lat, k, axis=1)[:, 0], np.nan)
    return nanmean(nanmean(lat, axis=1))


if __name__ == '__main__':
    with Pool(N_PROC) as pool:
        ridge = pool.map(ridge_month, range(NM), chunksize=1)
    out = DATA + 'wind_ridge.nc'
    with nc.Dataset(out + '.tmp', 'w') as d:
        d.createDimension('month', NM)
        v = d.createVariable('ridge_lat', 'f8', ('month',))
        v[:] = ridge
        v.units = 'degrees_north'
    os.replace(out + '.tmp', out)
    print('saved', out)
