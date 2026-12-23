# -*- coding: utf-8 -*-
"""
Monsoon trough (MT) axis of every hour, Jun-Nov 1979-2024: zero line of the 850 hPa zonal wind between westerlies
(south) and easterlies (north), tracked east and west from the point nearest to 15N within 110-150E
Input : data/UV_hourly_850.nc
Output: data/MT_hourly.nc (latitude of the axis at each longitude, its mean, and the longitude of the eastern end)
"""

import os
import multiprocessing as mp
import warnings

import numpy as np
import netCDF4 as nc


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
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


LAT_S = LAT[::-1][LAT[::-1] <= 45]                              # search range, south to north
ANCHOR = np.where((LON >= 110) & (LON <= 150))[0]
MAX_JUMP = 10.0                                                       # degrees between neighboring longitudes


def mt_axis(u):
    """latitude of the MT axis at each longitude; u: (lat, lon), north to south"""
    u = u[::-1][:len(LAT_S)]
    i, j = np.where((u[:-1] > 0) & (u[1:] < 0))
    zero = LAT_S[i] - u[i, j] / (u[i + 1, j] - u[i, j]) * (LAT_S[i + 1] - LAT_S[i])
    zero = [zero[j == k] for k in range(len(LON))]

    axis = np.full(len(LON), np.nan)
    start, dist = None, np.inf
    for k in ANCHOR:
        if len(zero[k]):
            lat = zero[k][np.argmin(np.abs(zero[k] - 15))]
            if 5 <= lat <= 35 and abs(lat - 15) < dist:
                start, dist, axis[:] = k, abs(lat - 15), np.nan
                axis[k] = lat
    if start is None:
        return axis
    for longitudes in (range(start + 1, len(LON)), range(start - 1, -1, -1)):
        lat = axis[start]
        for k in longitudes:
            if not len(zero[k]):
                break
            near = zero[k][np.argmin(np.abs(zero[k] - lat))]
            if abs(near - lat) > MAX_JUMP:
                break
            axis[k] = lat = near
    return axis


def one_month(im):
    with nc.Dataset(DATA + 'UV_hourly_850.nc') as d:
        u = d.variables['U']
        return np.array([mt_axis(np.array(u[t], float)) for t in range(START[im], START[im] + HOURS[im])], np.float32)


if __name__ == '__main__':
    with mp.Pool(24) as pool:
        axis = np.concatenate(pool.map(one_month, range(NM), chunksize=1))
    east = np.where(np.isfinite(axis), LON, -np.inf).max(axis=1)
    out = DATA + 'MT_hourly.nc'
    with nc.Dataset(out + '.tmp', 'w') as d:
        d.createDimension('time', len(axis))
        d.createDimension('lon', len(LON))
        d.createVariable('lon', 'f4', ('lon',))[:] = LON
        v = d.createVariable('mt_lat_hourly', 'f4', ('time', 'lon'), zlib=True)
        v.long_name, v.units = 'latitude of the MT axis at each longitude', 'degrees_north'
        v[:] = axis
        v = d.createVariable('mt_mean_hourly', 'f4', ('time',))
        v.long_name, v.units = 'mean latitude of the MT axis', 'degrees_north'
        v[:] = nanmean(axis, axis=1)
        v = d.createVariable('mt_east_hourly', 'f4', ('time',))
        v.long_name, v.units = 'longitude of the eastern end of the MT', 'degrees_east'
        v[:] = np.where(np.isfinite(east), east, np.nan)
    os.replace(out + '.tmp', out)
    print('saved', out)
