# -*- coding: utf-8 -*-
"""
Monthly means of the layer-mean virtual temperature and of the 500 hPa geopotential height
Input : data/Tvbar_hourly.nc
Output: data/Tvbar_hgt_monthly.nc (Tvbar_m, hgt500_m; 276 months)
"""

import os
from multiprocessing import Pool

import netCDF4 as nc
import numpy as np


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
YEARS = np.arange(1979, 2025)
NY, NM = len(YEARS), len(YEARS) * 6
DAYS = np.array([30, 31, 31, 30, 31, 30])                # days of each month, Jun-Nov
HOURS = np.tile(DAYS * 24, NY)                           # hours of each month in the hourly files
START = np.concatenate([[0], np.cumsum(HOURS)[:-1]])     # first hour of each month


# ==================== main ====================


N_WORKERS = 24


def month_mean(args):
    name, m = args
    with nc.Dataset(DATA + 'Tvbar_hourly.nc') as d:
        return np.array(d.variables[name][START[m]:START[m] + HOURS[m]], float).mean(axis=0)


if __name__ == '__main__':
    out = DATA + 'Tvbar_hgt_monthly.nc'
    with nc.Dataset(out + '.tmp', 'w') as ds, Pool(N_WORKERS) as pool:
        ds.createDimension('time', NM)
        ds.createDimension('lat', len(LAT))
        ds.createDimension('lon', len(LON))
        for name in ('hgt500', 'Tvbar'):
            v = ds.createVariable(name + '_m', 'f4', ('time', 'lat', 'lon'))
            v[:] = np.array(pool.map(month_mean, [(name, m) for m in range(NM)]))
    os.replace(out + '.tmp', out)
    print('saved', out)
