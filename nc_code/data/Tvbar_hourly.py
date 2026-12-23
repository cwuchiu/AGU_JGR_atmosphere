# -*- coding: utf-8 -*-
"""
Hourly 500-1000 hPa layer-mean virtual temperature (ln p weighted) and 500 hPa geopotential height z/9.8
Input : ERA5 hourly files on pressure levels
Output: data/Tvbar_hourly.nc (Tvbar, hgt500)
"""

import os
from multiprocessing import Pool

import netCDF4 as nc
import numpy as np


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
ERA5_DAILY_DIR = '/Dellwork4/cwuchiu/daily/'                                        # hourly fields on pressure levels
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
YEARS = np.arange(1979, 2025)
MONTHS = np.arange(6, 12)
DAYS = np.array([30, 31, 31, 30, 31, 30])                # days of each month, Jun-Nov
G0 = 9.8                  # m s-2


# ==================== main ====================


N_WORKERS = 24


def read_day(date):
    """24 hours of Tvbar and hgt500"""
    with nc.Dataset(ERA5_DAILY_DIR + 'Hourly_%d_%02d_%02d.nc' % date) as d:
        p = np.array(d.variables['pressure_level'][:])                     # 1000 to 500 hPa
        tv = np.array(d.variables['t'][:]) * (1 + 0.608 * np.array(d.variables['q'][:]))
        hgt500 = np.array(d.variables['z'][:, int(np.argmin(abs(p - 500)))]) / G0
    weight = -np.diff(np.log(p)) / np.log(1000 / 500)
    return np.einsum('k,tkji->tji', weight, 0.5 * (tv[:, :-1] + tv[:, 1:])), hgt500


if __name__ == '__main__':
    dates = [(y, m, day) for y in YEARS for m, n in zip(MONTHS, DAYS) for day in range(1, n + 1)]
    out = DATA + 'Tvbar_hourly.nc'
    with nc.Dataset(out + '.tmp', 'w') as ds, Pool(N_WORKERS) as pool:
        ds.createDimension('time', None)
        ds.createDimension('lat', len(LAT))
        ds.createDimension('lon', len(LON))
        time = ds.createVariable('time', 'i4', ('time',))
        fields = [ds.createVariable(name, 'f4', ('time', 'lat', 'lon'), zlib=True) for name in ('Tvbar', 'hgt500')]
        for i, day in enumerate(pool.imap(read_day, dates)):
            time[24 * i:24 * i + 24] = np.arange(24 * i, 24 * i + 24)
            for v, x in zip(fields, day):
                v[24 * i:24 * i + 24] = x
    os.replace(out + '.tmp', out)
    print('saved', out)
