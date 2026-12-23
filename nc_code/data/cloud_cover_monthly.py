# -*- coding: utf-8 -*-
"""
Monthly mean of the hourly total cloud cover
Input : ERA5 hourly total cloud cover
Output: data/cloud_cover_monthly.nc (tcc, %)
"""

import os
from multiprocessing import Pool

import numpy as np
import netCDF4 as nc


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
ERA5_TCC_HOURLY_DIR = '/Dellwork4/cwuchiu/tcc_nc/'
YEARS = np.arange(1979, 2025)
NY, NM = len(YEARS), len(YEARS) * 6
DAYS = np.array([30, 31, 31, 30, 31, 30])                # days of each month, Jun-Nov
HOURS = np.tile(DAYS * 24, NY)                           # hours of each month in the hourly files
START = np.concatenate([[0], np.cumsum(HOURS)[:-1]])     # first hour of each month


# ==================== main ====================


N_PROC = 12


def year(y):
    """monthly means of one year: (6, 201, 321)"""
    with nc.Dataset(ERA5_TCC_HOURLY_DIR + f'tcc_{y}.nc') as d:
        tcc = d.variables['tcc']
        return np.stack([np.asarray(tcc[START[m]:START[m] + HOURS[m]], np.float32).mean(axis=0) * 100
                         for m in range(6)])


if __name__ == '__main__':
    with Pool(N_PROC) as pool:
        tcc = np.concatenate(pool.map(year, YEARS, chunksize=1))
    out = DATA + 'cloud_cover_monthly.nc'
    with nc.Dataset(out + '.tmp', 'w') as d:
        for name, n in (('month', NM), ('lat', 201), ('lon', 321)):
            d.createDimension(name, n)
        d.createVariable('tcc', 'f4', ('month', 'lat', 'lon'), zlib=True)[:] = tcc
    os.replace(out + '.tmp', out)
    print('saved', out)
