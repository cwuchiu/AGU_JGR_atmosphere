# -*- coding: utf-8 -*-
"""
Hourly 850 hPa shear vorticity index: mean u of 5-15N, 100-130E minus mean u of 20-30N, 110-140E
Input : ERA5 hourly files on pressure levels
Output: data/shear_vorticity_hourly_new.nc (SV850)
"""

import os
from multiprocessing import Pool

import netCDF4 as nc
import numpy as np


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
ERA5_DAILY_DIR = '/Dellwork4/cwuchiu/daily/'                                        # hourly fields on pressure levels
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
LON2D, LAT2D = np.meshgrid(LON, LAT)
YEARS = np.arange(1979, 2025)
MONTHS = np.arange(6, 12)
DAYS = np.array([30, 31, 31, 30, 31, 30])                # days of each month, Jun-Nov


# ==================== main ====================


N_WORKERS = 24
SOUTH = (LAT2D >= 5) & (LAT2D <= 15) & (LON2D >= 100) & (LON2D <= 130)
NORTH = (LAT2D >= 20) & (LAT2D <= 30) & (LON2D >= 110) & (LON2D <= 140)


def read_day(date):
    """24 hours of the index"""
    with nc.Dataset(ERA5_DAILY_DIR + 'Hourly_%d_%02d_%02d.nc' % date) as d:
        u = np.array(d.variables['u'][:, int(np.argmin(abs(d.variables['pressure_level'][:] - 850)))], float)
    return u[:, SOUTH].mean(axis=1) - u[:, NORTH].mean(axis=1)


if __name__ == '__main__':
    dates = [(y, m, day) for y in YEARS for m, n in zip(MONTHS, DAYS) for day in range(1, n + 1)]
    with Pool(N_WORKERS) as pool:
        sv850 = np.concatenate(pool.map(read_day, dates, chunksize=8))
    out = DATA + 'shear_vorticity_hourly_new.nc'
    with nc.Dataset(out + '.tmp', 'w') as ds:
        ds.createDimension('time', len(sv850))
        ds.createVariable('SV850', 'f4', ('time',))[:] = sv850
    os.replace(out + '.tmp', out)
    print('saved', out)
