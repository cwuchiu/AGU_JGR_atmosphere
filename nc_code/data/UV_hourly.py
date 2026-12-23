# -*- coding: utf-8 -*-
"""
Hourly zonal wind at 850 and 500 hPa, Jun-Nov 1979-2024
Input : ERA5 hourly files on pressure levels
Output: data/UV_hourly_850.nc, data/UV_hourly_500.nc (U)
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


# ==================== main ====================


N_WORKERS = 24
LEVELS = (850, 500)


def read_day(date):
    """24 hours of u at both levels"""
    with nc.Dataset(ERA5_DAILY_DIR + 'Hourly_%d_%02d_%02d.nc' % date) as d:
        p = np.array(d.variables['pressure_level'][:])
        return [np.array(d.variables['u'][:, int(np.argmin(abs(p - level)))]) for level in LEVELS]


if __name__ == '__main__':
    dates = [(y, m, day) for y in YEARS for m, n in zip(MONTHS, DAYS) for day in range(1, n + 1)]
    outs = [DATA + f'UV_hourly_{level}.nc' for level in LEVELS]
    files = [nc.Dataset(out + '.tmp', 'w') for out in outs]
    for ds in files:
        for name, n in (('time', None), ('lat', len(LAT)), ('lon', len(LON))):
            ds.createDimension(name, n)
        ds.createVariable('U', 'f4', ('time', 'lat', 'lon'), zlib=True)
    with Pool(N_WORKERS) as pool:
        for i, day in enumerate(pool.imap(read_day, dates)):
            for ds, u in zip(files, day):
                ds.variables['U'][24 * i:24 * i + 24] = u
    for ds, out in zip(files, outs):
        ds.close()
        os.replace(out + '.tmp', out)
        print('saved', out)
