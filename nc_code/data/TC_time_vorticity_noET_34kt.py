# -*- coding: utf-8 -*-
"""
850 hPa relative vorticity at TC times
Input : data/TC_time_1979_2024_noET_34kt.nc, ERA5 u and v at TC times
Output: data/TC_time_vorticity_noET_34kt.nc
"""

import os
import multiprocessing as mp
from datetime import datetime

import numpy as np
import netCDF4 as nc


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
ERA5_UV_TC_DIR = '/Dellwork4/cwuchiu/UV_TC_noET_34kt/'                              # u, v at TC times
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
R_EARTH = 6371.0          # km


# ==================== main ====================


UNITS = 'hours since 1970-01-01 00:00:00'
R = R_EARTH * 1000
COSLAT = np.cos(np.deg2rad(LAT))[:, None]


def vorticity(time):
    """dv/dx - d(u cos(lat)) / (cos(lat) dy)"""
    with nc.Dataset(f'{ERA5_UV_TC_DIR}{time}.nc') as d:
        k = list(d.variables['pressure_level'][:]).index(850)
        u, v = (np.array(d.variables[x][0, k]) for x in ('u', 'v'))
    dv_dx = np.gradient(v, np.deg2rad(LON), axis=1) / (R * COSLAT)
    return dv_dx - np.gradient(u * COSLAT, np.deg2rad(LAT), axis=0) / (R * COSLAT)


if __name__ == '__main__':
    with nc.Dataset(DATA + 'TC_time_1979_2024_noET_34kt.nc') as d:
        times = np.array(d.variables['time'][:])
    out = DATA + 'TC_time_vorticity_noET_34kt.nc'
    with nc.Dataset(out + '.tmp', 'w') as d, mp.Pool(24) as pool:
        for name, n in (('time', len(times)), ('lat', len(LAT)), ('lon', len(LON))):
            d.createDimension(name, n)
        v = d.createVariable('time', 'f8', ('time',))
        v.units = UNITS
        v[:] = nc.date2num([datetime.strptime(str(t), '%Y%m%d%H') for t in times], UNITS)
        d.createVariable('lat', 'f4', ('lat',))[:] = LAT
        d.createVariable('lon', 'f4', ('lon',))[:] = LON
        v = d.createVariable('vort_850', 'f4', ('time', 'lat', 'lon'), zlib=True, chunksizes=(1, len(LAT), len(LON)))
        v.units = 's-1'
        for i, field in enumerate(pool.imap(vorticity, times, chunksize=8)):
            v[i] = field
    os.replace(out + '.tmp', out)
    print('saved', out)
