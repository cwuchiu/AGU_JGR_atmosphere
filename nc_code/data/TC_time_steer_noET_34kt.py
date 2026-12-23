# -*- coding: utf-8 -*-
"""
300-850 hPa steering flow (pressure-weighted mean wind) at TC times
Input : data/TC_time_1979_2024_noET_34kt.nc, ERA5 u and v at TC times
Output: data/TC_time_steer_noET_34kt.nc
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


# ==================== main ====================


UNITS = 'hours since 1970-01-01 00:00:00'


def steering(time):
    """vertical mean of u and v, trapezoidal rule"""
    with nc.Dataset(f'{ERA5_UV_TC_DIR}{time}.nc') as d:
        p = np.array(d.variables['pressure_level'][:])
        k = np.where((p >= 300) & (p <= 850))[0]
        weight = (p[k[:-1]] - p[k[1:]]) / (p[k[0]] - p[k[-1]])
        wind = [np.array(d.variables[x][0, k]) for x in ('u', 'v')]
    return [np.sum(0.5 * (x[:-1] + x[1:]) * weight[:, None, None], axis=0) for x in wind]


if __name__ == '__main__':
    with nc.Dataset(DATA + 'TC_time_1979_2024_noET_34kt.nc') as d:
        times = np.array(d.variables['time'][:])
    out = DATA + 'TC_time_steer_noET_34kt.nc'
    with nc.Dataset(out + '.tmp', 'w') as d, mp.Pool(24) as pool:
        for name, n in (('time', len(times)), ('lat', len(LAT)), ('lon', len(LON))):
            d.createDimension(name, n)
        v = d.createVariable('time', 'f8', ('time',))
        v.units = UNITS
        v[:] = nc.date2num([datetime.strptime(str(t), '%Y%m%d%H') for t in times], UNITS)
        d.createVariable('lat', 'f4', ('lat',))[:] = LAT
        d.createVariable('lon', 'f4', ('lon',))[:] = LON
        u, v = (d.createVariable(name, 'f4', ('time', 'lat', 'lon'), zlib=True, complevel=1, chunksizes=(1, len(LAT), len(LON)))
                for name in ('U_steer', 'V_steer'))
        u.units = v.units = 'm s-1'
        for i, (us, vs) in enumerate(pool.imap(steering, times, chunksize=8)):
            u[i], v[i] = us, vs
    os.replace(out + '.tmp', out)
    print('saved', out)
