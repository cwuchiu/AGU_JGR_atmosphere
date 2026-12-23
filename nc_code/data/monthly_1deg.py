# -*- coding: utf-8 -*-
"""
Monthly fields on a 1-degree grid, Jun-Nov 1979-2024 (276 months)
  u850, v850, u200, v200   41N-1S, 99-181E, m s-1
  u500                     41N-0, 100-180E, m s-1, mean of the hourly values
  omega500                 40N-0, 100-180E, Pa s-1
Input : data/UV_hourly_500.nc, ERA5 monthly u, v and omega
Output: data/monthly_1deg.npz
"""
import os
from multiprocessing import Pool

os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
import netCDF4 as nc


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
ERA5_W_MONTHLY = '/Dellwork5/cwuchiu/SH/Monthly_W_1979-2024_pre.nc'
ERA5_UV_MONTHLY = '/Dellwork4/cwuchiu/Monthly_UV/Monthly_UV.nc'
YEARS = np.arange(1979, 2025)
NY, NM = len(YEARS), len(YEARS) * 6
DAYS = np.array([30, 31, 31, 30, 31, 30])                # days of each month, Jun-Nov
HOURS = np.tile(DAYS * 24, NY)                           # hours of each month in the hourly files
START = np.concatenate([[0], np.cumsum(HOURS)[:-1]])     # first hour of each month


# ==================== main ====================


N_PROC = 24
JUN_NOV = (np.arange(NY)[:, None] * 12 + np.arange(5, 11)).ravel()    # months of a file that starts in January 1979


def box(north, south, west, east):
    """latitude and longitude slices of the global 0.25-degree grid"""
    return slice(4 * (90 - north), 4 * (90 - south) + 1), slice(4 * west, 4 * east + 1)


def level(d, hpa):
    return int(np.where(np.isclose(d.variables['pressure_level'][:], hpa))[0][0])


def u500_month(idx):
    """monthly mean of the hourly u500"""
    with nc.Dataset(DATA + 'UV_hourly_500.nc') as d:
        u = np.asarray(d.variables['U'][START[idx]:START[idx] + HOURS[idx]], np.float32)
    return u.mean(axis=0)[36::4, ::4]


if __name__ == '__main__':
    out = {}
    with nc.Dataset(ERA5_UV_MONTHLY) as d:
        for name in ('u850', 'v850', 'u200', 'v200'):
            field = d.variables[name[0]][(slice(0, NM), level(d, float(name[1:]))) + box(41, -1, 99, 181)]
            out[name] = np.asarray(field, float)[:, ::4, ::4]
    with nc.Dataset(ERA5_W_MONTHLY) as d:
        field = d.variables['w'][(slice(None), level(d, 500)) + box(40, 0, 100, 180)]
        out['omega500'] = np.asarray(field, float)[JUN_NOV, ::4, ::4]
    with Pool(N_PROC) as pool:
        out['u500'] = np.stack(pool.map(u500_month, range(NM), chunksize=1))

    path = DATA + 'monthly_1deg.npz'
    np.savez(path + '.tmp.npz', **out)
    os.replace(path + '.tmp.npz', path)
    print('saved', path)
