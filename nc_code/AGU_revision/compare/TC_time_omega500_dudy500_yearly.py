# -*- coding: utf-8 -*-
"""
Yearly mean 500 hPa vertical velocity and meridional gradient of the 500 hPa zonal wind at TC times, Jun-Nov 1979-2024
  omega500: monthly mean field of the month of each TC time; dudy500: from the hourly zonal wind
Input : data/TC_time_1979_2024_noET_34kt.nc, data/UV_hourly_500.nc, ERA5 monthly vertical velocity
Output: compare/TC_time_omega500_dudy500_yearly.npz
"""

import os
from multiprocessing import Pool

import numpy as np
import netCDF4 as nc


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
CMP = '/Dellwork4/cwuchiu/AGU_revision/compare/'
ERA5_W_MONTHLY = '/Dellwork5/cwuchiu/SH/Monthly_W_1979-2024_pre.nc'
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
YEARS = np.arange(1979, 2025)
MONTHS = np.arange(6, 12)
DAYS = np.array([30, 31, 31, 30, 31, 30])                # days of each month, Jun-Nov
NY = len(YEARS)
R_EARTH = 6371.0          # km


# ==================== main ====================


HOURS = np.tile(DAYS * 24, NY)
START = np.concatenate([[0], np.cumsum(HOURS)[:-1]])
Y = np.deg2rad(LAT) * R_EARTH * 1000


def year_mean(y):
    """sums over the TC times of one year: zonal wind (hourly) and vertical velocity (monthly mean)"""
    u, w, n = np.zeros((len(LAT), len(LON))), np.zeros((len(LAT), len(LON))), 0
    with nc.Dataset(DATA + 'UV_hourly_500.nc') as d:
        for m in MONTHS:
            t = TIME[TIME // 10000 == y * 100 + m]
            if not len(t):
                continue
            im = (y - 1979) * 6 + m - 6
            hour = (t // 100 % 100 - 1) * 24 + t % 100
            block = np.array(d.variables['U'][START[im]:START[im] + HOURS[im]])
            u += block[hour].sum(axis=0, dtype=np.float64)
            w += OMEGA[im] * len(t)
            n += len(t)
    return np.gradient(u / n, Y, axis=0), w / n, n


with nc.Dataset(DATA + 'TC_time_1979_2024_noET_34kt.nc') as d:
    TIME = np.array(d.variables['time'][:]).astype(np.int64)
with nc.Dataset(ERA5_W_MONTHLY) as d:
    la, lo = np.array(d.variables['latitude'][:]), np.array(d.variables['longitude'][:])
    j, i = int(np.argmin(np.abs(la - LAT[0]))), int(np.argmin(np.abs(lo - LON[0])))
    k = int(np.argmin(np.abs(np.array(d.variables['pressure_level'][:]) - 500)))
    OMEGA = np.array(d.variables['w'][:, k, j:j + len(LAT), i:i + len(LON)], float).reshape(NY, 12, len(LAT), len(LON))[:, 5:11]
    OMEGA = OMEGA.reshape(NY * 6, len(LAT), len(LON))


if __name__ == '__main__':
    with Pool(12) as pool:
        res = pool.map(year_mean, YEARS, chunksize=1)
    out = CMP + 'TC_time_omega500_dudy500_yearly.npz'
    np.savez_compressed(out + '.tmp.npz', omega500=np.array([r[1] for r in res], np.float32), dudy500=np.array([r[0] for r in res], np.float32),
                        count=np.array([r[2] for r in res]), years=YEARS, lat=LAT, lon=LON)
    os.replace(out + '.tmp.npz', out)
    print('saved', out, 'TC times per year:', [r[2] for r in res], 'total', sum(r[2] for r in res))
