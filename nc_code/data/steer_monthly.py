# -*- coding: utf-8 -*-
"""
Monthly 300-850 hPa mean steering flow (pressure weighted), Jun-Nov 1979-2025
Input : ERA5 monthly u, v on pressure levels
Output: data/Monthly_steering_1979_2025_300-850hPa.nc (U_steer, V_steer)
"""

import os

import netCDF4 as nc
import numpy as np


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
ERA5_UV_MONTHLY = '/Dellwork4/cwuchiu/Monthly_UV/Monthly_UV.nc'
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)


def wnp_index(lat, lon):
    """slices of a global 0.25-degree grid (north to south) for 100E-180, 0-50N"""
    j, i = int(np.argmin(np.abs(lat - LAT[0]))), int(np.argmin(np.abs(lon - LON[0])))
    return slice(j, j + len(LAT)), slice(i, i + len(LON))


# ==================== main ====================


out = DATA + 'Monthly_steering_1979_2025_300-850hPa.nc'
with nc.Dataset(ERA5_UV_MONTHLY) as d, nc.Dataset(out + '.tmp', 'w') as ds:
    j, i = wnp_index(np.array(d.variables['latitude'][:]), np.array(d.variables['longitude'][:]))
    p = np.array(d.variables['pressure_level'][:])
    k = np.where((p <= 850) & (p >= 300))[0]                                # 850 to 300 hPa
    dp = -np.diff(p[k]) / (850 - 300)
    ds.createDimension('month', d.variables['u'].shape[0])
    ds.createDimension('latitude', len(LAT))
    ds.createDimension('longitude', len(LON))
    ds.createVariable('latitude', 'f4', ('latitude',))[:] = LAT
    ds.createVariable('longitude', 'f4', ('longitude',))[:] = LON
    for name, new in (('u', 'U_steer'), ('v', 'V_steer')):
        x = np.array(d.variables[name][:, k[0]:k[-1] + 1, j, i], float)
        v = ds.createVariable(new, 'f4', ('month', 'latitude', 'longitude'))
        v[:] = np.einsum('k,tkji->tji', dp, 0.5 * (x[:, :-1] + x[:, 1:]))
os.replace(out + '.tmp', out)
print('saved', out)
