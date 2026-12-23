# -*- coding: utf-8 -*-
"""
Monsoon trough (MT) axis at TC times, selected from the hourly axis
Input : data/TC_time_1979_2024_noET_34kt.nc, data/MT_hourly.nc
Output: data/TC_time_MT_noET_34kt.nc (latitude of the axis at each longitude)
"""

import os
from datetime import datetime

import numpy as np
import netCDF4 as nc


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
YEARS = np.arange(1979, 2025)
NY, NM = len(YEARS), len(YEARS) * 6
DAYS = np.array([30, 31, 31, 30, 31, 30])                # days of each month, Jun-Nov
HOURS = np.tile(DAYS * 24, NY)                           # hours of each month in the hourly files
START = np.concatenate([[0], np.cumsum(HOURS)[:-1]])     # first hour of each month


def month_index(year, month):
    """index of a month in the 276 Jun-Nov months of 1979-2024"""
    return (int(year) - 1979) * 6 + int(month) - 6


# ==================== main ====================


UNITS = 'hours since 1970-01-01 00:00:00'

with nc.Dataset(DATA + 'TC_time_1979_2024_noET_34kt.nc') as d:
    times = [datetime.strptime(str(t), '%Y%m%d%H') for t in d.variables['time'][:]]
hour = [START[month_index(t.year, t.month)] + (t.day - 1) * 24 + t.hour for t in times]
with nc.Dataset(DATA + 'MT_hourly.nc') as d:
    axis = np.array(d.variables['mt_lat_hourly'][:])[hour]

out = DATA + 'TC_time_MT_noET_34kt.nc'
with nc.Dataset(out + '.tmp', 'w') as d:
    d.createDimension('time', len(times))
    d.createDimension('lon', len(LON))
    v = d.createVariable('time', 'f8', ('time',))
    v.units = UNITS
    v[:] = nc.date2num(times, UNITS)
    d.createVariable('lon', 'f4', ('lon',))[:] = LON
    v = d.createVariable('mt_lat', 'f4', ('time', 'lon'), zlib=True)
    v.units = 'degrees_north'
    v[:] = axis
os.replace(out + '.tmp', out)
print('saved', out)
