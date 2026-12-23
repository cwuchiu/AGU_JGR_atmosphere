# -*- coding: utf-8 -*-
"""
Polynomial fit of the domain-mean virtual temperature (Tv) anomaly and monthly adjustment of Z500
  adjustment = 20.3 * (fit - Jun-Nov mean of the first year), zero before the first year
Input : data/Tvbar_hgt_monthly.nc
Output: data/fit_curve.nc (offset_1979, offset_2004: adjustment starting in 1979 and 2004, gpm)
"""

import os

import numpy as np
import netCDF4 as nc
from numpy.polynomial import legendre as leg


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
LON2D, LAT2D = np.meshgrid(LON, LAT)
COSLAT2D = np.cos(np.deg2rad(LAT2D))
YEARS = np.arange(1979, 2025)
NY, NM = len(YEARS), len(YEARS) * 6
COEF_HYPSO = 20.3         # gpm K-1, Rd/g0 * ln(1000/500)


def month_index(year, month):
    """index of a month in the 276 Jun-Nov months of 1979-2024"""
    return (int(year) - 1979) * 6 + int(month) - 6


# ==================== main ====================


MAX_ORDER = 8

with nc.Dataset(DATA + 'Tvbar_hgt_monthly.nc') as d:
    tv = np.array(d.variables['Tvbar_m'][:])


def domain_anomaly(start):
    """area-weighted mean Tv anomaly from the monthly climatology of start-2024"""
    x = tv[month_index(start, 6):].reshape(-1, 6, 201, 321)
    x = (x - x.mean(axis=0)).reshape(-1, 201, 321)
    return np.sum(x * COSLAT2D, axis=(1, 2)) / COSLAT2D.sum()


def fit(y, order):
    """Legendre polynomial fit on the month index scaled to [-1, 1]"""
    x = np.linspace(-1.0, 1.0, len(y))
    return leg.legval(x, leg.legfit(x, y, order))


def aic(y, order):
    """Akaike information criterion"""
    return len(y) * np.log(np.mean((y - fit(y, order)) ** 2)) + 2 * (order + 1)


out = DATA + 'fit_curve.nc'
with nc.Dataset(out + '.tmp', 'w') as d:
    d.createDimension('month', NM)
    for start in (1979, 2004):
        y = domain_anomaly(start)
        order = 1 + int(np.argmin([aic(y, k) for k in range(1, MAX_ORDER + 1)]))
        offset = np.zeros(NM)
        offset[month_index(start, 6):] = COEF_HYPSO * (fit(y, order) - y[:6].mean())
        v = d.createVariable(f'offset_{start}', 'f8', ('month',))
        v[:] = offset
        v.units = 'gpm'
        v.order = order
os.replace(out + '.tmp', out)
print('saved', out)
