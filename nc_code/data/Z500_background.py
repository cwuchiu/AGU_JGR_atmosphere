# -*- coding: utf-8 -*-
"""
Zonal and meridional mean of Z500 ([Z500], cos-weighted, all longitudes), the background of eddy geopotential height
Input : ERA5 monthly Z500, ERA5 hourly Z500
Output: data/Z500_background.nc (monthly and hourly means over 0-40N and 0-50N, gpm)
"""

import glob
import os
from multiprocessing import Pool

import numpy as np
import netCDF4 as nc


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
ERA5_Z500_HOURLY_DIR = '/Dellwork4/cwuchiu/AGU_review/ERA5_hourly_z500/'            # 0-50N, all longitudes
ERA5_Z_MONTHLY = ('/Dellwork5/cwuchiu/SH/Monthly_1979-2024_pre.nc',                 # Jun-Sep
                  '/Dellwork4/cwuchiu/AGU_review/ERA5_monthly/Monthly_z_1979-2024_ON.nc')   # Oct-Nov
YEARS = np.arange(1979, 2025)
MONTHS = np.arange(6, 12)
NY, NM = len(YEARS), len(YEARS) * 6
DAYS = np.array([30, 31, 31, 30, 31, 30])                # days of each month, Jun-Nov
HOURS = np.tile(DAYS * 24, NY)                           # hours of each month in the hourly files
G0 = 9.8                  # m s-2


def month_index(year, month):
    """index of a month in the 276 Jun-Nov months of 1979-2024"""
    return (int(year) - 1979) * 6 + int(month) - 6


def read_monthly_z500(lat_s=0.0, lat_n=50.0):
    """ERA5 monthly mean Z500 (gpm) of the 276 months at all longitudes: z (276, lat, 1440), lat (north to south), lon"""
    out = None
    for path in ERA5_Z_MONTHLY:
        with nc.Dataset(path) as d:
            d.set_auto_mask(False)
            lat, lon = np.array(d.variables['latitude'][:]), np.array(d.variables['longitude'][:])
            j = np.where((lat >= lat_s - 1e-6) & (lat <= lat_n + 1e-6))[0]
            k = int(np.where(np.isclose(d.variables['pressure_level'][:], 500))[0][0])
            t, z = d.variables['valid_time'], d.variables['z']
            z.set_var_chunk_cache(2 ** 30, 10007, 0.75)
            if out is None:
                out = np.full((NM, len(j), len(lon)), np.nan, dtype=np.float32)
            for it, dt in enumerate(nc.num2date(t[:], t.units)):
                if dt.month in MONTHS and YEARS[0] <= dt.year <= YEARS[-1]:
                    out[month_index(dt.year, dt.month)] = np.asarray(z[it, k, j[0]:j[-1] + 1], np.float32) / G0
    return out, lat[j], lon


# ==================== main ====================


N_PROC = 24
BANDS = {'0_40N': 40.0, '0_50N': 50.0}


def band_mean(profile, lat, north):
    """cos-weighted mean of the zonal mean (time, lat) over 0-north"""
    j = (lat >= -1e-6) & (lat <= north + 1e-6)
    w = np.cos(np.deg2rad(lat[j]))
    return profile[:, j] @ w / w.sum()


def hourly(idx):
    """zonal mean Z500 of each hour in one month: both bands"""
    year, month = int(YEARS[idx // 6]), 6 + idx % 6
    for path in glob.glob(ERA5_Z500_HOURLY_DIR + 'z500_0-50N_JJASON_????-????.nc'):
        y0, y1 = (int(v) for v in os.path.basename(path)[:-3].split('_')[-1].split('-'))
        if y0 <= year <= y1:
            break
    with nc.Dataset(path) as d:
        d.set_auto_mask(False)
        t, lat = d.variables['valid_time'], np.array(d.variables['latitude'][:])
        it = [i for i, v in enumerate(nc.num2date(t[:], t.units)) if v.year == year and v.month == month]
        z = np.asarray(d.variables['z'][it[0]:it[-1] + 1, 0], np.float32) / np.float32(G0)
    profile = z.mean(axis=2, dtype=np.float64)
    return [band_mean(profile, lat, north) for north in BANDS.values()]


if __name__ == '__main__':
    z, lat, _ = read_monthly_z500()
    profile = z.mean(axis=2, dtype=np.float64)
    with Pool(N_PROC) as pool:
        hours = pool.map(hourly, range(NM), chunksize=1)
    out = DATA + 'Z500_background.nc'
    with nc.Dataset(out + '.tmp', 'w') as d:
        d.createDimension('month', NM)
        d.createDimension('hour', HOURS.sum())
        for k, (band, north) in enumerate(BANDS.items()):
            d.createVariable('monthly_' + band, 'f8', ('month',))[:] = band_mean(profile, lat, north)
            d.createVariable('hourly_' + band, 'f8', ('hour',))[:] = np.concatenate([h[k] for h in hours])
    os.replace(out + '.tmp', out)
    print('saved', out)
