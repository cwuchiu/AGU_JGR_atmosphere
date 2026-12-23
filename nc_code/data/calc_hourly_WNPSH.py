# -*- coding: utf-8 -*-
"""
WNPSH indices and occurrence frequency from hourly Z500
  WNPSH: Z500 - level >= 0; level of each definition:
    ERA5                  5880 gpm
    Tv1979, Tv2004        5880 gpm + virtual temperature adjustment starting in 1979 or 2004
    ERA5_T, Tv1979_T      the same with another threshold T (gpm)
    eddy_JJASON_H         [Z500] over 0-40N, Jun-Nov mean of each year, + H gpm
    eddy_JJA_H            [Z500] over 0-40N, Jun-Aug mean of each year, + H gpm
    eddy_0_40N, eddy_0_50N  [Z500] over 0-40N or 0-50N at the same hour
  indices (monthly means of the hourly values):
    area          area of all grid cells in the WNPSH (10^6 km2)
    centroid_lon  centroid longitude of the main region, weighted by (Z500 - level) cos(lat)
    ridge_lat     mean latitude of the Z500 maximum along each longitude
    ridge_hours   number of hours with a ridge
    west          western edge of the main region
    north         northern edge of all grid cells in the WNPSH
    zmax          highest hourly value of Z500 minus the adjustment or the background in the month (gpm)
Input : data/Tvbar_hourly.nc, data/fit_curve.nc, data/Z500_background.nc
Output: data/WNPSH_index.nc, data/WNPSH_frequency.nc (definition Tv1979, % of the hours in each month)
"""
import os
from multiprocessing import Pool

os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
import netCDF4 as nc

import warnings
from scipy.ndimage import label


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
LON2D, LAT2D = np.meshgrid(LON, LAT)
COSLAT2D = np.cos(np.deg2rad(LAT2D))
YEARS = np.arange(1979, 2025)
NY, NM = len(YEARS), len(YEARS) * 6
DAYS = np.array([30, 31, 31, 30, 31, 30])                # days of each month, Jun-Nov
HOURS = np.tile(DAYS * 24, NY)                           # hours of each month in the hourly files
START = np.concatenate([[0], np.cumsum(HOURS)[:-1]])     # first hour of each month
R_EARTH = 6371.0          # km
THRESHOLD = 5880.0        # gpm


def nanmean(a, axis=None):
    """mean without missing values, NaN where all values are missing"""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a, axis=axis)


def tv_offset(start=1979):
    """virtual temperature adjustment of each month (276,) in gpm; start: first year of the adjustment, 1979 or 2004"""
    with nc.Dataset(DATA + 'fit_curve.nc') as d:
        return np.array(d.variables[f'offset_{start}'][:], float)


def cell_area():
    """area of each grid cell (km2), half cells at the edge of the domain"""
    half = abs(LAT[1] - LAT[0]) / 2
    n, s = np.minimum(LAT + half, LAT.max()), np.maximum(LAT - half, LAT.min())
    e, w = np.minimum(LON + half, LON.max()), np.maximum(LON - half, LON.min())
    return R_EARTH ** 2 * (np.sin(np.deg2rad(n)) - np.sin(np.deg2rad(s)))[:, None] * np.deg2rad(e - w)[None, :]


def main_component(field, threshold=THRESHOLD):
    """mask of the 8-connected region at or above the threshold that holds the highest grid point; None without one"""
    mask = field >= threshold
    if not mask.any():
        return None
    labeled, _ = label(mask, structure=np.ones((3, 3), int))
    j = np.argmax(field.max(axis=0))
    return labeled == labeled[np.argmax(field[:, j]), j]


def ridge_latitude(column_max, column_lat, threshold, max_jump=1.0):
    """mean latitude of the ridge followed east and west from the highest column; steps between columns up to max_jump"""
    inside = column_max >= threshold
    if not inside.any():
        return np.nan
    start = int(np.argmax(np.where(inside, column_max, -np.inf)))
    ridge = [column_lat[start]]
    for columns in (range(start + 1, len(LON)), range(start - 1, -1, -1)):
        last = column_lat[start]
        for j in columns:
            if not inside[j] or abs(column_lat[j] - last) > max_jump:
                break
            last = column_lat[j]
            ridge.append(last)
    return np.mean(ridge)


# ==================== main ====================


N_PROC = 40
NAMES = ['area', 'centroid_lon', 'ridge_lat', 'west', 'north', 'ridge_hours', 'zmax']
THRESHOLDS = [5860, 5870, 5890, 5900]
AREA = cell_area() / 1e6


def definitions():
    """{name: (amount subtracted from Z500 at each hour, threshold)}"""
    def hours(monthly):
        return np.repeat(monthly, HOURS)
    with nc.Dataset(DATA + 'Z500_background.nc') as d:
        month40 = np.array(d.variables['monthly_0_40N'][:]).reshape(NY, 6)
        hour40, hour50 = np.array(d.variables['hourly_0_40N'][:]), np.array(d.variables['hourly_0_50N'][:])
    era5, tv1979, tv2004 = np.zeros(HOURS.sum()), hours(tv_offset(1979)), hours(tv_offset(2004))
    out = {'ERA5': (era5, THRESHOLD), 'Tv1979': (tv1979, THRESHOLD), 'Tv2004': (tv2004, THRESHOLD)}
    for t in THRESHOLDS:
        out |= {f'ERA5_{t}': (era5, float(t)), f'Tv1979_{t}': (tv1979, float(t))}
    jjason, jja = (hours(np.repeat(month40[:, :n].mean(axis=1), 6)) for n in (6, 3))
    for h in (0, 8):
        out |= {f'eddy_JJASON_{h}': (jjason, float(h)), f'eddy_JJA_{h}': (jja, float(h))}
    return out | {'eddy_0_40N': (hour40, 0.0), 'eddy_0_50N': (hour50, 0.0)}


def region(f, threshold):
    """area, centroid longitude, western and northern edge of one field"""
    mask = f >= threshold
    if not mask.any():
        return 0.0, np.nan, np.nan, np.nan
    main = main_component(f, threshold)
    w, lon = (f[main] - threshold) * COSLAT2D[main], LON2D[main]
    centroid = np.sum(lon * w) / np.sum(w) if w.sum() > 0 else np.nan
    return AREA[mask].sum(), centroid, lon.min(), LAT[mask.any(axis=1).argmax()]


def month(idx):
    """monthly mean indices (definition, name) and the occurrence frequency of Tv1979"""
    s = slice(START[idx], START[idx] + HOURS[idx])
    with nc.Dataset(DATA + 'Tvbar_hourly.nc') as d:
        z = np.asarray(d.variables['hgt500'][s], np.float64)
    column_lat, highest = LAT[z.argmax(axis=1)], z.max(axis=(1, 2))
    index = np.empty((len(DEF), len(NAMES)))
    for k, (name, (sub, threshold)) in enumerate(DEF.items()):
        sub = sub[s]
        x = np.empty((len(z), 5))
        for t in range(len(z)):
            f = z[t] - sub[t]
            area, centroid, west, north = region(f, threshold)
            x[t] = area, centroid, ridge_latitude(f.max(axis=0), column_lat[t], threshold), west, north
        index[k] = *nanmean(x, axis=0), np.isfinite(x[:, 2]).sum(), (highest - sub).max()
        if name == 'Tv1979':
            frequency = (z - sub[:, None, None] >= threshold).mean(axis=0) * 100
    return index, frequency


DEF = definitions()

if __name__ == '__main__':
    with Pool(N_PROC) as pool:
        result = pool.map(month, range(NM), chunksize=1)
    index = np.stack([r[0] for r in result])
    out = DATA + 'WNPSH_index.nc'
    with nc.Dataset(out + '.tmp', 'w') as d:
        d.createDimension('definition', len(DEF))
        d.createDimension('month', NM)
        d.definitions = ','.join(DEF)
        for k, name in enumerate(NAMES):
            d.createVariable(name, 'f8', ('definition', 'month'))[:] = index[:, :, k].T
    os.replace(out + '.tmp', out)
    out = DATA + 'WNPSH_frequency.nc'
    with nc.Dataset(out + '.tmp', 'w') as d:
        for name, n in (('month', NM), ('lat', 201), ('lon', 321)):
            d.createDimension(name, n)
        d.createVariable('frequency', 'f4', ('month', 'lat', 'lon'), zlib=True)[:] = np.stack([r[1] for r in result])
    os.replace(out + '.tmp', out)
    print('saved', DATA + 'WNPSH_index.nc', out)
