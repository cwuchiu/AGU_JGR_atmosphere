# -*- coding: utf-8 -*-
"""
Times and positions of the TC track points (Jun-Nov 1979-2024, >= 34 kt, without extratropical points)
Input : IBTrACS
Output: data/TC_time_1979_2024_noET_34kt.nc          (time: all different times)
        data/TC_time_1979_2024_not_set_noET_34kt.nc  (time, lon, lat, lifetime 0-1 of every track point, sorted by time)
"""

import os

import netCDF4 as nc
import numpy as np
import xarray as xr


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
IBTRACS = '/Dellwork5/cwuchiu/IBTrACS.WP.v04r01.nc'
YEARS = np.arange(1979, 2025)
MONTHS = np.arange(6, 12)


def read_tracks():
    """IBTrACS tracks, one (lon, lat, time) per TC; time = YYYYMMDDHH"""
    with xr.open_dataset(IBTRACS, mask_and_scale=False, decode_times=False) as d:
        lon, lat, wind, season, basin, nature, track_type, time = (
            d[name].values for name in ('usa_lon', 'usa_lat', 'usa_wind', 'season', 'basin', 'nature', 'track_type', 'iso_time'))
    tracks = []
    for year in YEARS:
        kind = b'PROVISIONAL' if year == 2024 else b'main'
        for i in np.where((season == year) & (basin[:, 0] == b'WP') & (track_type == kind) & (wind.max(axis=1) >= 34))[0]:
            if not all(int(t[5:7]) in MONTHS for t in time[i] if t):
                continue
            ok = (lat[i] != -9999) & (lon[i] >= 100) & (lat[i] >= 0) & (nature[i] != b'ET')
            if ok.any():
                hour = np.array([int(t[0:4] + t[5:7] + t[8:10] + t[11:13]) for t in time[i, ok]])
                tracks.append((lon[i, ok], lat[i, ok], hour))
    return tracks


# ==================== main ====================


def write(name, variables):
    """variables = {name: (type, values)} on the dimension time"""
    out = DATA + name
    with nc.Dataset(out + '.tmp', 'w') as ds:
        ds.createDimension('time', len(variables['time'][1]))
        for key, (kind, x) in variables.items():
            ds.createVariable(key, kind, ('time',))[:] = x
    os.replace(out + '.tmp', out)
    print('saved', out)


tracks = read_tracks()
lon, lat, time = (np.concatenate(x) for x in zip(*tracks))
lifetime = np.concatenate([np.linspace(0, 1, len(t[0])) for t in tracks])
order = np.argsort(time)
write('TC_time_1979_2024_noET_34kt.nc', {'time': ('i8', np.unique(time))})
write('TC_time_1979_2024_not_set_noET_34kt.nc', {'time': ('i8', time[order]), 'lon': ('f4', lon[order]),
                                                'lat': ('f4', lat[order]), 'lifetime': ('f4', lifetime[order])})
