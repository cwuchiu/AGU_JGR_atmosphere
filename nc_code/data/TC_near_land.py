# -*- coding: utf-8 -*-
"""
TCs and TC track points within 300 km of Taiwan and Japan in each year
Input : IBTrACS, global_land_mask
Output: data/TC_near_land.npz
  storms_all, points_all            numbers of TCs and track points in the western North Pacific (year)
  storms_<region>, points_<region>  numbers within 300 km of the region (year)
  lon, lat, distance_<region>       distance to the region on a 0.25-degree grid (km)
"""

import os

import numpy as np
from global_land_mask import globe
from sklearn.neighbors import BallTree
import xarray as xr


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
IBTRACS = '/Dellwork5/cwuchiu/IBTrACS.WP.v04r01.nc'
YEARS = np.arange(1979, 2025)
MONTHS = np.arange(6, 12)
NY, NM = len(YEARS), len(YEARS) * 6
R_EARTH = 6371.0          # km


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


RADIUS = 300.0                                             # km
# boxes (west, east, south, north) with the land of each region, and one box to leave out
REGIONS = {'Taiwan': ([(119.3, 122.2, 21.8, 25.35)], (119.3, 119.7, 24.9, 25.35)),
           'Japan': ([(128.5, 132.2, 30.9, 34.0), (129.15, 129.5, 34.05, 34.75), (130.8, 142.2, 32.5, 39.0),
                      (139.0, 142.2, 39.0, 41.6), (139.3, 146.0, 41.3, 45.6)], (130.7, 131.0, 37.35, 37.65))}


def land_points(boxes, excluded):
    """latitude and longitude (radians) of the land points of a 0.1-degree grid"""
    points = []
    for west, east, south, north in boxes:
        lon, lat = np.meshgrid(np.arange(west, east + 1e-6, 0.1), np.arange(south, north + 1e-6, 0.1))
        w, e, s, n = excluded
        keep = globe.is_land(lat, lon) & ~((lon >= w) & (lon <= e) & (lat >= s) & (lat <= n))
        points.append(np.c_[lat[keep], lon[keep]])
    return np.deg2rad(np.vstack(points))


tracks = read_tracks()
storm = np.repeat(np.arange(len(tracks)), [len(t[0]) for t in tracks])
storm_year = np.array([t[2][0] // 10 ** 6 for t in tracks]) - YEARS[0]
points = np.deg2rad(np.concatenate([np.c_[lat, lon] for lon, lat, _ in tracks]).astype(float))

lon, lat = np.arange(110, 153.01, 0.25), np.arange(14, 51.01, 0.25)
glon, glat = np.meshgrid(lon, lat)
grid = np.deg2rad(np.c_[glat.ravel(), glon.ravel()])

out = {'lon': lon, 'lat': lat, 'storms_all': np.bincount(storm_year, minlength=NY),
       'points_all': np.bincount(storm_year[storm], minlength=NY)}
for name, (boxes, excluded) in REGIONS.items():
    tree = BallTree(land_points(boxes, excluded), metric='haversine')
    near = storm[tree.query(points)[0][:, 0] * R_EARTH <= RADIUS]
    out['points_' + name] = np.bincount(storm_year[near], minlength=NY)
    out['storms_' + name] = np.bincount(storm_year[np.unique(near)], minlength=NY)
    out['distance_' + name] = tree.query(grid)[0].reshape(glon.shape) * R_EARTH

path = DATA + 'TC_near_land.npz'
np.savez(path + '.tmp.npz', **out)
os.replace(path + '.tmp.npz', path)
print('saved', path)
