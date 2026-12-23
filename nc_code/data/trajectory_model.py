# -*- coding: utf-8 -*-
"""
Trajectory model: TCs from the observed genesis points move with the monthly climatological steering flow and beta drift
  experiments LL, LE, EL, EE: period of the genesis points and period of the steering flow (E: 1979-2001, L: 2002-2024)
Input : data/TC_time_1979_2024_not_set_noET_34kt.nc, TC_time_1979_2024_noET_34kt.nc, TC_time_steer_noET_34kt.nc
Output: data/trajectory_model.npz (track densities, decomposition of the change, genesis points, Jun-Nov mean steering flow)
"""

import os
import multiprocessing as mp

import numpy as np
import netCDF4 as nc
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from global_land_mask import globe


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
MONTHS = np.arange(6, 12)
R_EARTH = 6371.0          # km


# ==================== main ====================


STEPS = 240                                                                   # hours
MAX_LAND_HOURS = 48                                                           # a TC ends after this time over land
DEG_PER_M = 3600 / (R_EARTH * 1000) * (180 / np.pi)                        # degrees latitude per hour for 1 m/s
U_BETA, V_BETA = 3 * np.sin(np.deg2rad(303)), 3 * np.cos(np.deg2rad(303))     # beta drift: 3 m/s toward 303 degrees
NBOOT = 1000

with nc.Dataset(DATA + 'TC_time_1979_2024_noET_34kt.nc') as d:
    tc_time = np.array(d.variables['time'][:])


def steering_sum(period_month):
    """sum of the steering flow (u, v) over the TC times of one period and month, and their number"""
    late, month = period_month
    total = np.zeros((2, len(LAT), len(LON)))
    times = np.where((tc_time // 1000000 >= 2002) == late)[0]
    times = times[tc_time[times] // 10000 % 100 == month]
    with nc.Dataset(DATA + 'TC_time_steer_noET_34kt.nc') as d:
        for t in times:
            total += d.variables['U_steer'][t], d.variables['V_steer'][t]
    return total, len(times)


def simulate(lat, lon, month, flow):
    """hourly positions (step, lat/lon, TC), NaN after the end of a track"""
    wind = [[RegularGridInterpolator((LAT, LON), f, bounds_error=False, fill_value=0) for f in uv] for uv in flow]
    lat, lon, land_hours = lat.copy(), lon.copy(), np.zeros(len(lat))
    track = np.full((STEPS + 1, 2, len(lat)), np.nan)
    track[0] = lat, lon
    k = np.arange(len(lat))                         # TCs that are still moving
    for step in range(1, STEPS + 1):
        land_hours[k] = np.where(globe.is_land(lat[k], lon[k]), land_hours[k] + 1, 0)
        k = k[land_hours[k] < MAX_LAND_HOURS]
        u, v = np.zeros(len(lat)), np.zeros(len(lat))
        for m, (fu, fv) in enumerate(wind):
            km = k[month[k] == m + 6]
            u[km], v[km] = fu((lat[km], lon[km])), fv((lat[km], lon[km]))
        lon[k] += (u[k] + U_BETA) * DEG_PER_M / np.cos(np.deg2rad(lat[k]))
        lat[k] += (v[k] + V_BETA) * DEG_PER_M
        k = k[(lat[k] >= 0) & (lat[k] <= 50) & (lon[k] >= 100) & (lon[k] <= 180)]
        track[step][:, k] = lat[k], lon[k]
    return track


def yearly_count(track, year):
    """number of track points in each 1-degree cell for the genesis years of one period (23, 50, 80)"""
    count = []
    for y in np.unique(year):
        lat, lon = (x[np.isfinite(x)] for x in track[:, :, year == y].swapaxes(0, 1))
        count.append(np.histogram2d(lat, lon, bins=(50, 80), range=((0, 50), (100, 180)))[0])
    return np.array(count)


def density(count):
    """smoothed track density of the sum over the years"""
    total = count.sum(axis=0)
    return gaussian_filter(total / total.sum(), 2)


def decompose(ll, le, el, ee):
    """density change due to the genesis points and due to the steering flow, and the share of the genesis points (%)"""
    genesis, steering = 0.5 * ((le - ee) + (ll - el)), 0.5 * ((el - ee) + (ll - le))
    g, s = np.abs(genesis).sum(), np.abs(steering).sum()
    return genesis, steering, g / (g + s) * 100


if __name__ == '__main__':
    # genesis points
    with nc.Dataset(DATA + 'TC_time_1979_2024_not_set_noET_34kt.nc') as d:
        start = np.array(d.variables['lifetime'][:]) == 0
        time, lat, lon = (np.array(d.variables[x][:])[start] for x in ('time', 'lat', 'lon'))
    year, month, late = time // 1000000, time // 10000 % 100, time // 1000000 >= 2002
    lat, lon = lat.astype(float), lon.astype(float)

    # mean steering flow of each period and month
    with mp.Pool(12) as pool:
        total, n = zip(*pool.map(steering_sum, [(p, m) for p in (False, True) for m in MONTHS]))
    total, n = np.reshape(total, (2, 6, 2, len(LAT), len(LON))), np.reshape(n, (2, 6))
    flow = (total / n[:, :, None, None, None]).astype(np.float32)
    mean_flow = total.sum(axis=1) / n.sum(axis=1)[:, None, None, None]

    # experiments
    count = {}
    for g, genesis in (('E', ~late), ('L', late)):
        for s in (0, 1):
            track = simulate(lat[genesis], lon[genesis], month[genesis], flow[s])
            count[g + 'EL'[s]] = yearly_count(track, year[genesis])
    names = ('LL', 'LE', 'EL', 'EE')
    dens = [density(count[x]) for x in names]
    d_genesis, d_steering, share = decompose(*dens)

    # resampling of the genesis years of each period
    rng = np.random.default_rng(2026)
    shares = []
    for _ in range(NBOOT):
        years = {'E': rng.choice(23, 23), 'L': rng.choice(23, 23)}
        shares.append(decompose(*(density(count[x][years[x[0]]]) for x in names))[2])

    out = DATA + 'trajectory_model.npz'
    np.savez_compressed(out + '.tmp.npz', density=dens, d_genesis=d_genesis, d_steering=d_steering,
                        share_genesis=share, share_genesis_ci=np.percentile(shares, [2.5, 97.5]),
                        genesis_lat=lat, genesis_lon=lon, genesis_late=late, mean_flow=mean_flow.astype(np.float32))
    os.replace(out + '.tmp.npz', out)
    print('saved', out)
