# -*- coding: utf-8 -*-
"""
ERA5 u, v on 17 pressure levels (200-850 hPa), 100E-180, 0-50N, at each TC time (>= 34 kt, without extratropical points)
Input : /Dellwork4/cwuchiu/AGU-response-final-261213/data/TC_time_1979_2024_noET_34kt.nc (time, YYYYMMDDHH)
Output: /Dellwork4/cwuchiu/UV_TC_noET_34kt/YYYYMMDDHH.nc (existing files are skipped)
"""
import os

import cdsapi
import numpy as np
import netCDF4 as nc

TC_FILE = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/TC_time_1979_2024_noET_34kt.nc'
OUT_DIR = '/Dellwork4/cwuchiu/UV_TC_noET_34kt/'
LEVELS = ['200', '225', '250', '300', '350', '400', '450', '500', '550', '600', '650', '700', '750', '775', '800', '825', '850']

with nc.Dataset(TC_FILE) as d:
    times = sorted({str(int(t)) for t in np.array(d.variables['time'][:])})
os.makedirs(OUT_DIR, exist_ok=True)
client = cdsapi.Client()
for t in times:
    target = OUT_DIR + f'{t}.nc'
    if os.path.exists(target):
        continue
    request = {
        'product_type': ['reanalysis'],
        'variable': ['u_component_of_wind', 'v_component_of_wind'],
        'year': t[0:4], 'month': t[4:6], 'day': t[6:8], 'time': [t[8:10] + ':00'],
        'pressure_level': LEVELS,
        'data_format': 'netcdf', 'download_format': 'unarchived',
        'area': [50, 100, 0, 180],
    }
    client.retrieve('reanalysis-era5-pressure-levels', request).download(target=target + '.part')
    os.replace(target + '.part', target)
    print('saved', target)
