# -*- coding: utf-8 -*-
"""
ERA5 hourly 500 hPa geopotential, all longitudes, 0-50N, Jun-Nov 1979-2024, one file per two years
Output: /Dellwork4/cwuchiu/AGU_review/ERA5_hourly_z500/z500_0-50N_JJASON_YYYY-YYYY.nc (existing files are skipped)
"""
import os

import cdsapi

OUT_DIR = '/Dellwork4/cwuchiu/AGU_review/ERA5_hourly_z500/'

os.makedirs(OUT_DIR, exist_ok=True)
client = cdsapi.Client()
for y0 in range(1979, 2025, 2):
    target = OUT_DIR + f'z500_0-50N_JJASON_{y0}-{y0 + 1}.nc'
    if os.path.exists(target):
        continue
    request = {
        'product_type': ['reanalysis'], 'variable': ['geopotential'], 'pressure_level': ['500'],
        'year': [str(y0), str(y0 + 1)], 'month': [f'{m:02d}' for m in range(6, 12)],
        'day': [f'{d:02d}' for d in range(1, 32)], 'time': [f'{h:02d}:00' for h in range(24)],
        'data_format': 'netcdf', 'download_format': 'unarchived',
        'area': [50, 0, 0, 359.75],
    }
    client.retrieve('reanalysis-era5-pressure-levels', request).download(target=target + '.part')
    os.replace(target + '.part', target)
    print('saved', target)
