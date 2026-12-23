# -*- coding: utf-8 -*-
"""
ERA5 monthly means of z, q, t on 16 pressure levels (500-1000 hPa), global, 1940-2024
Output: /Dellwork4/cwuchiu/Monthly/t1940-2024.nc (skipped if it exists)
"""
import os

import cdsapi

TARGET = '/Dellwork4/cwuchiu/Monthly/t1940-2024.nc'
LEVELS = ['500', '550', '600', '650', '700', '750', '775', '800', '825', '850', '875', '900', '925', '950', '975', '1000']

if not os.path.exists(TARGET):
    os.makedirs(os.path.dirname(TARGET), exist_ok=True)
    request = {
        'product_type': ['monthly_averaged_reanalysis'], 'variable': ['geopotential', 'specific_humidity', 'temperature'],
        'pressure_level': LEVELS, 'year': [str(y) for y in range(1940, 2025)], 'month': [f'{m:02d}' for m in range(1, 13)],
        'time': ['00:00'], 'data_format': 'netcdf', 'download_format': 'unarchived',
    }
    cdsapi.Client().retrieve('reanalysis-era5-pressure-levels-monthly-means', request).download(target=TARGET + '.part')
    os.replace(TARGET + '.part', TARGET)
    print('saved', TARGET)
