# -*- coding: utf-8 -*-
"""
ERA5 hourly z, q, t, u, v on 16 pressure levels (500-1000 hPa), 100E-180, 0-50N, one file per day, Jun-Nov 1979-2024
Output: /Dellwork4/cwuchiu/daily/Hourly_YYYY_MM_DD.nc (existing files are skipped)
"""
import calendar
import os

import cdsapi

OUT_DIR = '/Dellwork4/cwuchiu/daily/'
LEVELS = ['500', '550', '600', '650', '700', '750', '775', '800', '825', '850', '875', '900', '925', '950', '975', '1000']

os.makedirs(OUT_DIR, exist_ok=True)
client = cdsapi.Client()
for year in range(1979, 2025):
    for month in range(6, 12):
        for day in range(1, calendar.monthrange(year, month)[1] + 1):
            target = OUT_DIR + f'Hourly_{year}_{month:02d}_{day:02d}.nc'
            if os.path.exists(target):
                continue
            request = {
                'product_type': ['reanalysis'],
                'variable': ['geopotential', 'specific_humidity', 'temperature', 'u_component_of_wind', 'v_component_of_wind'],
                'year': [str(year)], 'month': [f'{month:02d}'], 'day': [f'{day:02d}'],
                'time': [f'{h:02d}:00' for h in range(24)],
                'pressure_level': LEVELS,
                'data_format': 'netcdf', 'download_format': 'unarchived',
                'area': [50, 100, 0, 180],
            }
            client.retrieve('reanalysis-era5-pressure-levels', request).download(target=target + '.part')
            os.replace(target + '.part', target)
            print('saved', target)
