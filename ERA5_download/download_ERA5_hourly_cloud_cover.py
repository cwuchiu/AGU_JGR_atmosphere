# -*- coding: utf-8 -*-
"""
ERA5 hourly total cloud cover, 100E-180, 0-50N, Jun-Nov of each year 1979-2024
Output: /Dellwork4/cwuchiu/tcc_nc/tcc_YYYY.nc (existing files are skipped)
"""
import os

import cdsapi

OUT_DIR = '/Dellwork4/cwuchiu/tcc_nc/'

os.makedirs(OUT_DIR, exist_ok=True)
client = cdsapi.Client()
for year in range(1979, 2025):
    target = OUT_DIR + f'tcc_{year}.nc'
    if os.path.exists(target):
        continue
    request = {
        'product_type': ['reanalysis'], 'variable': ['total_cloud_cover'],
        'year': [str(year)], 'month': [f'{m:02d}' for m in range(6, 12)],
        'day': [f'{d:02d}' for d in range(1, 32)], 'time': [f'{h:02d}:00' for h in range(24)],
        'data_format': 'netcdf', 'download_format': 'unarchived',
        'area': [50, 100, 0, 180],
    }
    client.retrieve('reanalysis-era5-single-levels', request).download(target=target + '.part')
    os.replace(target + '.part', target)
    print('saved', target)
