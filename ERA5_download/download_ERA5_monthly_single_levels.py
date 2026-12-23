# -*- coding: utf-8 -*-
"""
ERA5 monthly means of single-level variables (SST, surface pressure and others), global, 1979-2024
Output: /Dellwork5/cwuchiu/SH/Monthly_1979-2024_sfc.nc (skipped if it exists)
"""
import os

import cdsapi

TARGET = '/Dellwork5/cwuchiu/SH/Monthly_1979-2024_sfc.nc'

if not os.path.exists(TARGET):
    request = {
        'product_type': ['monthly_averaged_reanalysis'],
        'variable': ['31', '33', '34', '39', '40', '41', '42', '129', '134', '139', '141', '151', '165', '166', '167', '168', '170', '172',
                     '183', '235', '236'],
        'year': [str(y) for y in range(1979, 2025)], 'month': [f'{m:02d}' for m in range(1, 13)], 'time': ['00:00'],
        'data_format': 'netcdf',
    }
    cdsapi.Client().retrieve('reanalysis-era5-single-levels-monthly-means', request).download(target=TARGET + '.part')
    os.replace(TARGET + '.part', TARGET)
    print('saved', TARGET)
