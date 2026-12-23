# -*- coding: utf-8 -*-
"""
ERA5 monthly means of pv, z, t, u, v, q, vo, r on 37 pressure levels, global, Jun-Sep 1979-2024
Output: /Dellwork5/cwuchiu/SH/Monthly_1979-2024_pre.nc (skipped if it exists)
"""
import os

import cdsapi

TARGET = '/Dellwork5/cwuchiu/SH/Monthly_1979-2024_pre.nc'
LEVELS = ['1', '2', '3', '5', '7', '10', '20', '30', '50', '70', '100', '125', '150', '175', '200', '225', '250', '300', '350', '400',
          '450', '500', '550', '600', '650', '700', '750', '775', '800', '825', '850', '875', '900', '925', '950', '975', '1000']

if not os.path.exists(TARGET):
    request = {
        'product_type': ['monthly_averaged_reanalysis'],
        'variable': ['60', '129', '130', '131', '132', '133', '138', '157'],
        'pressure_level': LEVELS,
        'year': [str(y) for y in range(1979, 2025)], 'month': ['06', '07', '08', '09'], 'time': ['00:00'],
        'data_format': 'netcdf', 'download_format': 'unarchived',
    }
    cdsapi.Client().retrieve('reanalysis-era5-pressure-levels-monthly-means', request).download(target=TARGET + '.part')
    os.replace(TARGET + '.part', TARGET)
    print('saved', TARGET)
