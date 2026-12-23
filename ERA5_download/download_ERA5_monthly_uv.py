# -*- coding: utf-8 -*-
"""
ERA5 monthly mean u, v on 17 pressure levels (200-850 hPa), global, Jun-Nov 1979-2025
Output: /Dellwork4/cwuchiu/Monthly_UV/Monthly_UV.nc (skipped if it exists)
"""
import os

import cdsapi

TARGET = '/Dellwork4/cwuchiu/Monthly_UV/Monthly_UV.nc'
LEVELS = ['200', '225', '250', '300', '350', '400', '450', '500', '550', '600', '650', '700', '750', '775', '800', '825', '850']

if not os.path.exists(TARGET):
    os.makedirs(os.path.dirname(TARGET), exist_ok=True)
    request = {
        'product_type': ['monthly_averaged_reanalysis'], 'variable': ['u_component_of_wind', 'v_component_of_wind'],
        'pressure_level': LEVELS, 'year': [str(y) for y in range(1979, 2026)], 'month': [f'{m:02d}' for m in range(6, 12)],
        'time': ['00:00'], 'data_format': 'netcdf', 'download_format': 'unarchived',
    }
    cdsapi.Client().retrieve('reanalysis-era5-pressure-levels-monthly-means', request).download(target=TARGET + '.part')
    os.replace(TARGET + '.part', TARGET)
    print('saved', TARGET)
