# -*- coding: utf-8 -*-
"""
ERA5 monthly mean geopotential at 500 and 1000 hPa, global, Oct-Nov 1979-2024
Output: /Dellwork4/cwuchiu/AGU_review/ERA5_monthly/Monthly_z_1979-2024_ON.nc (skipped if it exists)
"""
import os

import cdsapi

TARGET = '/Dellwork4/cwuchiu/AGU_review/ERA5_monthly/Monthly_z_1979-2024_ON.nc'

if not os.path.exists(TARGET):
    os.makedirs(os.path.dirname(TARGET), exist_ok=True)
    request = {
        'product_type': ['monthly_averaged_reanalysis'], 'variable': ['geopotential'], 'pressure_level': ['500', '1000'],
        'year': [str(y) for y in range(1979, 2025)], 'month': ['10', '11'], 'time': ['00:00'],
        'data_format': 'netcdf', 'download_format': 'unarchived',
    }
    cdsapi.Client().retrieve('reanalysis-era5-pressure-levels-monthly-means', request).download(target=TARGET + '.part')
    os.replace(TARGET + '.part', TARGET)
    print('saved', TARGET)
