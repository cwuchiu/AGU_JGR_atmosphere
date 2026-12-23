# -*- coding: utf-8 -*-
"""
ERA5 land-sea mask, 100E-180, 0-50N
Output: /Dellwork4/cwuchiu/land.nc (skipped if it exists)
"""
import os

import cdsapi

TARGET = '/Dellwork4/cwuchiu/land.nc'

if not os.path.exists(TARGET):
    request = {
        'product_type': ['reanalysis'], 'variable': ['land_sea_mask'],
        'year': ['2010'], 'month': ['06'], 'day': ['01'], 'time': ['00:00'],
        'data_format': 'netcdf', 'download_format': 'unarchived', 'area': [50, 100, 0, 180],
    }
    cdsapi.Client().retrieve('reanalysis-era5-single-levels', request).download(target=TARGET + '.part')
    os.replace(TARGET + '.part', TARGET)
    print('saved', TARGET)
