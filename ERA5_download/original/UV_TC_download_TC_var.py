#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec 30 17:21:31 2025

@author: cwuchiu
"""
import netCDF4 as nc
import numpy as np

ncfile = nc.Dataset('/Dellwork4/cwuchiu/TC_time_1979_2024.nc')
tt = np.array(ncfile.variables['time'])
time_tc = [str(x) for x in tt]
ncfile.close()

#%%
import cdsapi

for i in range(tt.shape[0]):
    try:
        ncfile = nc.Dataset(f'/Dellwork4/cwuchiu/UV_TC/{time_tc[i]}.nc')
        ncfile.close()
    except:
        try:
            dataset = "reanalysis-era5-pressure-levels"
            request = {
                "product_type": ["reanalysis"],
                "variable": [
                    "u_component_of_wind",
                    "v_component_of_wind"
                ],
                "year": time_tc[i][0:4],
                "month": time_tc[i][4:6],
                "day": time_tc[i][6:8],
                "time": [
                    time_tc[i][8:10]+":00"
                ],
                "pressure_level": [
                    "200", "225", "250",
                    "300", "350", "400","450",
                    "500", "550", "600",
                    "650", "700", "750",
                    "775", "800", "825",
                    "850"
                ],
                "data_format": "netcdf",
                "download_format": "unarchived",
                "area": [50, 100, 0, 180]
            }
    
            client = cdsapi.Client()
            client.retrieve(dataset, request).download(target=f"/Dellwork4/cwuchiu/UV_TC/{time_tc[i]}.nc")
    
        except:
            pass
