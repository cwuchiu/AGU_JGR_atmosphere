#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Download ERA5 UV winds at TC times
- remove duplicated times
- skip existing files
- log failed downloads
"""

import netCDF4 as nc
import numpy as np
import cdsapi
import os

# =========================
# 1. Read TC times
# =========================
time_nc = nc.Dataset('/Dellwork4/cwuchiu/TC_time_1979_2024.nc')
tt = np.array(time_nc.variables['time'])
time_nc.close()

time_tc = [str(x) for x in tt]

print("Total time points:", len(time_tc))
print("Unique time points:", len(set(time_tc)))

# 去重複 + 排序（建議）
time_unique = sorted(set(time_tc))

# =========================
# 2. Prepare download
# =========================
out_dir = "/Dellwork4/cwuchiu/UV_TC/"
os.makedirs(out_dir, exist_ok=True)

client = cdsapi.Client()

fail_list = []
success_list = []

# =========================
# 3. Download loop
# =========================
for t in time_unique:

    fname = os.path.join(out_dir, f"{t}.nc")

    # --- already exists ---
    if os.path.exists(fname):
        print("Skip existing:", t)
        continue

    try:
        request = {
            "product_type": ["reanalysis"],
            "variable": [
                "u_component_of_wind",
                "v_component_of_wind"
            ],
            "year":  t[0:4],
            "month": t[4:6],
            "day":   t[6:8],
            "time": [t[8:10] + ":00"],
            "pressure_level": [
                "200","225","250","300","350","400","450",
                "500","550","600","650","700","750","775",
                "800","825","850"
            ],
            "data_format": "netcdf",
            "download_format": "unarchived",
            "area": [50, 100, 0, 180]
        }

        client.retrieve(
            "reanalysis-era5-pressure-levels",
            request
        ).download(fname)

        print("Done:", t)
        success_list.append(t)

    except Exception as e:
        print("❌ Failed:", t)
        print("   Error:", e)
        fail_list.append(t)

# =========================
# 4. Summary
# =========================
print("\n=========== SUMMARY ===========")
print("Original TC times :", len(time_tc))
print("Unique TC times   :", len(time_unique))
print("Downloaded success:", len(success_list))
print("Failed            :", len(fail_list))
print("================================")

# 存失敗清單（非常重要）
if len(fail_list) > 0:
    fail_txt = os.path.join(out_dir, "failed_times.txt")
    with open(fail_txt, "w") as f:
        for t in fail_list:
            f.write(t + "\n")
    print("❗ Failed time list saved to:", fail_txt)

