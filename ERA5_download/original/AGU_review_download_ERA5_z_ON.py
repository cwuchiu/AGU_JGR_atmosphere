"""[review] 下載 ERA5 月平均 1000/500 hPa 位勢 (z)，1979–2024 年 10–11 月，全球 0.25°
   原本的 /Dellwork5/cwuchiu/SH/Monthly_1979-2024_pre.nc 只有 6–9 月；FigureS1 與 eddy-GPH 分析需要 6–11 月
   eddy-GPH 要扣全球緯向平均，所以下載全球範圍
   資料集：reanalysis-era5-pressure-levels-monthly-means (DOI 10.24381/cds.6860a573)
"""
import os
import cdsapi

OUT_DIR = '/Dellwork4/cwuchiu/AGU_review/ERA5_monthly/'
TARGET = OUT_DIR + 'Monthly_z_1979-2024_ON.nc'
os.makedirs(OUT_DIR, exist_ok=True)

request = {
    "product_type": ["monthly_averaged_reanalysis"],
    "variable": ["geopotential"],
    "pressure_level": ["500", "1000"],
    "year": [str(y) for y in range(1979, 2025)],
    "month": ["10", "11"],
    "time": ["00:00"],
    "data_format": "netcdf",
    "download_format": "unarchived",
}

if os.path.exists(TARGET):
    print('already exists:', TARGET)
else:
    client = cdsapi.Client()
    client.retrieve("reanalysis-era5-pressure-levels-monthly-means", request).download(target=TARGET + '.part')
    os.replace(TARGET + '.part', TARGET)
    print('saved', TARGET, os.path.getsize(TARGET) / 1e6, 'MB')
