#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Figure S5 of the supporting information
# copied from AGU_revision/final_figures_pvalue/FigureS3.py; picture: ../Figures/FigureS5.png
# final revision figure
# default: main version
# REV_CASE=adj2004 python FigureS5.py for the 2004 version
# inputs from AGU_revision/<REV_CASE>/
import os as _os
_os.environ.setdefault('REV_CASE', 'adj1979bic')
_os.environ.setdefault('MPLBACKEND', 'Agg')
_FIG_DIR = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), 'Figures') + '/'   # pictures
_os.makedirs(_FIG_DIR, exist_ok=True)
_FIG_TAG = '' if _os.environ['REV_CASE'] == 'adj1979bic' else '_' + _os.environ['REV_CASE']
import numpy as np
import os
BASE_DIR = '/Dellwork4/cwuchiu/AGU_revision/'
CASE = os.environ.get('REV_CASE', 'adj2004')
OUT_DIR = BASE_DIR + CASE + '/'
os.makedirs(OUT_DIR, exist_ok=True)
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
import matplotlib.colors as mcolors
from scipy import stats
import pymannkendall as mk
import time as time_lib
import netCDF4 as nc


# Figure 6
ncfile = nc.Dataset(OUT_DIR + 'SHAI_km2_HGT_Lon_Lat_1979_2024_monthly_hourly_adjust_mean_2004.nc')   # [review]
hgt_adjust = np.array(ncfile.variables['HGT_monthly'])
ncfile.close()

year_num = 46
hgt_adjust_yr = np.zeros((year_num, 201, 321))

for i in range(year_num):
    hgt_adjust_yr[i]=np.nanmean(hgt_adjust[6*i:6*(i+1)],axis=0)

time = np.linspace(2024 - year_num + 1, 2024, year_num)
lon = np.linspace(100, 180, 321)
lat = np.linspace(0, 50, 201)[::-1]

# 2. Theil-Sen trend and Mann-Kendall test
dhgt500dt_sen = np.zeros((201, 321))
p_value_mk = np.zeros((201, 321))

print("開始計算 Theil-Sen 趨勢與 Mann-Kendall 檢定... (約需1-3分鐘)")
start_time = time_lib.time()

for i in range(201):
    # progress every 50 latitude rows
    if i % 50 == 0:
        print(f"處理進度: 第 {i}/201 列緯度...")
        
    for j in range(321):
        ts_data = hgt_adjust_yr[:, i, j]
        
        # 1. Theil-Sen slope
        # res[0] slope, res[1] intercept, res[2]/res[3] bounds
        res = stats.theilslopes(ts_data, time, alpha=0.95)
        dhgt500dt_sen[i, j] = res[0]
        
        # 2. Mann-Kendall p-value
        # p-value calculation
        mk_test = mk.original_test(ts_data)
        p_value_mk[i, j] = mk_test.p

ncfile = nc.Dataset('/Dellwork4/cwuchiu/TC_time_1979_2024_not_set_noET_34kt.nc')
tt = np.array(ncfile.variables['time'])
time_tc =[str(x) for x in tt]
ncfile.close()


ncfile = nc.Dataset(OUT_DIR + 'Tvbar_hgt_WNPSH_2004_not_set_noET_34kt.nc')   # [review]

hgt_adj = ncfile.variables['hgt500_adjust']

hgt = np.zeros((276,201,321))
month_count = np.zeros(276)


for i in range(tt.shape[0]):
    month = int((int(time_tc[i][0:4])-1979)*6+int(time_tc[i][4:6])-6)
    hgt[month]+= hgt_adj[i]
    month_count[month]+=1
hgt_monthly = hgt/month_count[:,None,None]


year_num = 46
hgt_adjust_yr_TC = np.zeros((year_num, 201, 321))

for i in range(year_num):
    hgt_adjust_yr_TC[i]=np.nanmean(hgt_monthly[6*i:6*(i+1)],axis=0)


time = np.linspace(2024 - year_num + 1, 2024, year_num)
lon = np.linspace(100, 180, 321)
lat = np.linspace(0, 50, 201)[::-1]

# 2. Theil-Sen trend and Mann-Kendall test
dhgt500dt_sen_TC = np.zeros((201, 321))
p_value_mk_TC = np.zeros((201, 321))

print("開始計算 Theil-Sen 趨勢與 Mann-Kendall 檢定... (約需1-3分鐘)")
start_time = time_lib.time()

for i in range(201):
    # progress every 50 latitude rows
    if i % 50 == 0:
        print(f"處理進度: 第 {i}/201 列緯度...")
        
    for j in range(321):
        ts_data = hgt_adjust_yr_TC[:, i, j]
        
        # 1. Theil-Sen slope
        # res[0] slope, res[1] intercept, res[2]/res[3] bounds
        res = stats.theilslopes(ts_data, time, alpha=0.95)
        dhgt500dt_sen_TC[i, j] = res[0]
        
        # 2. Mann-Kendall p-value
        # p-value calculation
        mk_test = mk.original_test(ts_data)
        p_value_mk_TC[i, j] = mk_test.p

print(f"計算完成！耗時: {time_lib.time() - start_time:.2f} 秒")


# 1. 2x1 figure with map projection
# constrained layout
fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(10, 10), 
                         subplot_kw={'projection': ccrs.PlateCarree()},
                         layout='constrained')

x_extent = np.linspace(-180, 180, 37)
y_extent = np.linspace(-90, 90, 19)
lon_formatter = LongitudeFormatter(zero_direction_label=True)
lat_formatter = LatitudeFormatter()

# contour levels and colormap
levels = np.arange(-0.2, 1.01, 0.1)
norm = mcolors.TwoSlopeNorm(vmin=levels.min(), vcenter=0.0, vmax=levels.max())
plt.rcParams['hatch.color'] = 'gray'

# 2. data and titles of the two panels
plot_data = [
    {
        'data': dhgt500dt_sen_TC, 
        'p_value': p_value_mk_TC, 
        'title': f'(b) 500 hPa Geopotential Height Trend ({int(time[0])}–{int(time[-1])} TC time)'
    },
    {
        'data': dhgt500dt_sen, 
        'p_value': p_value_mk, 
        'title': f'(a) 500 hPa Geopotential Height Trend ({int(time[0])}–{int(time[-1])})'
    }
][::-1]

# 3. draw the panels
for i, ax in enumerate(axes):
    # map extent and ticks
    ax.set_xticks(x_extent, crs=ccrs.PlateCarree())
    ax.set_yticks(y_extent, crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(lon_formatter)
    ax.yaxis.set_major_formatter(lat_formatter)
    ax.set_extent([100, 180, 0, 50], crs=ccrs.PlateCarree())
    
    # Theil-Sen trend shading
    cf = ax.contourf(
        lon, lat, plot_data[i]['data'],
        levels=levels,
        cmap='RdBu_r', 
        norm=norm,
        alpha=0.9,
        extend='both',
        transform=ccrs.PlateCarree()
    )
    
    # contour lines
    cs = ax.contour(
        lon, lat, plot_data[i]['data'], 
        levels=levels, 
        colors='k', 
        linewidths=0.8,
        transform=ccrs.PlateCarree()
    )
    ax.clabel(cs, inline=True, fontsize=10, fmt="%.2f")
    
    # Mann-Kendall significance hatching (p < 0.05)
    ax.contourf(
        lon, lat, plot_data[i]['p_value'],
        levels=[0, 0.05],     
        colors='none', 
        hatches=['////'], 
        transform=ccrs.PlateCarree()
    )
    
    # panel appearance
    ax.tick_params(axis='both', labelsize=14)
    ax.coastlines(resolution='50m', linewidth=1, alpha=0.8)
    ax.set_title(plot_data[i]['title'], fontsize=16, fontweight='bold', y=1.03)

# 4. shared colorbar and save
cbar = fig.colorbar(cf, ax=axes, location='bottom', aspect=40, shrink=0.5)
cbar.set_label('500 hPa geopotential height trend (gpm $yr^{-1}$)', fontsize=16)
cbar.ax.tick_params(labelsize=14)


plt.savefig(_FIG_DIR + 'FigureS5' + _FIG_TAG + '.png', dpi=600, bbox_inches='tight')   # [review]
plt.show()
