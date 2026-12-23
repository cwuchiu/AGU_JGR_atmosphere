"""[revision 第二版] AGU_review/review_utils.py 的複本 (2026-12-06)：修訂版審稿分析的共用設定與函式

與 AGU_review/review_utils.py 的差別（其餘完全相同；AGU_review 的原檔不修改）：
  * g0 = 9.8：逐時檔 hgt500 (z/9.8) 直接使用（HGT_SCALE = 1）；read_monthly_z_global 回傳 z/9.8
  * WNPSH 範圍、主區塊、脊線的門檻一律用 >= thr（原本 > thr）
  * region_stats 另外回傳重心的比較版本：全部格點的 cosφ 加權 (cos_lon/cos_lat)、
    全部格點的 (Z−thr)cosφ 加權 (w_lon/w_lat)、全部格點單純平均 (plain_lon/plain_lat)、主區塊單純平均 (main_lon/main_lat)
  * OUT_DIR 仍指向 AGU_review/review_analyses/，只用來讀取與 g0 無關的快取（u500 月平均等），不寫入

[review] 審稿新增分析（Review_*.py）的共用設定與函式 (2026-12-04)

所有定義與正文/AGU_review 流程一致：
  * 網格：ERA5 0.25°，100–180°E、0–50°N（緯度 50→0）
  * 時段：1979–2024 年 6–11 月 (JJASON)；早期 1979–2001、晚期 2002–2024（與 Figure8 相同）
  * Tv 調整：offset = 20.3 × (fit[m] − fit[0])，year >= 2004；fit 用 AGU_review 的 4 階擬合
  * 主區塊：與 Cluster4 / calc_hourly_WNPSH.py 相同（欄最大值最高的經度為錨點、8 連通區塊）
  * 脊線：與 WNPSH_ridge_lat_1979_2024.py 相同（各經度沿緯度取最大、相鄰經度跳躍 <= 1°），此處向量化
  * 趨勢：線性迴歸 + 殘差 lag-1 自相關的有效自由度 (Santer et al. 2000)
"""
import os
import sys
import numpy as np
import netCDF4 as nc
from scipy import stats
from scipy.ndimage import label

AGU_DIR = '/Dellwork4/cwuchiu/AGU_review/'
OUT_DIR = AGU_DIR + 'review_analyses/'          # 只讀（與 g0 無關的快取）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import revision_config as _rc  # noqa: E402

FIT_FILE = AGU_DIR + 'fit_curve_deg4_2004.nc'
TV_FILE = '/Dellwork4/cwuchiu/Tvbar_hourly.nc'          # hgt500 = z/9.8（g0 = 9.8，直接使用）
UV500_FILE = '/Dellwork5/cwuchiu/SH/UV_hourly_500.nc'
W_FILE = '/Dellwork5/cwuchiu/SH/Monthly_W_1979-2024_pre.nc'
Z_JJAS_FILE = '/Dellwork5/cwuchiu/SH/Monthly_1979-2024_pre.nc'
Z_ON_FILE = AGU_DIR + 'ERA5_monthly/Monthly_z_1979-2024_ON.nc'
TC_TIME_FILE = '/Dellwork4/cwuchiu/TC_time_1979_2024_noET_34kt.nc'
TC_POINT_FILE = '/Dellwork4/cwuchiu/TC_time_1979_2024_not_set_noET_34kt.nc'

LAT = np.linspace(50, 0, 201)
LON = np.linspace(100, 180, 321)
YEARS = np.arange(1979, 2025)
NY = len(YEARS)
MONTHS = np.arange(6, 12)
NM = NY * 6
DAYS_IN_MONTH = {6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30}
HOURS_PER_YEAR = 4392
G0 = _rc.G0                    # 9.8
HGT_SCALE = _rc.HGT_SCALE      # 1.0
R_EARTH_KM = 6371.0
ADJ_START_YEAR = 2004
COEF_HYPSO = 20.3
SPLIT_YEAR = 2002
CONNECTIVITY = np.ones((3, 3), dtype=int)

LON2D, LAT2D = np.meshgrid(LON, LAT)
COSLAT2D = np.cos(np.deg2rad(LAT2D))


# ----------------------------------------------------------------------------- 時間
def month_index(year, month):
    return (year - YEARS[0]) * 6 + (month - 6)


def hourly_month_starts():
    """逐時檔（202032 筆）中每個月的起始索引與時數，長度 276"""
    starts, lengths = [], []
    i0 = 0
    for _ in YEARS:
        for m in MONTHS:
            nh = DAYS_IN_MONTH[m] * 24
            starts.append(i0)
            lengths.append(nh)
            i0 += nh
    return np.array(starts), np.array(lengths)


def yearly_mean(monthly):
    """(276, ...) → (46, ...) 的 6–11 月平均（各月等權）"""
    import warnings
    a = np.asarray(monthly, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        return np.nanmean(a.reshape((NY, 6) + a.shape[1:]), axis=1)


def is_late(years):
    return np.asarray(years) >= SPLIT_YEAR


# ----------------------------------------------------------------------------- Tv 調整
def monthly_offsets(fit_file=FIT_FILE):
    """每月扣掉的 Tv 調整量 (gpm)，長度 276"""
    with nc.Dataset(fit_file) as f:
        fit = np.array(f.variables['fit_curve']).ravel()
    off = np.zeros(NM)
    for y in YEARS:
        for m in MONTHS:
            if y >= ADJ_START_YEAR:
                off[month_index(y, m)] = COEF_HYPSO * (fit[(y - ADJ_START_YEAR) * 6 + m - 6] - fit[0])
    return off


# ----------------------------------------------------------------------------- 面積與 WNPSH 指標
def cell_area_km2(lat1d=LAT, lon1d=LON):
    dlat = abs(lat1d[1] - lat1d[0])
    dlon = abs(lon1d[1] - lon1d[0])
    lat_n = np.minimum(lat1d + dlat / 2, lat1d.max())
    lat_s = np.maximum(lat1d - dlat / 2, lat1d.min())
    lon_e = np.minimum(lon1d + dlon / 2, lon1d.max())
    lon_w = np.maximum(lon1d - dlon / 2, lon1d.min())
    band = np.sin(np.deg2rad(lat_n)) - np.sin(np.deg2rad(lat_s))
    width = np.deg2rad(lon_e - lon_w)
    return R_EARTH_KM ** 2 * band[:, None] * width[None, :]


AREA = cell_area_km2()

STAT_KEYS = ['area_all', 'area_main', 'centroid_lon', 'centroid_lat', 'west', 'east', 'north', 'south',
             'plain_lon', 'plain_lat', 'cos_lon', 'cos_lat', 'w_lon', 'w_lat', 'main_lon', 'main_lat']


def main_component(field, thr):
    """主連通區塊（與 Cluster4 / calc_hourly_WNPSH 相同定義）；沒有時回傳 None"""
    mask = field >= thr
    if not mask.any():
        return None
    max_val = field.max(axis=0)
    valid = np.where(max_val >= thr)[0]
    anchor_j = valid[np.argmax(max_val[valid])]
    anchor_i = np.argmax(field[:, anchor_j])
    labeled, _ = label(mask, structure=CONNECTIVITY)
    comp = labeled[anchor_i, anchor_j]
    if comp <= 0:
        return None
    return labeled == comp


def region_stats(field, thr):
    """單一時間的指標：全部 >=thr 面積、主區塊面積、Eq.7 重心（權重 (Z−thr)cosφ）與主區塊邊界；
    另有重心的比較版本（全部格點：單純平均、cosφ 加權、(Z−thr)cosφ 加權；主區塊：單純平均）"""
    out = dict.fromkeys(STAT_KEYS, np.nan)
    mask = field >= thr
    out['area_all'] = AREA[mask].sum()
    out['area_main'] = 0.0
    if mask.any():
        lo, la, c = LON2D[mask], LAT2D[mask], COSLAT2D[mask]
        wa = (field[mask] - thr) * c
        out['plain_lon'], out['plain_lat'] = lo.mean(), la.mean()
        out['cos_lon'], out['cos_lat'] = np.sum(lo * c) / np.sum(c), np.sum(la * c) / np.sum(c)
        if wa.sum() > 0:
            out['w_lon'], out['w_lat'] = np.sum(lo * wa) / np.sum(wa), np.sum(la * wa) / np.sum(wa)
    main = main_component(field, thr)
    if main is None:
        return out
    w = (field[main] - thr) * COSLAT2D[main]
    lon_m, lat_m = LON2D[main], LAT2D[main]
    out['area_main'] = AREA[main].sum()
    if np.sum(w) > 0:
        out['centroid_lon'] = np.sum(lon_m * w) / np.sum(w)
        out['centroid_lat'] = np.sum(lat_m * w) / np.sum(w)
    out['main_lon'], out['main_lat'] = lon_m.mean(), lat_m.mean()
    out['west'], out['east'] = lon_m.min(), lon_m.max()
    out['north'], out['south'] = lat_m.max(), lat_m.min()
    return out


def ridge_lat_tracked(fields, thr, lat1d=LAT, max_jump=1.0):
    """與 WNPSH_ridge_lat_1979_2024.py 相同的脊線（向量化）。fields: (T, nlat, nlon)；回傳 (T,) 平均脊線緯度"""
    fields = np.asarray(fields)
    maxv = fields.max(axis=1)
    lats = lat1d[fields.argmax(axis=1)].astype(float)
    valid = maxv >= thr
    lats[~valid] = np.nan
    T, nlon = lats.shape
    has = valid.any(axis=1)
    anchor = np.where(valid, maxv, -np.inf).argmax(axis=1)
    keep = np.zeros((T, nlon), dtype=bool)
    keep[np.arange(T), anchor] = has
    lat_anchor = lats[np.arange(T), anchor]
    jj = np.arange(nlon)
    for direction in (1, -1):
        curr = lat_anchor.copy()
        active = has.copy()
        order = jj if direction == 1 else jj[::-1]
        for j in order:
            side = (j > anchor) if direction == 1 else (j < anchor)
            lj = lats[:, j]
            ok = active & side & np.isfinite(lj) & (np.abs(lj - curr) <= max_jump)
            stop = active & side & ~ok
            keep[:, j] |= ok
            curr = np.where(ok, lj, curr)
            active &= ~stop
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        out = np.nanmean(np.where(keep, lats, np.nan), axis=1) if T else np.array([])
    out[~has] = np.nan
    return out


# ----------------------------------------------------------------------------- 統計
def trend_eff(x, y):
    """回傳 slope, intercept, p_eff, ci95（自動略過 NaN）"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 4:
        return np.nan, np.nan, np.nan, np.nan
    res = stats.linregress(x, y)
    e = y - (res.slope * x + res.intercept)
    e = e - e.mean()
    r1 = np.sum(e[:-1] * e[1:]) / np.sum(e ** 2) if np.sum(e ** 2) > 0 else 0.0
    if r1 > 0:
        df_eff = max(n * (1 - r1) / (1 + r1) - 2.0, 1.0)
        se = res.stderr * np.sqrt((1 + r1) / (1 - r1))
    else:
        df_eff = n - 2.0
        se = res.stderr
    p_eff = 2.0 * stats.t.sf(abs(res.slope / se), df=df_eff) if se > 0 else np.nan
    ci95 = stats.t.ppf(0.975, df_eff) * se
    return res.slope, res.intercept, p_eff, ci95


def trend_map_eff(y, x=None):
    """y: (n, ...)。逐格點線性迴歸斜率與有效自由度 p 值"""
    y = np.asarray(y, float)
    n = y.shape[0]
    x = np.arange(n, dtype=float) if x is None else np.asarray(x, float)
    xm = x - x.mean()
    sxx = np.sum(xm ** 2)
    shp = (n,) + (1,) * (y.ndim - 1)
    ym = y - y.mean(axis=0)
    slope = np.sum(xm.reshape(shp) * ym, axis=0) / sxx
    resid = ym - slope[None] * xm.reshape(shp)
    ss = np.sum(resid ** 2, axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        se = np.sqrt(ss / (n - 2) / sxx)
        r1 = np.sum(resid[:-1] * resid[1:], axis=0) / ss
        r1 = np.where(np.isfinite(r1), np.clip(r1, -0.99, 0.99), 0.0)
        pos = r1 > 0
        df_eff = np.where(pos, np.maximum(n * (1 - r1) / (1 + r1) - 2.0, 1.0), n - 2.0)
        se_eff = np.where(pos, se * np.sqrt((1 + r1) / (1 - r1)), se)
        t = slope / se_eff
    p = 2.0 * stats.t.sf(np.abs(t), df=df_eff)
    return slope, p


def theil_mk(x, y):
    """Theil–Sen 斜率與 Mann–Kendall（Kendall tau）p 值"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    s = stats.theilslopes(y[ok], x[ok])
    tau = stats.kendalltau(x[ok], y[ok])
    return s[0], s[1], tau.pvalue


def corr(a, b, detrend=False):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if detrend:
        t = np.arange(len(a))
        a = a - np.polyval(np.polyfit(t, a, 1), t)
        b = b - np.polyval(np.polyfit(t, b, 1), t)
    return stats.pearsonr(a, b)


def fmt_trend(slope, ci, p, scale=10.0, unit='', nd=2):
    return f'{slope * scale:+.{nd}f} ± {ci * scale:.{nd}f}{unit} decade$^{{-1}}$ (p={p:.2g})'


# ----------------------------------------------------------------------------- 資料讀取
def read_monthly_z_global(level, lat_n=50.0, lat_s=0.0):
    """ERA5 月平均位勢高度 (gpm, z/g0，g0 = 9.8)，1979–2024 年 6–11 月共 276 個月。
    6–9 月：Monthly_1979-2024_pre.nc；10–11 月：AGU_review/ERA5_monthly/Monthly_z_1979-2024_ON.nc
    回傳 z (276, nlat, 1440)、lat（lat_n→lat_s）、lon（0–359.75）"""
    out = lat_out = lon_out = None
    filled = np.zeros(NM, dtype=bool)
    for path in (Z_JJAS_FILE, Z_ON_FILE):
        with nc.Dataset(path) as d:
            d.set_auto_mask(False)
            lat = np.array(d.variables['latitude'][:])
            lon = np.array(d.variables['longitude'][:])
            jl = np.where((lat <= lat_n + 1e-6) & (lat >= lat_s - 1e-6))[0]
            plev = np.array(d.variables['pressure_level'][:])
            k = int(np.where(np.isclose(plev, level))[0][0])
            tv = d.variables['valid_time']
            dates = nc.num2date(tv[:], tv.units)
            z = d.variables['z']
            if out is None:
                out = np.full((NM, len(jl), len(lon)), np.nan, dtype=np.float32)
                lat_out, lon_out = lat[jl], lon
            for it, dt in enumerate(dates):
                if not (6 <= dt.month <= 11 and YEARS[0] <= dt.year <= YEARS[-1]):
                    continue
                idx = month_index(dt.year, dt.month)
                out[idx] = np.asarray(z[it, k, jl[0]:jl[-1] + 1, :], dtype=np.float32) / G0
                filled[idx] = True
    missing = np.where(~filled)[0]
    if len(missing):
        raise RuntimeError(f'缺少 {len(missing)} 個月的 z{level}，例如索引 {missing[:5]}')
    return out, lat_out, lon_out


def wnp_subset_index(lat, lon):
    """把全球 0.25° 網格對應到 100–180°E、50→0°N"""
    jlat = np.array([int(np.argmin(np.abs(lat - v))) for v in LAT])
    jlon = np.array([int(np.argmin(np.abs(lon - v))) for v in LON])
    assert np.allclose(lat[jlat], LAT) and np.allclose(lon[jlon], LON)
    return jlat, jlon


U500_CACHE = OUT_DIR + 'u500_monthly_and_TC_dudy.nc'


def _u500_month_worker(args):
    i0, nh, year, month, tc_hours = args
    with nc.Dataset(UV500_FILE) as d:
        u = np.asarray(d.variables['U'][i0:i0 + nh], dtype=np.float32)
    mean = u.mean(axis=0)
    if len(tc_hours):
        y_m = np.deg2rad(LAT) * R_EARTH_KM * 1000.0
        dudy = np.gradient(u[tc_hours], y_m, axis=1)
        return mean, dudy.sum(axis=0), len(tc_hours)
    return mean, np.zeros_like(mean), 0


def load_u500_monthly(n_workers=8):
    """500 hPa u 的月平均 (276, 201, 321)，以及在 TC 時刻的 ∂u/∂y 年平均 (46, 201, 321)。第一次會計算並存檔"""
    if os.path.exists(U500_CACHE):
        with nc.Dataset(U500_CACHE) as d:
            return (np.array(d.variables['u500_monthly']), np.array(d.variables['dudy500_tc_yearly']),
                    np.array(d.variables['n_tc_hours']))
    from multiprocessing import Pool
    with nc.Dataset(TC_TIME_FILE) as d:
        tct = np.array(d.variables['time']).astype(np.int64)
    starts, lengths = hourly_month_starts()
    tasks = []
    for y in YEARS:
        for m in MONTHS:
            idx = month_index(y, m)
            sel = tct[(tct // 1000000 == y) & ((tct // 10000) % 100 == m)]
            hrs = ((sel // 100) % 100 - 1) * 24 + sel % 100
            tasks.append((starts[idx], lengths[idx], y, m, np.unique(hrs).astype(int)))
    with Pool(n_workers) as pool:
        res = pool.map(_u500_month_worker, tasks)
    u_mon = np.stack([r[0] for r in res])
    dudy_sum = np.zeros((NY,) + u_mon.shape[1:])
    n_tc = np.zeros(NY)
    for (mean, s, n), t in zip(res, tasks):
        iy = t[2] - YEARS[0]
        dudy_sum[iy] += s
        n_tc[iy] += n
    dudy_tc = dudy_sum / np.maximum(n_tc, 1)[:, None, None]
    with nc.Dataset(U500_CACHE, 'w') as d:
        d.createDimension('month', NM)
        d.createDimension('year', NY)
        d.createDimension('lat', len(LAT))
        d.createDimension('lon', len(LON))
        d.createVariable('lat', 'f4', ('lat',))[:] = LAT
        d.createVariable('lon', 'f4', ('lon',))[:] = LON
        v = d.createVariable('u500_monthly', 'f4', ('month', 'lat', 'lon'), zlib=True)
        v[:] = u_mon
        v.units = 'm s-1'
        v.description = 'Monthly mean (Jun-Nov 1979-2024) of hourly ERA5 u500 from UV_hourly_500.nc'
        v = d.createVariable('dudy500_tc_yearly', 'f4', ('year', 'lat', 'lon'), zlib=True)
        v[:] = dudy_tc
        v.units = 's-1'
        v.description = 'Yearly mean of du500/dy over the TC times in TC_time_1979_2024_noET_34kt.nc'
        d.createVariable('n_tc_hours', 'f4', ('year',))[:] = n_tc
    return u_mon, dudy_tc, n_tc


# ----------------------------------------------------------------------------- 繪圖
def setup_map(ax, extent=(100, 180, 0, 50), labelsize=12, left=True, bottom=True, coast_color='k'):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
    ax.set_extent(list(extent), crs=ccrs.PlateCarree())
    ax.coastlines(resolution='50m', linewidth=0.7 if coast_color == 'k' else 0.8, color=coast_color)
    ax.add_feature(cfeature.BORDERS, linewidth=0.4, linestyle=':')
    ax.set_xticks(np.arange(extent[0], extent[1] + 1, 20), crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(extent[2], extent[3] + 1, 10), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=labelsize)
    if not left:
        ax.set_yticklabels([])
    if not bottom:
        ax.set_xticklabels([])


def stipple(ax, p, alpha=0.05, step=6, lon=LON, lat=LAT, size=0.6):
    import cartopy.crs as ccrs
    sig = np.asarray(p) < alpha
    yy, xx = np.meshgrid(np.arange(0, len(lat), step), np.arange(0, len(lon), step), indexing='ij')
    s = sig[yy, xx]
    ax.scatter(lon[xx][s], lat[yy][s], s=size, c='k', transform=ccrs.PlateCarree(), zorder=5)
