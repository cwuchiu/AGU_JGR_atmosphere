#%%
# =============================================================================
# [revision] 修訂版 (2026-12-06)；由 AGU_review/Tvbar_polynomial_fit.py 修改
#   * 設定由 revision_config.py 決定（環境變數 REV_CASE = paper / adj2004 / adj1992 / adj1979 / adj1979bic）：
#       擬合期間 = 起始年–2024 JJASON；區域平均（paper 不加權，其餘 cos(lat) 面積加權）；
#       距平以擬合期間的平均季節循環為準
#       基準 ref：paper = fit[0]；其餘 = 起始年 6–11 月「觀測」Tv 距平的平均（與階數無關）
#   * 調整量 offset_gpm[m] = 20.3 × (fit[m] − ref)，1979–2024 共 276 個月，起始年 6 月起（year >= 起始年）
#     才有值、之前為 0，存在 fit_curve.nc，下游腳本直接讀取
#   * 階數比較：月資料 AIC、AICc、BIC（n = 月數），另列年平均 (n = 年數) 的 AIC/BIC
# [revision 第二版] (2026-12-06)
#   * 階數比較擴大到 1–25 階（rc.MAX_DEGREE）；adj1979、adj1992 的階數 = 月資料 AIC 最小的階數，
#     paper = 4、adj2004 = 5 維持固定
#   * 擬合改用 Legendre 多項式基底（時間索引線性對應到 [−1, 1]）：與原本的冪次基底是同一組多項式、
#     10 階以內結果相同，但 25 階時仍數值穩定
#   * 圖加上 AIC / AICc / BIC 對階數的曲線；fit_curve.nc 記錄 g0（= 9.8）
# [revision 第三版] (2026-12-07)
#   * rc.FIT_DEGREE 可以是 'BIC'（adj1979bic）：階數 = 月資料 BIC 最小的階數
# [revision 第四版] (2026-12-07)
#   * 選階準則統一為月資料的 AIC，只測試 1–8 階（rc.MAX_DEGREE = 8）：
#     adj1979bic（1979–2024）= 6 階、adj2004（2004–2024）= 5 階，與第三版使用的階數相同
#   * adj1979（13 階）、adj1992（21 階）、paper（4 階）為固定階數
#   * AICc、BIC 仍列出作為參考，不用來選階
# =============================================================================
import numpy as np
import netCDF4 as nc
from numpy.polynomial import legendre as leg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import revision_config as rc

OUT_DIR = rc.OUT_DIR
TV_MONTHLY_FILE = '/Dellwork4/cwuchiu/Tvbar_hgt_monthly.nc'   # Tvbar_m 只跟 Tv 有關，讀原本的月平均檔
FIT_START_YEAR = rc.ADJ_START_YEAR
FIT_END_YEAR = 2024
MAX_DEGREE = rc.MAX_DEGREE
AREA_WEIGHT = rc.AREA_WEIGHT

lon = np.linspace(100, 180, 321)
lat = np.linspace(50, 0, 201)

year_num = FIT_END_YEAR - FIT_START_YEAR + 1
with nc.Dataset(TV_MONTHLY_FILE) as ncfile:
    Tvbar = np.array(ncfile.variables['Tvbar_m'][276 - year_num * 6:276])

Tvbar_reshaped = Tvbar.reshape((year_num, 6, 201, 321))
Tvbar_SeasonalCycle = np.nanmean(Tvbar_reshaped, axis=0)
anomaly = (Tvbar_reshaped - Tvbar_SeasonalCycle).reshape((year_num * 6, 201, 321))

if AREA_WEIGHT:
    w2d = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], (201, 321))
else:
    w2d = np.ones((201, 321))
valid = np.isfinite(anomaly)
anomaly_s = (np.nansum(anomaly * w2d, axis=(1, 2))
             / np.sum(w2d[None, :, :] * valid, axis=(1, 2)))

n_idx = np.arange(year_num * 6)
time = FIT_START_YEAR + n_idx // 6 + (n_idx % 6 + 6 - 0.5) / 12.0
x_fit = np.linspace(-1.0, 1.0, len(n_idx))          # 時間索引線性對應到 [−1, 1]

# 年平均（6–11 月）序列，供年資料的 AIC/BIC
anomaly_y = anomaly_s.reshape(year_num, 6).mean(axis=1)
x_y = np.linspace(-1.0, 1.0, year_num)


def poly_fit(x, y, deg):
    return leg.legval(x, leg.legfit(x, y, deg))


def criteria(y, y_pred, k):
    n = len(y)
    sse = np.sum((y - y_pred) ** 2)
    aic = n * np.log(sse / n) + 2 * k
    bic = n * np.log(sse / n) + k * np.log(n)
    aicc = aic + 2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else np.nan
    return aic, bic, aicc


rows = []
print(f'Tv anomaly fit {FIT_START_YEAR}-{FIT_END_YEAR} JJASON, area-weighted = {AREA_WEIGHT}, n = {len(anomaly_s)} months')
print(f'{"deg":>4}{"AIC":>11}{"AICc":>11}{"BIC":>11}   {"AIC_yr":>9}{"BIC_yr":>9}  (yearly n = {year_num})')
for deg in range(1, MAX_DEGREE + 1):
    aic, bic, aicc = criteria(anomaly_s, poly_fit(x_fit, anomaly_s, deg), deg + 1)
    if deg + 2 < year_num:
        aic_y, bic_y, _ = criteria(anomaly_y, poly_fit(x_y, anomaly_y, deg), deg + 1)
    else:
        aic_y = bic_y = np.nan
    rows.append((deg, aic, aicc, bic, aic_y, bic_y))
    print(f'{deg:>4}{aic:>11.2f}{aicc:>11.2f}{bic:>11.2f}   {aic_y:>9.2f}{bic_y:>9.2f}')
rows = np.array(rows)
best = {name: int(rows[np.nanargmin(rows[:, j]), 0]) for j, name in ((1, 'AIC'), (2, 'AICc'), (3, 'BIC'), (4, 'AIC_yr'), (5, 'BIC_yr'))}
if rc.FIT_DEGREE == 'AIC':
    USED_DEGREE = best['AIC']
    DEGREE_RULE = f'minimum monthly AIC over degrees 1-{MAX_DEGREE}'
else:
    USED_DEGREE = int(rc.FIT_DEGREE)
    DEGREE_RULE = 'fixed'
print('best degree:', best, f'| used degree = {USED_DEGREE} ({DEGREE_RULE})')
aic_min = np.nanmin(rows[:, 1])
near = rows[rows[:, 1] - aic_min <= 2.0, 0].astype(int)
print(f'degrees with AIC within 2 of the minimum: {near.tolist()}')

fit_curve = poly_fit(x_fit, anomaly_s, USED_DEGREE)
if rc.REF_MODE == 'fit0':
    ref = float(fit_curve[0])                     # 論文原設定：擬合曲線的第一個值
    ref_def = 'fit_curve[0] (first fitted value, paper setting)'
else:
    ref = float(anomaly_s[:6].mean())             # 起始年 6–11 月觀測平均
    ref_def = f'observed (unfitted) Tv anomaly averaged over Jun-Nov {FIT_START_YEAR}'
offset_fit = rc.COEF_HYPSO * (fit_curve - ref)
offset_gpm = np.zeros(rc.NM)
i0 = rc.month_index(FIT_START_YEAR, 6)            # 起始年 6 月起調整（year >= 起始年）
offset_gpm[i0:] = offset_fit
print(f'ref = {ref:+.4f} K ({ref_def}); fit[0] = {fit_curve[0]:+.4f} K')
print(f'offset: first year mean {offset_fit[:6].mean():+.2f} gpm, last year mean {offset_fit[-6:].mean():+.2f} gpm, '
      f'2024 − {FIT_START_YEAR} = {offset_fit[-6:].mean() - offset_fit[:6].mean():+.2f} gpm')
late = np.arange(rc.NM) >= rc.month_index(2002, 6)
print(f'mean offset 1979–2001 {offset_gpm[~late].mean():+.2f} gpm, 2002–2024 {offset_gpm[late].mean():+.2f} gpm')
yy = anomaly_y - np.polyval(np.polyfit(np.arange(year_num), anomaly_y, 1), np.arange(year_num))
ff = fit_curve.reshape(year_num, 6).mean(axis=1)
ff = ff - np.polyval(np.polyfit(np.arange(year_num), ff, 1), np.arange(year_num))
print(f'fraction of the linearly detrended (interannual) yearly Tv variance in the fit: '
      f'{1 - np.sum((yy - ff) ** 2) / np.sum(yy ** 2):.2f}')

# ================================ 圖
fig, axs = plt.subplots(3, 1, figsize=(9, 11.5), gridspec_kw={'height_ratios': [1.3, 1, 1]})
ax = axs[0]
ax.plot(time, anomaly_s, color='r', lw=1,
        label='Tvbar anomaly (' + ('area-weighted' if AREA_WEIGHT else 'unweighted') + ')')
ax.plot(time, fit_curve, color='b', ls='--', lw=2, label=f'Polynomial fit (deg = {USED_DEGREE})')
ax.hlines(ref, time[0], time[5], color='k', lw=4,
          label='Reference: fit[0]' if rc.REF_MODE == 'fit0' else f'Reference: observed Jun–Nov {FIT_START_YEAR} mean')
ax.set_ylabel('Tvbar anomaly (K)', fontsize=13)
ax.legend(fontsize=10, loc='upper left')
ax.set_title(f'Tvbar anomaly fit, {FIT_START_YEAR}–{FIT_END_YEAR} JJASON', fontsize=15)
ax.grid(ls=':', alpha=0.5)
ax = axs[1]
t_all = 1979 + np.arange(rc.NM) // 6 + (np.arange(rc.NM) % 6 + 6 - 0.5) / 12.0
ax.plot(t_all, offset_gpm, color='b', lw=1.8)
ax.axhline(0, color='k', lw=0.8)
ax.set_ylabel('Offset subtracted from Z500 (gpm)', fontsize=12)
ax.set_xlabel('Year', fontsize=13)
ax.set_xlim(1979, 2025)
ax.grid(ls=':', alpha=0.5)
ax.set_title('Monthly adjustment, 20.3 × (fit − ref)', fontsize=13)
ax = axs[2]
for j, name, col in ((1, 'AIC', 'k'), (2, 'AICc', 'tab:green'), (3, 'BIC', 'tab:purple')):
    ax.plot(rows[:, 0], rows[:, j] - np.nanmin(rows[:, j]), '-o', ms=3.5, color=col,
            label=f'{name} (min at {best[name]})')
ax.axvline(USED_DEGREE, color='b', ls='--', lw=1.5, label=f'used: {USED_DEGREE} ({DEGREE_RULE})')
ax.axhline(2.0, color='gray', ls=':', lw=1)
ax.set_xlim(0.5, max(MAX_DEGREE, USED_DEGREE) + 0.5)
ax.set_ylim(-1, 40)
ax.set_xlabel('Polynomial degree', fontsize=12)
ax.set_ylabel('criterion − its minimum', fontsize=12)
ax.legend(fontsize=9, loc='upper right')
ax.grid(ls=':', alpha=0.5)
ax.set_title(f'Order selection, monthly n = {len(anomaly_s)}', fontsize=13)
plt.tight_layout()
plt.savefig(OUT_DIR + 'Tvbar_fit_curve.png', dpi=300)

# ================================ 輸出
with nc.Dataset(rc.FIT_FILE, 'w', format='NETCDF4') as strong:
    strong.createDimension('time', year_num * 6)
    strong.createDimension('month', rc.NM)
    strong.createDimension('degree', MAX_DEGREE)
    strong.createVariable('fit_curve', np.float32, ('time',))[:] = fit_curve
    strong.createVariable('Tvbar_anomaly_domain_mean', np.float32, ('time',))[:] = anomaly_s
    strong.createVariable('decimal_year', np.float64, ('time',))[:] = time
    v = strong.createVariable('offset_gpm', np.float64, ('month',))
    v[:] = offset_gpm
    v.description = ('Gpm subtracted from Z500 for each JJASON month 1979–2024 (index (year-1979)*6 + month-6): '
                     '20.3*(fit[m] - ref), from June of adj_start_year on (year >= adj_start_year), zero before')
    strong.createVariable('degree', np.int32, ('degree',))[:] = rows[:, 0].astype(np.int32)
    for j, name in enumerate(('AIC', 'AICc', 'BIC', 'AIC_yearly', 'BIC_yearly')):
        strong.createVariable(name, np.float64, ('degree',))[:] = rows[:, j + 1]
    strong.best_degree = USED_DEGREE
    strong.degree_rule = DEGREE_RULE
    strong.aic_best_degree = best['AIC']
    strong.aicc_best_degree = best['AICc']
    strong.bic_best_degree = best['BIC']
    strong.aic_yearly_best_degree = best['AIC_yr']
    strong.bic_yearly_best_degree = best['BIC_yr']
    strong.max_degree_tested = MAX_DEGREE
    strong.area_weighted = int(AREA_WEIGHT)
    strong.fit_period = f'{FIT_START_YEAR}-{FIT_END_YEAR} JJASON'
    strong.fit_basis = 'Legendre polynomials on the month index mapped linearly to [-1, 1]'
    strong.adj_start_year = FIT_START_YEAR
    strong.ref_K = ref
    strong.ref_mode = rc.REF_MODE
    strong.ref_definition = ref_def
    strong.g0 = rc.G0
    strong.case = rc.CASE
print('Saved', rc.FIT_FILE)
