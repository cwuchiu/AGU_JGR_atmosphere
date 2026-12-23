#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Figure R17 of the response letter (same picture as Figure 5)
# copied from AGU_revision/final_figures_pvalue/FigureN22_WNPSH_frequency_trend.py; picture: ../Figures/FigureR17.png
"""
Figure R17: hourly WNPSH frequency, early and late means and trend (1 × 3)
  (a) early (1979–2001) mean frequency      (b) late (2002–2024) mean frequency
  (c) linear trend of the yearly frequency (pp per decade)
  regional means are printed only
Usage: python FigureN22_WNPSH_frequency_trend.py [case]
Input: compare/Revision_hourly_configs.npz (freq)
Output: ../Figures/FigureR17.png, output/Revision_WNPSH_frequency_trend[_case].npz
  (2026-12-10) Z500 with a subscript in the titles; legend 'center' (was 'centre'); (c) title and colour-bar label
    'occurrence frequency' (was 'frequency')
"""
import os
import sys
import numpy as np
import cartopy.crs as ccrs
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
REV = '/Dellwork4/cwuchiu/AGU_revision/'
CMP = REV + 'compare/'
FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output') + '/'   # other output
MAIN = 'adj1979bic'
YEARS = np.arange(1979, 2025)
LATE = YEARS >= 2002
TITLE_SIZE, LABEL_SIZE, TICK_SIZE, LEGEND_SIZE = 20, 18, 16, 15
PVALUE = 'p-value'


def linregress_trend(x, y):
    """linear trend and p-value"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    res = stats.linregress(x[ok], y[ok])
    return res.slope, res.intercept, res.pvalue, stats.t.ppf(0.975, ok.sum() - 2.0) * res.stderr


def save(fig, name, tight=True):
    if tight:
        fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(FIG_DIR + name, dpi=600, bbox_inches='tight')
    plt.close(fig)
    print('saved', FIG_DIR + name, flush=True)

CASE = sys.argv[1] if len(sys.argv) > 1 else MAIN
SUFFIX = '' if CASE == MAIN else f'_{CASE}'
z = np.load(CMP + 'Revision_hourly_configs.npz', allow_pickle=True)
ic = [str(c) for c in z['cfg']].index(CASE)
thr = float(z['thr'][ic])
off = z['off'][ic].astype(float)
NH = np.array([30, 31, 31, 30, 31, 30]) * 24.0   # hours in each month, Jun–Nov
fm = z['freq'][:, ic].astype(float).reshape(46, 6, 201, 321) * 100.0   # (year, month, ny, nx) %
LAT, LON = np.linspace(50, 0, 201), np.linspace(100, 180, 321)
LON2D, LAT2D = np.meshgrid(LON, LAT)
W = np.cos(np.deg2rad(LAT2D))
E, L = ~LATE, LATE
YR = YEARS.astype(float)
HGT = '$Z_{500}$' if np.allclose(off, 0.0) else 'adjusted $Z_{500}$'


def season_mean(months):
    w = NH[months]
    return (fm[:, months] * w[None, :, None, None]).sum(axis=1) / w.sum()


def trend_map(y):
    """grid-point linear trend and p-value"""
    n = len(YR)
    x = YR - YR.mean()
    sxx = np.sum(x ** 2)
    ya = y - y.mean(axis=0)
    slope = np.tensordot(x, ya, axes=(0, 0)) / sxx
    e = ya - slope[None] * x[:, None, None]
    sse = np.sum(e ** 2, axis=0)
    ok = sse > 1e-12
    with np.errstate(invalid='ignore', divide='ignore'):
        se = np.sqrt(sse / (n - 2.0) / sxx)
        p = np.where(ok, 2.0 * stats.t.sf(np.abs(slope / se), df=n - 2.0), 1.0)
    return slope, np.nan_to_num(p, nan=1.0), ok


def fdr_mask(p, ok, alpha=0.10):
    """Benjamini–Hochberg FDR mask"""
    pv = np.sort(p[ok])
    m = len(pv)
    below = pv <= alpha * np.arange(1, m + 1) / m
    if not below.any():
        return np.zeros(p.shape, bool), 0.0
    pmax = pv[np.where(below)[0].max()]
    return ok & (p <= pmax), pmax


fy = season_mean(np.arange(6))   # (46, ny, nx) Jun–Nov
fe, fl = fy[E].mean(0), fy[L].mean(0)
slope, p_t, ok = trend_map(fy)
tr = slope * 10.0   # pp per decade
fdr, pmax = fdr_mask(p_t, ok)
with np.errstate(invalid='ignore'):
    p_w = np.nan_to_num(stats.ttest_ind(fy[L], fy[E], axis=0, equal_var=False).pvalue, nan=1.0)

BOXES = (('Northern flank (30–40°N, 130–170°E)', (30, 40, 130, 170), 'darkgreen'),
         ('Core (22–30°N, 130–170°E)', (22, 30, 130, 170), 'dimgray'),
         ('Southern flank (12–22°N, 130–170°E)', (12, 22, 130, 170), 'royalblue'),
         ('Western end (18–30°N, 110–130°E)', (18, 30, 110, 130), 'firebrick'))


def box_series(f, box):
    la0, la1, lo0, lo1 = box
    m = (LAT2D >= la0) & (LAT2D <= la1) & (LON2D >= lo0) & (LON2D <= lo1)
    return (f[:, m] * W[m]).sum(axis=1) / W[m].sum()


def centroid(f):
    """area-weighted centre: weight = frequency × cos(lat)"""
    w = f * W
    tot = w.sum(axis=(-2, -1))
    return (w * LON2D).sum(axis=(-2, -1)) / tot, (w * LAT2D).sum(axis=(-2, -1)) / tot


def bwr_white(levels):
    """custom_bwr colours"""
    ramp = mcolors.LinearSegmentedColormap.from_list('bwr_ramp', [(0, 'blue'), (0.5, 'white'), (1, 'red')])
    mid = 0.5 * (levels[:-1] + levels[1:])
    cmap = mcolors.ListedColormap([ramp(0.5 + 0.5 * m / levels.max()) for m in mid])
    cmap.set_under(ramp(0.0))
    cmap.set_over(ramp(1.0))
    return cmap, mcolors.BoundaryNorm(levels, cmap.N)


C_E, C_L = 'navy', 'crimson'
MAP_TITLE, MAP_TICK, MAP_LEGEND, CLABEL = 23, 20, 18, 15   # fonts for the 1 × 3 layout
pc = ccrs.PlateCarree()
fig = plt.figure(figsize=(36, 8))
gs = fig.add_gridspec(1, 3, wspace=0.42)
ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, k], projection=pc) for k in range(3))


def base(ax, title):
    ax.set_xticks(np.linspace(-180, 180, 19), crs=pc)   # every 20°
    ax.set_yticks(np.linspace(-90, 90, 19), crs=pc)
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.set_extent([100, 180, 0, 50], crs=pc)
    ax.tick_params(axis='both', labelsize=MAP_TICK)
    ax.coastlines(resolution='50m', linewidth=1, alpha=0.8)
    ax.set_title(title, fontsize=MAP_TITLE, fontweight='bold', y=1.03)


def cbar(ax, cf, label, **kw):
    cax = inset_axes(ax, width='3.2%', height='100%', loc='lower left', bbox_to_anchor=(1.03, 0.0, 1, 1), bbox_transform=ax.transAxes,
                     borderpad=0)
    cb = fig.colorbar(cf, cax=cax, orientation='vertical', **kw)
    cb.set_label(label, fontsize=MAP_TICK, labelpad=12)
    cb.ax.tick_params(labelsize=MAP_TICK)
    cb.ax.minorticks_off()


# (a)(b) early and late mean frequency
levf = np.arange(0, 101, 10)
cols_f = [plt.get_cmap('YlOrRd')(m / 100.0) for m in 0.5 * (levf[:-1] + levf[1:])]
cols_f[0] = 'white'
cmap_f = mcolors.ListedColormap(cols_f)
norm_f = mcolors.BoundaryNorm(levf, cmap_f.N)
for ax, f_, col, ls, per, tag in ((ax_a, fe, C_E, '--', '1979–2001', 'a'), (ax_b, fl, C_L, '-', '2002–2024', 'b')):
    base(ax, f'({tag}) Frequency of {HGT} ≥ {thr:.0f} gpm\n{per}')
    cf = ax.contourf(LON, LAT, f_, levels=levf, cmap=cmap_f, norm=norm_f, alpha=0.60, transform=pc)
    cs = ax.contour(LON, LAT, f_, levels=levf[1:-1], colors='k', linewidths=0.8, transform=pc)
    ax.clabel(cs, inline=True, fontsize=CLABEL, fmt='%.0f')
    ax.contour(LON, LAT, f_, levels=[50], colors=col, linewidths=3, linestyles=ls, transform=pc)
    clon, clat = centroid(f_)
    ax.plot(clon, clat, marker='*', markersize=30, markerfacecolor=col, markeredgecolor='k', markeredgewidth=1.2, linestyle='none',
            transform=pc, zorder=6)
    ax.legend(handles=[Line2D([], [], color=col, linestyle=ls, linewidth=3, label=f'50%, {per}'),
                       Line2D([], [], marker='*', markersize=22, markerfacecolor=col, markeredgecolor='k', linestyle='none',
                              label=f'Area-weighted center: {clon:.2f}°E, {clat:.2f}°N')],
              fontsize=MAP_LEGEND, loc='lower left', framealpha=0.9)
    cbar(ax, cf, 'Frequency (% of hours, Jun–Nov)')

# (c) linear trend
base(ax_c, f'(c) Linear trend of the occurrence frequency\n1979–2024')
vmax, step = (3.0, 0.5) if np.nanmax(np.abs(tr)) <= 3.6 else (10.0, 2.0)
pos = np.concatenate([[0.5], np.arange(step if step > 0.5 else 2 * step, vmax + 1e-6, step)])
levt = np.concatenate([-pos[::-1], pos])
cmap_t, norm_t = bwr_white(levt)
cf = ax_c.contourf(LON, LAT, tr, levels=levt, cmap=cmap_t, norm=norm_t, alpha=0.7, extend='both', transform=pc)
cs = ax_c.contour(LON, LAT, tr, levels=levt, colors='k', linewidths=0.8, transform=pc)
ax_c.clabel(cs, inline=True, fontsize=CLABEL, fmt='%g')
plt.rcParams['hatch.color'] = 'gray'
ax_c.contourf(LON, LAT, p_t, levels=[0, 0.05], colors='none', hatches=['////'], transform=pc)
ax_c.contour(LON, LAT, fe, levels=[50], colors=C_E, linewidths=3, linestyles='--', transform=pc)
ax_c.contour(LON, LAT, fl, levels=[50], colors=C_L, linewidths=3, linestyles='-', transform=pc)
ax_c.legend(handles=[Line2D([], [], color=C_E, linestyle='--', linewidth=3, label='50%, 1979–2001'),
                     Line2D([], [], color=C_L, linestyle='-', linewidth=3, label='50%, 2002–2024')],
            fontsize=MAP_LEGEND, loc='lower left', framealpha=0.9)
cbar(ax_c, cf, 'Occurrence frequency trend\n(percentage points / decade)', spacing='proportional', format='%g',
     ticks=levt if step > 0.5 else [v for v in levt if abs(v) == 0.5 or float(v).is_integer()])

# numbers
aw = W / W.sum()
print(f'case = {CASE}; threshold = {thr:.0f} gpm; mean offset early {off.reshape(46, 6).mean(1)[E].mean():+.2f}, '
      f'late {off.reshape(46, 6).mean(1)[L].mean():+.2f} gpm')
print(f'  maximum frequency: early {fe.max():.1f}% at {LAT2D.ravel()[fe.argmax()]:.2f}°N, {LON2D.ravel()[fe.argmax()]:.2f}°E; '
      f'late {fl.max():.1f}% at {LAT2D.ravel()[fl.argmax()]:.2f}°N, {LON2D.ravel()[fl.argmax()]:.2f}°E')
(ce_lon, ce_lat), (cl_lon, cl_lat) = centroid(fe), centroid(fl)
print(f'  area-weighted centre (weights = frequency x cos(lat), whole domain): early {ce_lon:.2f}°E, {ce_lat:.2f}°N; '
      f'late {cl_lon:.2f}°E, {cl_lat:.2f}°N (late − early {cl_lon - ce_lon:+.2f}° lon, {cl_lat - ce_lat:+.2f}° lat)')
cy_lon, cy_lat = centroid(fy)
for nm, y in (('longitude', cy_lon), ('latitude', cy_lat)):
    s, _, p, ci = linregress_trend(YR, y)
    t = stats.ttest_ind(y[L], y[E], equal_var=False)
    print(f'    yearly centre {nm}: early {y[E].mean():.2f}, late {y[L].mean():.2f} (Welch p = {t.pvalue:.3f}); '
          f'trend {s * 10:+.2f} ± {ci * 10:.2f}° / decade (pvalue = {p:.3f})')
dom = (fy * aw).sum(axis=(1, 2))
s, _, p, ci = linregress_trend(YR, dom)
print(f'  domain mean (0–50°N, 100°E–180°) frequency: early {dom[E].mean():.2f}%, late {dom[L].mean():.2f}%; '
      f'trend {s * 10:+.2f} ± {ci * 10:.2f} pp / decade (pvalue = {p:.3f})')
print(f'  trend map: min {tr.min():+.2f}, max {tr.max():+.2f} pp / decade; area with pvalue < 0.05: '
      f'positive {100 * aw[(p_t < 0.05) & (tr > 0)].sum():.1f}%, negative {100 * aw[(p_t < 0.05) & (tr < 0)].sum():.1f}% of the domain '
      f'(5% expected by chance); passing FDR (alpha = 0.10): ' + (f'{100 * aw[fdr].sum():.1f}% (p <= {pmax:.2e})' if fdr.any() else 'none'))
print(f'  late − early difference: min {np.min(fl - fe):+.2f}, max {np.max(fl - fe):+.2f} pp; area with Welch p < 0.05: '
      f'positive {100 * aw[(p_w < 0.05) & (fl > fe)].sum():.1f}%, negative {100 * aw[(p_w < 0.05) & (fl < fe)].sum():.1f}%; '
      f'pattern correlation between the trend map and the difference map {np.corrcoef(tr.ravel(), (fl - fe).ravel())[0, 1]:.3f}')
seasons = (('Jun–Nov', np.arange(6)), ('Jun–Aug', np.arange(0, 3)), ('Sep–Nov', np.arange(3, 6)))
out = {}
for sname, months in seasons:
    fs = fy if sname == 'Jun–Nov' else season_mean(months)
    print(f'  [{sname}]')
    for name, b, _ in BOXES:
        ye = box_series(fs, b)
        t = stats.ttest_ind(ye[L], ye[E], equal_var=False)
        s, _, p, ci = linregress_trend(YR, ye)
        print(f'    {name:<38} {ye[E].mean():5.1f}% → {ye[L].mean():5.1f}% ({ye[L].mean() - ye[E].mean():+.1f}, Welch p = {t.pvalue:.3f}); '
              f'trend {s * 10:+.2f} ± {ci * 10:.2f} pp / decade (pvalue = {p:.3f})')
        out[f'{sname}|{name}'] = ye
for lo in (130, 140, 150, 160):
    j = int(np.argmin(np.abs(LON - lo)))
    r = []
    for f_ in (fe, fl):
        idx = np.where(f_[:, j] >= 50)[0]
        r.append((LAT[idx.min()], LAT[idx.max()]) if len(idx) else (np.nan, np.nan))
    print(f'  50% frequency band at {lo}°E: early {r[0][1]:.2f}–{r[0][0]:.2f}°N, late {r[1][1]:.2f}–{r[1][0]:.2f}°N '
          f'(north edge {r[1][0] - r[0][0]:+.2f}°, south edge {r[1][1] - r[0][1]:+.2f}°)')
os.makedirs(OUT_DIR, exist_ok=True)
np.savez_compressed(OUT_DIR + f'Revision_WNPSH_frequency_trend{SUFFIX}.npz', lat=LAT, lon=LON, years=YEARS, freq_yearly=fy.astype(np.float32),
                    freq_early=fe, freq_late=fl, centre_lon_yearly=cy_lon, centre_lat_yearly=cy_lat, trend_pp_per_decade=tr, pvalue=p_t, fdr_pass=fdr, p_welch=p_w,
                    box_names=np.array(list(out.keys())), box_series=np.array(list(out.values())))
print('saved', OUT_DIR + f'Revision_WNPSH_frequency_trend{SUFFIX}.npz')
save(fig, 'FigureR17' + SUFFIX + '.png', tight=False)
