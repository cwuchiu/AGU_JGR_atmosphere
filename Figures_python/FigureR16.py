# -*- coding: utf-8 -*-
# Figure R16 of the response letter
# copied from AGU-response-final-261213/figures_python/figures/FigureR16.py; picture: ../Figures/FigureR16.png
"""
Figure R16: silhouette score and inertia for 2-8 clusters of the WNPSH (northern edge latitude, ridge latitude, WNPSHI)
Input: data/A1_WNPSH_types.npz
"""

import os

import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt


# ==================== settings and functions (copied from the shared modules) ====================


DATA = '/Dellwork4/cwuchiu/AGU-response-final-261213/data/'                 # input files of the figures
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Figures') + '/'   # pictures
TITLE_SIZE, LABEL_SIZE, TICK_SIZE, LEGEND_SIZE = 20, 18, 16, 15


def style_axis(ax, title=None, xlabel=None, ylabel=None, legend=None, grid=True):
    """fonts and grid"""
    if title is not None:
        ax.set_title(title, fontsize=TITLE_SIZE, fontweight='bold')
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=LABEL_SIZE)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
    if grid:
        ax.grid(True, linestyle='--', alpha=0.7)
    ax.tick_params(axis='both', labelsize=TICK_SIZE)
    if legend is not None:
        ax.legend(fontsize=LEGEND_SIZE, loc=legend)


def save(fig, name, dpi=600, tight=True, **kw):
    if tight:
        fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(FIG + name, dpi=dpi, **({'bbox_inches': 'tight'} | kw))
    plt.close(fig)
    print('saved', FIG + name, flush=True)


# ==================== figure ====================


Z = np.load(DATA + 'A1_WNPSH_types.npz')
fig, ax = plt.subplots(figsize=(10, 6))
ax2 = ax.twinx()
l1, = ax.plot(Z['KN'], Z['SIL'], 'o-', color='navy', linewidth=2, markersize=8, label='Silhouette score')
l2, = ax2.plot(Z['KN'], Z['INE'] / 1e4, 's--', color='darkgreen', linewidth=2, markersize=8, label='Elbow method')
l3 = ax.axvline(4, color='crimson', linestyle='--', linewidth=2, label='k = 4')
style_axis(ax, 'Number of clusters', 'Number of clusters k', 'Silhouette score')
style_axis(ax2, ylabel='Inertia (×10$^4$)', grid=False)
for a, color in ((ax, 'navy'), (ax2, 'darkgreen')):
    a.yaxis.label.set_color(color)
    a.tick_params(axis='y', colors=color)
ax.legend(handles=[l1, l2, l3], fontsize=15, loc='upper right')
save(fig, 'FigureR16.png', dpi=300)
