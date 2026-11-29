"""Profit structure by day for three plan variants (manuscript figure).

For the original, uncorrected and corrected variants, stacked bars show
the profit from fresh product and medium-fresh product, and lines show
the total profit. The layout is intended for the manuscript
(Times New Roman, 14 pt).

Output: P7.png at 300 dpi.

Usage:
    python 5_profit_plot.py
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# --- Data -------------------------------------------------------------------
x_axis_low = [1, 2, 3, 4, 5, 6, 7]
x_axis_height = [45.26, 45.26, 39.72, 39.72, 39.72, 26.29, 26.29]

# Original variant.
O_profit_r1 = [-181.722032, 166.2664726, 845.0001684, 435.9979744,
               705.3445136, 1491.870904, 900.696174]
O_profit_r2 = [0, 13.5713736, 45.0400384, 44.36850864, 47.19501312,
               609.5647674, 138.8034]
O_profit_R = [a + b for a, b in zip(O_profit_r1, O_profit_r2)]

# Uncorrected variant.
T_profit_r1 = [-141.4108, 96.2854, 740.7525, 731.2938, 731.7965,
               1894.8835, 1010.0601]
T_profit_r2 = [0.0000, -8.7749, -9.9040, -26.4637, -27.5207, 887.4814, 94.3636]
T_profit_R = [a + b for a, b in zip(T_profit_r1, T_profit_r2)]

# Corrected variant.
R_profit_r1 = [-116.3906, 327.7108, 1429.4277, 1009.9228, 618.4058,
               2022.4781, -376.2892]
R_profit_r2 = [0.0000, 36.0757, 66.3219, 138.1232, 161.4334, 339.5536, 109.7929]
R_profit_R = [a + b for a, b in zip(R_profit_r1, R_profit_r2)]

# Global font settings: Times New Roman, 14 pt.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 14,          # base font size
    "axes.labelsize": 14,     # axis label size
    "xtick.labelsize": 15,    # x tick size
    "ytick.labelsize": 15,    # y tick size
})

fig, ax1 = plt.subplots(figsize=(12, 7))

# Y-axis limits.
all_values = (
    O_profit_r1 + O_profit_r2
    + T_profit_r1 + T_profit_r2
    + R_profit_r1 + R_profit_r2
    + O_profit_R + T_profit_R + R_profit_R
)
y_min = min(all_values) * 1.1 if min(all_values) < 0 else min(all_values) * 0.9
y_max = max(all_values) * 1.1 if max(all_values) > 0 else max(all_values) * 1.1

# Colour scheme.
colors = {
    'O_fresh': '#2E8B57',
    'O_second': '#98FB98',
    'T_fresh': '#4169E1',
    'T_second': '#87CEEB',
    'R_fresh': '#8B4513',
    'R_second': '#DEB887',
}

# Bar parameters.
bar_width = 0.25
gap_width = 0.02
total_width = bar_width * 3 + gap_width * 2
bar_positions_orig = np.array(x_axis_low) - total_width / 2 + bar_width / 2
bar_positions_unmod = bar_positions_orig + bar_width + gap_width
bar_positions_mod = bar_positions_unmod + bar_width + gap_width

# Stacked bars.
bottom_o = [0] * len(x_axis_low)
ax1.bar(bar_positions_orig, O_profit_r1, width=bar_width,
        color=colors['O_fresh'], edgecolor='black', linewidth=0.5,
        label='Свеж. продукт. (исх.)')
ax1.bar(bar_positions_orig, O_profit_r2, width=bar_width,
        bottom=O_profit_r1, color=colors['O_second'], edgecolor='black',
        linewidth=0.5, label='Сред. свеж. (исх.)')

bottom_t = [0] * len(x_axis_low)
ax1.bar(bar_positions_unmod, T_profit_r1, width=bar_width,
        color=colors['T_fresh'], edgecolor='black', linewidth=0.5,
        label='Свеж. продукт. (без корр.)')
ax1.bar(bar_positions_unmod, T_profit_r2, width=bar_width,
        bottom=T_profit_r1, color=colors['T_second'], edgecolor='black',
        linewidth=0.5, label='Сред. свеж. (без корр.)')

bottom_r = [0] * len(x_axis_low)
ax1.bar(bar_positions_mod, R_profit_r1, width=bar_width,
        color=colors['R_fresh'], edgecolor='black', linewidth=0.5,
        label='Свеж. продукт. (корр.)')
ax1.bar(bar_positions_mod, R_profit_r2, width=bar_width,
        bottom=R_profit_r1, color=colors['R_second'], edgecolor='black',
        linewidth=0.5, label='Сред. свеж. (корр.)')

# Total-profit lines.
ax1.plot(bar_positions_orig, O_profit_R, color='black', marker='o',
         markersize=5, linestyle='-', linewidth=1.5,
         label='Общ. прибыль (исх.)')
ax1.plot(bar_positions_unmod, T_profit_R, color='#000080', marker='s',
         markersize=5, linestyle='--', linewidth=1.5,
         label='Общ. прибыль (без корр.)')
ax1.plot(bar_positions_mod, R_profit_R, color='#8B0000', marker='^',
         markersize=5, linestyle='-.', linewidth=1.5,
         label='Общ. прибыль (корр.)')

# Y-axis.
ax1.set_ylim(y_min, y_max)
ax1.set_ylabel(r'Прибыль, юани', rotation=0, labelpad=5, fontsize=17,
               ha='right')
ax1.yaxis.set_label_coords(0.095, 1.08)

# Bottom x-axis.
ax1.set_xlabel('Дни', horizontalalignment='right', labelpad=5, fontsize=17)
ax1.set_xlim(0.5, 7.5)
ax1.set_xticks(x_axis_low)
ax1.xaxis.set_label_coords(1.0, -0.08)

# Top x-axis: price for the corresponding day.
ax2 = ax1.twiny()
ax2.set_xlim(ax1.get_xlim())
ax2.set_xticks(x_axis_low)
ax2.set_xticklabels([f'{val:.2f}' for val in x_axis_height])
ax2.set_xlabel(r'Цена, юани/кг', horizontalalignment='right',
               labelpad=5, fontsize=17)
ax2.xaxis.set_label_coords(1.0, 1.10)

# Ticks.
ax1.tick_params(axis='both', which='major', direction='in', length=6)
ax2.tick_params(axis='x', which='major', direction='in', length=6)

# Zero line and grid.
ax1.axhline(y=0, color='gray', linestyle='-', linewidth=0.5, alpha=0.7)
ax1.grid(True, axis='y', linestyle='--', alpha=0.3, linewidth=0.5)

# Legend.
legend_elements = [
    Patch(facecolor=colors['O_fresh'], edgecolor='black', label='1'),
    Patch(facecolor=colors['O_second'], edgecolor='black', label='2'),
    Patch(facecolor=colors['T_fresh'], edgecolor='black', label='3'),
    Patch(facecolor=colors['T_second'], edgecolor='black', label='4'),
    Patch(facecolor=colors['R_fresh'], edgecolor='black', label='5'),
    Patch(facecolor=colors['R_second'], edgecolor='black', label='6'),
    plt.Line2D([0], [0], color='black', marker='o', linestyle='-',
               linewidth=1.5, markersize=5, label='7'),
    plt.Line2D([0], [0], color='#000080', marker='s', linestyle='--',
               linewidth=1.5, markersize=5, label='8'),
    plt.Line2D([0], [0], color='#8B0000', marker='^', linestyle='-.',
               linewidth=1.5, markersize=5, label='9'),
]

legend = ax1.legend(
    handles=legend_elements,
    loc='upper center',
    bbox_to_anchor=(0.5, -0.25),
    ncol=3,
    fontsize=12,
    frameon=True,
    fancybox=True,
    framealpha=0.9,
)
legend.get_frame().set_edgecolor('black')
legend.get_frame().set_linewidth(0.5)

fig.subplots_adjust(bottom=0.4, top=0.9)
plt.tight_layout(rect=[0, 0.15, 1, 1])

plt.savefig('P7.png', dpi=300, bbox_inches='tight')
plt.show()
