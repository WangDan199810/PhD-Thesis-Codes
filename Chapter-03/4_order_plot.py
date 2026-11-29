"""Order and sales dynamics by day (manuscript figure).

Four curves are drawn:
    1 -- order quantity u(k);
    2 -- available sales volume u(k) + x1(k);
    3 -- transfer volume T(k+1);
    4 -- available sales volume including transfer x2(k) + T1(k).

The top axis shows the price for the corresponding day. The layout is
intended for the manuscript (Times New Roman).

Usage:
    python 4_order_plot.py
"""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

x_axis_low = [1, 2, 3, 4, 5, 6, 7]
x_axis_height = [45.26, 34.65, 39.72, 28.08, 43.14, 32.3, 26.29]

# --- Input data -------------------------------------------------------------
U = [40, 40, 50, 50, 50, 70, 70]
X1 = [30.64, 46.58, 47.97, 39.20, 44.70, 43.49, 12.02]
U_X1 = [a + b for a, b in zip(U, X1)]

T = [0, 12.76, 19.56, 16.64, 12.38, 12.38, 3.87]
X2 = [0, 0, 8, 16.53, 22.36, 23.29, 3.78]
T_X2 = [a + b for a, b in zip(T, X2)]

# --- Corrected optimal data (unused) ---------------------------------------
# U = [48.07, 24.37, 77.72, 70.08, 65.85, 90.0, 90.0]
# X1 = [30.64, 49.58, 40.39, 35.80, 40.67, 49.49, 8.02]
# U_X1 = [a + b for a, b in zip(U, X1)]
#
# T = [0, 13.6, 16.47, 15.22, 11.27, 14.09, 2.58]
# X2 = [0.00, 0.00, 7.39, 14.53, 27.80, 21.29, 6.78]
# T_X2 = [a + b for a, b in zip(T, X2)]

# Global font and size settings (14 pt).
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 14,
    "axes.labelsize": 14,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
})

fig, ax1 = plt.subplots(figsize=(12, 6))

# Y-axis limits.
all_p = U_X1 + T_X2
y_min = 0
y_max = max(all_p) + 1

# Four curves without labels; labels are set in the legend.
ax1.plot(x_axis_low, U, marker='o', markersize=8, color='black',
         markerfacecolor='none', markeredgecolor='black',
         markeredgewidth=1.5, linewidth=1.5, linestyle='--')
ax1.plot(x_axis_low, U_X1, marker='o', markersize=8, color='black',
         markerfacecolor='black', markeredgecolor='black',
         markeredgewidth=1.5, linewidth=1.5, linestyle='-')
ax1.plot(x_axis_low, T, marker='s', markersize=8, color='gray',
         markerfacecolor='none', markeredgecolor='gray',
         markeredgewidth=1.5, linewidth=1.5, linestyle='--')
ax1.plot(x_axis_low, T_X2, marker='s', markersize=8, color='gray',
         markerfacecolor='gray', markeredgecolor='gray',
         markeredgewidth=1.5, linewidth=1.5, linestyle='-')

# Legend in the upper right corner (1, 2, 3, 4).
legend_elements = [
    Line2D([0], [0], marker='o', color='black', markerfacecolor='none',
           markeredgecolor='black', markersize=6, linestyle='--', label='1'),
    Line2D([0], [0], marker='o', color='black', markerfacecolor='black',
           markeredgecolor='black', markersize=6, linestyle='-', label='2 '),
    Line2D([0], [0], marker='s', color='gray', markerfacecolor='none',
           markeredgecolor='gray', markersize=6, linestyle='--', label='3'),
    Line2D([0], [0], marker='s', color='gray', markerfacecolor='gray',
           markeredgecolor='gray', markersize=6, linestyle='-', label='4'),
]
ax1.legend(handles=legend_elements, loc='upper right', fontsize=12,
           frameon=True, fancybox=False, edgecolor='black', framealpha=0.9)

# Axis settings.
ax1.set_ylim(y_min, y_max)
ax1.set_ylabel(r'Количество, кг', rotation=0, labelpad=15, fontsize=17)
ax1.yaxis.set_label_coords(0.04, 1.08)

ax1.set_xlabel('Дни', horizontalalignment='right', labelpad=5, fontsize=17)
ax1.set_xlim(0.5, 7.5)
ax1.set_xticks(x_axis_low)
ax1.xaxis.set_label_coords(1.0, -0.08)

# Top axis: price for the corresponding day.
ax2 = ax1.twiny()
ax2.set_xlim(ax1.get_xlim())
ax2.set_xticks(x_axis_low)
ax2.set_xticklabels([f'{val:.2f}' for val in x_axis_height])
ax2.set_xlabel(r'Цена, юани/кг', horizontalalignment='right',
               labelpad=5, fontsize=17)
ax2.xaxis.set_label_coords(1.0, 1.08)

ax1.tick_params(axis='both', which='major', direction='in', length=6)
ax2.tick_params(axis='x', which='major', direction='in', length=6)

ax1.grid(True, linestyle='--', alpha=0.4, linewidth=0.7)

# Space for a caption below the figure.
# fig.subplots_adjust(bottom=0.22)
#
# fig.text(
#     0.5, 0.01,
#     'Рис. 6. Динамика заказа и продаж: 1 – u(k) (объем заказа); '
#     '2 – u(k)+x₁(k) (доступный объем продаж);\n'
#     '3 – T₁(k+1) (объем передачи); '
#     '4 – x₂(k)+T₁(k) (доступный объем продаж с учетом передачи)',
#     ha='center', va='bottom', fontsize=8, linespacing=1.5,
# )
#
# plt.savefig('P6.png', dpi=300, bbox_inches='tight')
plt.show()
