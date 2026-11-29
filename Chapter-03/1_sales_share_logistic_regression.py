"""Fit the sales share with a base-10 logistic curve.

The sales share S is modelled as

    S(x) = 1 / (1 + 10 ** (-beta - alpha * x)),

where x is the difference between the selling price and the cost,
CNY/kg. The parameters alpha and beta are estimated by linear regression
on log10(S / (1 - S)). Two data sets are fitted and plotted.

Output: P4.png at 300 dpi.

Usage:
    python 1_sales_share_logistic_regression.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats


def fit_logistic_regression_base10(X, Y):
    """Estimate the base-10 logistic model on the sample (X, Y).

    The sales share is clipped to (epsilon, 1 - epsilon) to avoid taking
    the logarithm of zero. The model is then fitted by linear regression
    on the logits. Returns a dict with keys alpha, beta, rmse and r2.
    """
    X = np.asarray(X)
    Y = np.asarray(Y)
    epsilon = 1e-10
    y_safe = np.clip(Y, epsilon, 1 - epsilon)
    z = np.log10(y_safe / (1 - y_safe))
    slope, intercept, r_value, p_value, std_err = stats.linregress(X, z)
    alpha, beta = slope, intercept

    y_pred = 1 / (1 + 10 ** (-beta - alpha * X))
    rmse = np.sqrt(np.mean((Y - y_pred) ** 2))
    ss_res = np.sum((Y - y_pred) ** 2)
    ss_tot = np.sum((Y - np.mean(Y)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else np.nan
    return {'alpha': alpha, 'beta': beta, 'rmse': rmse, 'r2': r2}


def plot_combined_logistic_fit(X1, Y1, result1, X2, Y2, result2):
    """Plot the observations and the two fitted curves.

    The layout is intended for the manuscript: Times New Roman, 14 pt.
    The figure is saved to P4.png at 300 dpi.
    """
    alpha1, beta1 = result1['alpha'], result1['beta']
    alpha2, beta2 = result2['alpha'], result2['beta']

    x_plot = np.linspace(0, 40, 300)

    y1_plot = 1 / (1 + 10 ** (-beta1 - alpha1 * x_plot))
    y2_plot = 1 / (1 + 10 ** (-beta2 - alpha2 * x_plot))

    # Global font settings (Times New Roman, 14 pt).
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 14,          # base font size
        "axes.labelsize": 14,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
    })

    plt.figure(figsize=(8, 4))

    # Fitted curves and observations.
    plt.plot(x_plot, y1_plot, 'k-', label='1', linewidth=2)
    plt.scatter(X1, Y1, color='black', s=30, zorder=5, label='2',
                facecolors='black')
    plt.plot(x_plot, y2_plot, 'gray', linestyle='--', label='3', linewidth=2)
    plt.scatter(X2, Y2, color='white', s=30, zorder=5, label='4',
                facecolors='none', edgecolors='gray', linewidth=1.5)

    plt.tick_params(axis='both', direction='in', length=6)

    # Axis labels.
    plt.xlabel(r'Разность: цена $-$ себестоимость, юани/кг',
               horizontalalignment='right', labelpad=5, fontsize=14)
    plt.ylabel(r'Продажи, %', rotation=0, labelpad=5, fontsize=14)

    # Axis label positions.
    plt.gca().yaxis.set_label_coords(0.03, 1.08)
    plt.gca().xaxis.set_label_coords(1.0, -0.08)

    # Tick label size.
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    # Grid and legend.
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(fontsize=12, loc='upper right')

    plt.ylim(-0.05, 1.05)
    plt.xlim(left=0)

    plt.tight_layout()
    plt.savefig('P4.png', dpi=300)
    plt.show()


# Input data: x is the price minus cost, y is the sales share.
X1_set = np.array([30.26, 30.26, 24.72, 24.72, 24.72, 11.29, 11.29])
Y1_set = np.array([0.16, 0.22, 0.43, 0.36, 0.41, 0.86, 0.91])

X2_set = np.array([21.35, 21.35, 15.48, 15.48, 15.48, 8.25, 8.25])
Y2_set = np.array([0, 0.05, 0.08, 0.08, 0.08, 0.85, 0.9])

# Fit both data sets.
result_1 = fit_logistic_regression_base10(X1_set, Y1_set)
result_2 = fit_logistic_regression_base10(X2_set, Y2_set)

# Plot the fitted curves.
plot_combined_logistic_fit(X1_set, Y1_set, result_1, X2_set, Y2_set, result_2)
