# -*- coding: utf-8 -*-
"""Две аппроксимирующие кривые (бета = 0.851 и 0.796) в стиле исходного графика."""

import numpy as np
from scipy.optimize import curve_fit
import matplotlib
# matplotlib.use('Agg')          # раскомментируйте, если нужно сохранить без окна
import matplotlib.pyplot as plt

# Таблица 2.1 (30.09 - 08.10)
x_data = np.array([46.6, 46.6, 46.6, 46.6, 21.54, 45.9, 45.9, 45.9, 44.9])
y_data = np.array([0.521828104, 0.557979101, 0.208825762, 0.437648718, 0.641282415,
                   0.273142857, 0.573022312, 0.307417337, 0.455276382])


def model(x, b):
    return (15.0 / x) ** b


# 7 дней: 01.10-07.10 (индексы 1..7);  9 дней: все точки
popt7, _ = curve_fit(model, x_data[1:8], y_data[1:8])
popt9, _ = curve_fit(model, x_data, y_data)
print(f'beta (7 дней) = {popt7[0]:.6f}')   # 0.851423
print(f'beta (9 дней) = {popt9[0]:.6f}')   # 0.796230

x_fit = np.linspace(min(x_data), max(x_data), 200)

plt.figure(figsize=(10, 6))
plt.scatter(x_data, y_data, label='Фактические статистические значения', zorder=3)
plt.plot(x_fit, model(x_fit, popt7[0]), color='red',
         label=r'Аппроксимация, $\beta=0{,}851$ (7 дней)')
plt.plot(x_fit, model(x_fit, popt9[0]), '--', color='blue',
         label=r'Аппроксимация, $\beta=0{,}796$ (9 дней)')

plt.tick_params(axis='both', direction='in', length=6)
plt.xlabel(r'Цена, юани/кг', horizontalalignment='right', labelpad=5)
plt.gca().xaxis.set_label_coords(1.0, -0.05)
plt.ylabel(r'Продажи, %', rotation=0, labelpad=5)
plt.gca().yaxis.set_label_coords(0.03, 1.05)

plt.legend()
plt.savefig('p4_beta.png', dpi=220)
plt.show()