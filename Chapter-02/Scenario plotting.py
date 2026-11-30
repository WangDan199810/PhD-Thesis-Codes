import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False

days = np.arange(1, 10)                  # days 1..9

scenarios = ['Статическое', 'Постепенное', 'Ликвидация', 'Выходные']  # four pricing scenarios
scenario_labels = ['Стат.', 'Пост.', 'Ликв.', 'Вых.']
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

prices = {                               # price paths by scenario
    'Статическое': [46.6] * 9,
    'Постепенное': [46.6, 44.85, 43.11, 41.36, 39.61, 37.86, 36.12, 34.37, 32.62],
    'Ликвидация': [46.6, 46.6, 46.6, 46.6, 46.6, 46.6, 37.28, 37.28, 37.28],
    'Выходные': [46.6, 46.6, 46.6, 46.6, 46.6, 39.61, 39.61, 46.6, 46.6]
}

theoretical_sales = {
    'Статическое': [13.59, 42.63, 55.42, 59.56, 57.73, 61.23, 61.35, 57.76, 59.39],
    'Постепенное': [13.59, 43.93, 59.00, 67.96, 68.59, 75.55, 80.31, 79.34, 83.85],
    'Ликвидация': [13.59, 43.24, 57.34, 57.86, 61.28, 60.71, 76.41, 74.23, 72.34],
    'Выходные': [13.59, 42.68, 56.04, 61.41, 62.09, 65.36, 69.27, 63.15, 59.15]
}

actual_sales = {
    'Статическое': [14.26, 42.04, 59.01, 68.63, 56.38, 59.80, 71.04, 62.19, 56.61],
    'Постепенное': [14.32, 41.89, 56.25, 69.60, 55.47, 62.52, 75.80, 71.31, 86.48],
    'Ликвидация': [12.35, 37.13, 65.75, 56.56, 61.69, 52.06, 72.25, 75.06, 64.01],
    'Выходные': [14.10, 40.12, 54.40, 57.71, 73.59, 65.27, 61.94, 68.35, 51.93]
}

replenishment = {
    'Статическое': [90.0, 90.0, 79.33, 76.37, 88.3, 69.65, 79.65, 82.4, 0.0],
    'Постепенное': [90.0, 90.0, 82.38, 78.8, 90.0, 76.27, 86.36, 90.0, 0.0],
    'Ликвидация': [90.0, 90.0, 76.88, 78.47, 84.5, 70.34, 86.37, 86.91, 0.0],
    'Выходные': [90.0, 90.0, 78.55, 74.09, 83.63, 81.74, 86.79, 76.09, 0.0]
}

new_inventory = {
    'Статическое': [105.12, 136.66, 146.88, 142.35, 150.99, 151.28, 142.42, 146.46, 76.26],
    'Постепенное': [105.07, 136.74, 152.39, 148.61, 157.92, 161.67, 153.53, 155.65, 58.70],
    'Ликвидация': [106.62, 141.40, 142.69, 151.10, 149.70, 157.74, 153.25, 149.34, 72.42],
    'Выходные': [105.25, 138.18, 151.42, 153.12, 141.61, 150.08, 155.73, 145.85, 79.72]
}

start_inventory = {}
for s in scenarios:
    inv = [33.5] + new_inventory[s][:-1]
    start_inventory[s] = inv

daily_profit = {
    'Статическое': [-670.98, 682.63, 1565.59, 2070.15, 1410.63, 1735.11, 2172.22, 1712.98, 2666.02],
    'Постепенное': [-668.18, 602.70, 1197.69, 1716.59, 967.20, 1216.31, 1502.65, 1148.84, 2819.22],
    'Ликвидация': [-756.64, 466.40, 1911.64, 1488.09, 1717.83, 1370.38, 1459.93, 1536.26, 2407.50],
    'Выходные': [-678.35, 597.27, 1368.13, 1612.17, 2263.13, 1345.50, 1222.74, 2099.00, 2453.23]
}

summary = {
    'Статическое': {'Приб.': 13344.36, 'Общ. пот.': 122.99, 'Ур. обсл.': 104.54, 'Вол. приб.': 920.63, 'Кон. зап.': 76.26},
    'Постепенное': {'Приб.': 10503.01, 'Общ. пот.': 124.97, 'Ур. обсл.': 93.28, 'Вол. приб.': 873.97, 'Кон. зап.': 58.70},
    'Ликвидация': {'Приб.': 11601.39, 'Общ. пот.': 127.70, 'Ур. обсл.': 96.10, 'Вол. приб.': 870.54, 'Кон. зап.': 72.42},
    'Выходные': {'Приб.': 12282.81, 'Общ. пот.': 127.26, 'Ур. обсл.': 98.92, 'Вол. приб.': 905.30, 'Кон. зап.': 79.72}
}

def plot_price_comparison():
    plt.figure(figsize=(10,6))
    for s in scenarios:
        plt.plot(days, prices[s], marker='o', label=s, color=colors[scenarios.index(s)])
    plt.xlabel('День')
    plt.ylabel('Цена')
    plt.title('Ежедневное изменение цен при четырех стратегиях ценообразования')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('price_comparison.png', dpi=300)
    plt.show()

def plot_replenishment():
    plt.figure(figsize=(10,6))
    width = 0.2
    x = np.arange(len(days))
    for i, s in enumerate(scenarios):
        plt.bar(x + i*width, replenishment[s], width, label=s, color=colors[i])
    plt.xlabel('День')
    plt.ylabel('Объем пополнения')
    plt.title('Ежедневный оптимальный объем пополнения при четырех стратегиях')
    plt.xticks(x + width*1.5, days)
    plt.legend()
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('replenishment_comparison.png', dpi=300)
    plt.show()

def plot_inventory():
    plt.figure(figsize=(10,6))
    for s in scenarios:
        plt.plot(days, start_inventory[s], marker='s', label=s, color=colors[scenarios.index(s)])
    plt.xlabel('День')
    plt.ylabel('Начальный запас')
    plt.title('Фактический запас на начало дня при четырех стратегиях')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('inventory_dynamics.png', dpi=300)
    plt.show()

def plot_daily_profit():
    plt.figure(figsize=(10,6))
    for s in scenarios:
        plt.plot(days, daily_profit[s], marker='^', label=s, color=colors[scenarios.index(s)])
    plt.xlabel('День')
    plt.ylabel('Прибыль')
    plt.title('Ежедневное изменение прибыли при четырех стратегиях')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('daily_profit.png', dpi=300)
    plt.show()

def plot_sales_comparison():
    fig, axes = plt.subplots(2,2, figsize=(12,10))
    axes = axes.flatten()
    for idx, s in enumerate(scenarios):
        ax = axes[idx]
        ax.plot(days, theoretical_sales[s], marker='o', label='Теоретические продажи', color='blue')
        ax.plot(days, actual_sales[s], marker='s', label='Фактические продажи', color='red')
        ax.set_xlabel('День')
        ax.set_ylabel('Объем продаж')
        ax.set_title(f'{s}: Теоретические и фактические продажи')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('sales_comparison.png', dpi=300)
    plt.show()

def plot_summary_radar():
    categories = ['Приб.', 'Общ. пот.', 'Ур. обсл.', 'Вол. приб.', 'Кон. зап.']
    data = np.array([[summary[s][cat] for cat in categories] for s in scenarios])
    data_norm = data.copy()
    for j in range(data.shape[1]):
        col = data[:, j]
        if j in [0, 2]:
            data_norm[:, j] = col / col.max()
        else:
            inv_col = 1 / (col + 1e-6)
            data_norm[:, j] = inv_col / inv_col.max()

    angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8,8), subplot_kw=dict(polar=True))
    for i, s in enumerate(scenarios):
        values = data_norm[i].tolist()
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=2, label=s, color=colors[i])
        ax.fill(angles, values, alpha=0.1, color=colors[i])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 1)
    ax.set_title('Радарная диаграмма показателей эффективности (нормализованная)')
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    plt.tight_layout()
    plt.savefig('summary_radar.png', dpi=300)
    plt.show()

def plot_summary_bars():
    metrics = ['Приб.', 'Общ. пот.', 'Ур. обсл.', 'Вол. приб.', 'Кон. зап.']
    fig, axes = plt.subplots(2,3, figsize=(15,10))
    axes = axes.flatten()
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        values = [summary[s][metric] for s in scenarios]
        bars = ax.bar(scenarios, values, color=colors)
        ax.set_ylabel(metric)
        ax.set_title(f'Сравнение: {metric}')
        ax.grid(True, axis='y', linestyle='--', alpha=0.7)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{val:.2f}', ha='center', va='bottom', fontsize=9)
    axes[-1].axis('off')
    plt.tight_layout()
    plt.savefig('summary_bars.png', dpi=300)
    plt.show()

if __name__ == "__main__":
    plot_price_comparison()
    plot_replenishment()
    plot_inventory()
    plot_daily_profit()
    plot_sales_comparison()
    plot_summary_radar()
    plot_summary_bars()
