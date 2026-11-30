import numpy as np
from scipy.optimize import linprog

Co = 15                  # order cost
Cs = 0.55                # storage cost per unit
Pd = 8                   # disposal revenue
g = 150                  # warehouse capacity
u_max = 90               # max daily order
beta = 0.7962304410140657  # price sensitivity

a = [0.213980029, 0.260270829, 0.130190489, 0.156715248, 0.270833333,
     0.104821803, 0.21773555, 0.201612903, 0.151291513]  # daily spoilage rate
N = len(a)               # planning horizon

p0 = 46.6                # base price

scenario_params = {      # scenario-specific parameters
    0: {},
    1: {'gamma': 0.3},
    2: {'L': 3, 'delta': 0.2},
    3: {'omega': 0.15}
}
scenario_names = ['Static', 'Gradual decline', 'Liquidation', 'Weekend promo']

def generate_prices(scenario, N, p0, params):
    prices = []
    for k in range(1, N+1):
        if scenario == 0:
            p = p0
        elif scenario == 1:
            gamma = params['gamma']
            p = p0 * (1 - gamma * (k-1)/(N-1))
        elif scenario == 2:
            L = params['L']
            delta = params['delta']
            if k >= N - L + 1:
                p = p0 * (1 - delta)
            else:
                p = p0
        elif scenario == 3:
            omega = params['omega']
            if k % 7 == 6 or k % 7 == 0:
                p = p0 * (1 - omega)
            else:
                p = p0
        prices.append(p)
    return prices

def compute_Sc_A_B(P_set, a_list):
    Sc_set = []
    A = []
    for i in range(len(P_set)):
        Sc = (Co / P_set[i]) ** beta
        Sc_set.append(Sc)
        A.append((1 - a_list[i]) * (1 - Sc))
    B = [1] * len(P_set)
    return Sc_set, A, B

def M(k, A, B):
    terms = []
    for i in range(k):
        if i < k - 1:
            factors = A[i+1:k]
            prod = 1.0
            for num in factors:
                prod *= num
            terms.append(prod * B[i])
        else:
            terms.append(B[k-1])
    return terms

def mu_fun(k, A, xr):
    prod = 1.0
    for i in range(k):
        prod *= A[i]
    return prod * xr

def gamma(k, P_set, Sc_set, a_list):
    return P_set[k-1] * Sc_set[k-1] + Pd * a_list[k-1] * (1 - Sc_set[k-1]) - Cs

def Q_matrix(k, P_set, Sc_set, A, B, a_list):
    Q = []
    M_vals = M(k-1, A, B)
    for m in M_vals:
        Q.append(gamma(k-1, P_set, Sc_set, a_list) * m)
    Q.append(-Co)
    return Q

def L_fun(N, P_set, Sc_set, A, B, a_list):
    Q_k = []
    for k in range(1, N+1):
        R_k = Q_matrix(k, P_set, Sc_set, A, B, a_list)
        R_k += [0] * (N - len(R_k))
        Q_k.append(R_k)
    Q_total = np.sum(Q_k, axis=0)
    return Q_total.tolist()

def H_G_matrix(N, A, B, xr):
    H = []
    G = []
    for k in range(1, N+1):
        row = M(k, A, B)
        row += [0] * (N - len(row))
        H.append(row)
        G.append(g - mu_fun(k, A, xr))
    return H, G

def optimize_at_stage(P_set, a_list, xr):
    n = len(P_set)
    Sc_set, A, B = compute_Sc_A_B(P_set, a_list)
    L = L_fun(n, P_set, Sc_set, A, B, a_list)
    L_neg = [-x for x in L]
    H, G = H_G_matrix(n, A, B, xr)
    bounds = [(0, u_max)] * n
    result = linprog(L_neg, A_ub=H, b_ub=G, bounds=bounds)
    if result.success:
        return result.x.tolist()
    else:
        raise Exception("Optimization failed")

np.random.seed(42)
results = {}

for scen in range(4):
    print(f"\n===== Scenario {scen}: {scenario_names[scen]} =====")
    full_prices = generate_prices(scen, N, p0, scenario_params[scen])

    x_r = 33.5
    x_history = [x_r]
    D_history = []
    profit_history = []
    u_history = []

    for j in range(N):
        p_future = full_prices[j:]
        a_future = a[j:]

        U_opt = optimize_at_stage(p_future, a_future, x_r)
        u_next = U_opt[0]
        u_history.append(u_next)

        s_c = (Co / full_prices[j]) ** beta
        theoretical_demand = s_c * x_r

        D_real = np.random.normal(theoretical_demand, 0.1 * theoretical_demand)
        D_real = max(0, min(x_r, D_real))

        x_new = (1 - a[j]) * (x_r - D_real) + u_next
        x_history.append(x_new)

        profit = full_prices[j] * D_real + Pd * a[j] * (x_r - D_real) - Cs * x_r - Co * u_next
        profit_history.append(profit)

        D_history.append(D_real)
        x_r = x_new

        print(f"Day {j+1}: price={full_prices[j]:.2f}, theoretical sales={theoretical_demand:.2f}, "
              f"actual sales={D_real:.2f}, order={u_next:.2f}, new stock={x_r:.2f}, profit={profit:.2f}")

    total_profit = sum(profit_history)
    total_waste = sum(a[j] * (x_history[j] - D_history[j]) for j in range(N))
    theoretical_demand_total = sum((Co / full_prices[j]) ** beta * x_history[j] for j in range(N))
    service_level = (sum(D_history) / theoretical_demand_total * 100) if theoretical_demand_total > 0 else 0
    profit_std = np.std(profit_history)
    ending_inventory = x_history[-1]

    results[scen] = {
        'Total profit': total_profit,
        'Total waste': total_waste,
        'Service level': service_level,
        'Profit volatility': profit_std,
        'Ending inventory': ending_inventory
    }

    print(f"Daily optimal orders: {[round(u,2) for u in u_history]}")

print("\n===== Scenario performance metrics =====")
for scen in range(4):
    print(f"\n{scenario_names[scen]}:")
    for key, val in results[scen].items():
        print(f"  {key}: {val:.2f}")
