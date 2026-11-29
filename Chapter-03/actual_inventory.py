"""Compute actual inventories and the rolling order plan.

The script follows the numerical scheme of 2_numerical_validation.py but
uses the actual initial inventories xr_set measured on each of the seven
days. Intermediate quantities (M_i, eta_i, Q_i, hat_eta_i) and L, H, G
are computed at every optimisation step. The script is silent.

Usage:
    python actual_inventory.py
"""

import numpy as np
from scipy.optimize import linprog

# --- Model parameters -------------------------------------------------------
# Spoilage rate a[i][k]: row = product, column = storage day.
a_set = [
    [0.2150, 0.2897, 0.2980, 0.2169, 0.2216, 0.2437, 0.2150],
    [0.265, 0.3397, 0.348, 0.2669, 0.2716, 0.2937, 0.265],
]

Co = [15, 12]      # purchase cost of products 1 and 2
Cs = [2, 2]        # storage cost of products 1 and 2
# Selling prices P[i][k]: row = product, column = day.
P_set = [
    [45.26, 45.26, 39.72, 39.72, 39.72, 26.29, 26.29],
    [33.35, 33.35, 27.48, 27.48, 27.48, 20.25, 20.25],
]
Pd_set = [[0] * 7, [2] * 7]  # revenue from disposing of fully spoiled product
# beta = [1.8084, 1.6617]
# alpha = [-0.0805, -0.135]
beta = [1.8084, 5.488]
alpha = [-0.0805, -0.4844]
xr_set = [
    [30.64, 0],
    [49.58, 0],
    [40.39, 7.39],
    [35.8, 14.53],
    [40.67, 27.8],
    [49.49, 21.29],
    [8.02, 6.78],
]  # actual initial inventories by day
# xr_set = [[30.64, 10], [47.69, 3], [35.69, 8], [45.82, 11],
#           [14.82, 8], [48.79, 10], [31.79, 11]]
x0_original = xr_set[0]


def round_list(input_data):
    """Recursively round numbers to four decimal places (helper).

    Lists are processed element by element; numbers are rounded and other
    values are returned unchanged.
    """
    if isinstance(input_data, list):
        return [round_list(x) for x in input_data]
    else:
        if isinstance(input_data, (int, float)):
            return round(input_data, 4)
        return input_data


# --- Model coefficients -----------------------------------------------------
def Sc_A_B_Q(a, P, Co, Pd, Cs):
    """Compute the sales share and model coefficients for all products and days.

    For each product i and day k the function computes:
        Sc    -- sales share from the logistic model;
        A     -- share of product carried over to the next day;
        B     -- transfer coefficient between products;
        gamma -- unit profit including storage and disposal.

    Returns four matrices: Sc, A, B, gamma.
    """
    Sc, A, B, γ = [], [], [], []
    for i in range(len(P)):
        Sc_i, A_i, B_i, γ_i = [], [], [], []
        for k in range(len(P[0])):
            # Sales share from the logistic model.
            Sc_ik = 1 / (1 + 10 ** (-beta[i] - alpha[i] * (P[i][k] - Co[i])))
            A_ik = (1 - a[i][k]) * (1 - Sc_ik)
            γ_ik = P[i][k] * Sc_ik + Pd[i][k] * a[i][k] * (1 - Sc_ik) - Cs[i] * A_ik
            if i == 0:
                B_ik = A_ik
            else:
                if k == 0:
                    B_ik = 0
                else:
                    B_ik = A_ik * (a[i - 1][k - 1] / (1 - a[i - 1][k - 1]))
            Sc_i.append(Sc_ik)
            A_i.append(A_ik)
            B_i.append(B_ik)
            γ_i.append(γ_ik)
        Sc.append(Sc_i)
        A.append(A_i)
        B.append(B_i)
        γ.append(γ_i)
    return Sc, A, B, γ


Sc_set, A_set, B_set, γ_set = Sc_A_B_Q(a_set, P_set, Co, Pd_set, Cs)


def Mi(i, n, A, B):
    """Coefficients linking inventory to order quantities (vector M_i(n)).

    i is the product index (one-based), n is the number of days, and A
    and B are the model coefficient matrices.
    """
    if n == 0:
        return []
    if i == 1:
        M = []
        for k in range(n):
            p = 1
            for j in range(k + 1, n):
                p *= A[0][j]
            M.append(p * B[0][k])
    else:
        prev_Mi = Mi(i, n - 1, A, B)
        prev_Mim1 = Mi(i - 1, n - 1, A, B)
        M = [
            A[i - 1][n - 1] * prev_Mi[k] + B[i - 1][n - 1] * prev_Mim1[k]
            for k in range(n - 1)
        ] + [0]
    return M


def eta_i(i, n, A, B, x0):
    """Contribution of the initial inventory x0 to product i on day n."""
    if n == 0:
        return x0[i - 1]
    prev_Ci = eta_i(i, n - 1, A, B, x0)
    if i == 1:
        eta_ik = A[0][n - 1] * prev_Ci
    else:
        prev_Cim1 = eta_i(i - 1, n - 1, A, B, x0)
        eta_ik = A[i - 1][n - 1] * prev_Ci + B[i - 1][n - 1] * prev_Cim1
    return eta_ik


def Qi(i, k, N, A, B, γ, a):
    """Row of objective-function coefficients for product i on day k.

    The row length equals the horizon N.
    """
    Li_k = []
    Mi_k = Mi(i, k - 1, A, B)
    if i == 1:
        for Mi_kj in Mi_k:
            Li_k.append(γ[i - 1][k - 1] * Mi_kj)
        Li_k.append(γ[i - 1][k - 1] - Co[i - 1])
        Li_k += [0] * (N - k)
    else:
        Mi1_k = Mi(i - 1, k - 1, A, B)
        if k == 1:
            for j in range(len(Mi_k)):
                Li_k.append(γ[i - 1][k - 1] * Mi_k[j])
        else:
            for j in range(len(Mi_k)):
                fac = a[i - 2][k - 2] / (1 - a[i - 2][k - 2])
                Li_k.append(γ[i - 1][k - 1] * Mi_k[j]
                            + γ[i - 1][k - 1] * fac * Mi1_k[j])
        Li_k += [0] * (N - k + 1)
    return Li_k


def hat_eta_i(i, k, A, B, x0, γ, a):
    """Contribution of the initial inventory to profit of product i on day k."""
    if i == 1:
        eta_ik = γ[i - 1][k - 1] * eta_i(i, k - 1, A, B, x0)
    else:
        if k == 1:
            fac = 0
        else:
            fac = a[i - 2][k - 2] / (1 - a[i - 2][k - 2])
        eta_ik = (γ_set[i - 1][k - 1] * eta_i(i, k - 1, A, B, x0)
                  + γ_set[i - 1][k - 1] * fac * eta_i(i - 1, k - 1, A, B, x0))
    return eta_ik


def total_sum_Li(m, N, A, B, γ, a):
    """Total objective-function coefficients over all products and days."""
    result = [0] * N
    for i in range(1, m + 1):
        for k in range(1, N + 1):
            current_L = Qi(i, k, N, A, B, γ, a)
            for j in range(N):
                result[j] += current_L[j]
    return result


def total_sum_eta_i(m, N, A, B, x0, γ, a):
    """Total contribution of the initial inventories to profit."""
    sum_eta_ik = 0
    for i in range(1, m + 1):
        for k in range(1, N + 1):
            sum_eta_ik += hat_eta_i(i, k, A, B, x0, γ, a)
    return sum_eta_ik


# --- Warehouse capacity constraint -----------------------------------------
g_set = [50, 30]
m, N = 2, 7


def H_G(m, N, A, B, xr, γ, a):
    """Constraint matrix H and right-hand side vector G for warehouse capacity."""
    H, G = [], []
    for i in range(1, m + 1):
        for k in range(1, N + 1):
            H.append(Mi(i, k, A, B) + [0] * (N - k))
            G.append(g_set[i - 1] - eta_i(i, k, A, B, xr))
    return H, G


def Theoretic_stage(m, N, A, B, xr, γ, a):
    """Solve the N-day linear program.

    Total profit is maximised under warehouse capacity constraints; the
    variables are the order quantities u(1..N), 0 <= u <= 90. Returns
    the optimal order vector.
    """
    # Objective-function coefficients (one-dimensional array).
    L_original = total_sum_Li(m, N, A, B, γ, a)
    # linprog minimises, so the sign of the objective is reversed.
    L_negative = [-j for j in L_original]
    # H = constraint coefficients, G = right-hand sides.
    H, G = H_G(m, N, A, B, xr, γ, a)
    # Bounds on the order quantities u(n).
    u_bounds = [(0, 90)] * N

    result = linprog(L_negative, A_ub=H, b_ub=G, bounds=u_bounds)
    optimal_U = result.x.tolist()
    return optimal_U


Multiple_stages_U = []
for k in range(N):  # k is the horizon offset: 0 is the first day
    A_ = [row[k:] for row in A_set]
    B_ = [row[k:] for row in B_set]
    Q_ = [row[k:] for row in γ_set]
    a_ = [row[k:] for row in a_set]
    xr_ = xr_set[k]

    # Theoretical ordering policy for the remaining horizon.
    optimal_U = Theoretic_stage(m, len(A_[0]), A_, B_, xr_, Q_, a_)
    # Only the first order is executed in practice.
    Multiple_stages_U.append(optimal_U[0])

    x1_T, x2_T = [], []
    for i in [1, 2]:
        for kr in range(N - k + 1):
            list_M = np.array(Mi(i, kr, A_, B_))
            list_U = np.array(optimal_U[:kr])
            list_M = list_M.reshape(1, -1)  # row
            list_U = list_U.reshape(-1, 1)  # column
            eta = eta_i(i, kr, A_, B_, xr_)
            result = np.dot(list_M, list_U) + eta
            if i == 1:
                x1_T.append(result[0][0].tolist())
            else:
                x2_T.append(result[0][0].tolist())


multi_stage_U = round_list(Multiple_stages_U)
