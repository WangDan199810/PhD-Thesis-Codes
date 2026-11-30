import numpy as np
from sympy import *

Cs = 0.55                # storage cost per unit
Pd = 8                   # disposal revenue
x_0 = 102.62             # initial inventory (30.09)
N = 9                    # planning horizon (days)
g = 150                  # warehouse capacity
b = 0.7962304410140657   # sales-share coefficient (9-day fit)
P_set = [46.6, 46.6, 46.6, 46.6, 21.54, 45.9, 45.9, 45.9, 44.9]  # prices by day
Co = 15                  # order cost

STOCK = [102.62, 98.57, 92.23, 113.47, 133.81, 105.00, 118.32, 89.52, 99.50]  # observed inventory
SOLD = [53.55, 55.00, 19.26, 49.66, 85.81, 28.68, 67.80, 27.52, 45.30]         # observed sales
SPOIL = [10.50, 11.34, 9.50, 10.00, 13.00, 8.00, 11.00, 12.50, 8.20]           # observed spoilage
a_set = [s / (x - d) for s, x, d in zip(SPOIL, STOCK, SOLD)]                   # daily spoilage rate

u1, u2, u3, u4, u5, u6, u7, u8, u9 = symbols('u1 u2 u3 u4 u5 u6 u7 u8 u9')
U = [[u1], [u2], [u3], [u4], [u5], [u6], [u7], [u8], [u9]]

Sc_set, A = [], []
for k, P_k in enumerate(P_set):
    Sc_k = (Co / P_k) ** b
    Sc_set.append(Sc_k)
    A.append((1 - a_set[k]) * (1 - Sc_k))

B = [1] * N

def M_matrix(n):
    M = []
    for i in range(n):
        Con_A = 1
        for j in range(n - 1, i, -1):
            Con_A = Con_A * A[j]
        M.append(Con_A * B[i])
    return M

def mu_fun(n):
    Con_A = 1
    for i in range(n - 1, -1, -1):
        Con_A = Con_A * A[i]
    return Con_A * x_0

def γ(n):
    return P_set[n - 1] * Sc_set[n - 1] + Pd * a_set[n - 1] * (1 - Sc_set[n - 1]) - Cs

def Q_matrix(n):
    Q = []
    for M_elements in M_matrix(n - 1):
        Q.append(γ(n) * M_elements)
    Q.append(-Co)
    return Q

def mu_star_fun(n):
    return γ(n) * mu_fun(n - 1)

def L_fun(N):
    R_set = []
    for k in range(1, N + 1):
        R_k = Q_matrix(k)
        for j in range(N - len(R_k)):
            R_k.append(0)
        R_set.append(R_k)
    L = Matrix.zeros(1, N)
    for i in R_set:
        L = L + Matrix([i])
    return L.tolist()[0]

def H_G_matrix(N):
    H, G = [], []
    for n in range(1, N + 1):
        Q_n = M_matrix(n)
        for j in range(N - len(Q_n)):
            Q_n.append(0)
        H.append(Q_n)
        G.append([g - mu_fun(n)])
    return H, G

def x(n):
    if n == 0:
        return x_0
    x_n = x_0
    for i in range(n):
        x_n = A[i] * x_n + B[i] * U[i][0]
    return x_n

def r(n):
    r = P_set[n - 1] * Sc_set[n - 1] * x(n - 1) + Pd * a_set[n - 1] * (1 - Sc_set[n - 1]) * x(n - 1) - Cs * x(n - 1) - Co * U[n - 1][0]
    return r

def sum_r(N):
    s = 0
    for n in range(1, N + 1):
        s = s + r(n)
    return s

print(f'a(k) = {[round(v, 6) for v in a_set]}')
print(f'Sc(k) = {[round(v, 6) for v in Sc_set]}')
print(f'A(k) = {[round(v, 6) for v in A]}')

print(f'Objective coefficients = {L_fun(N)}')
H, G = H_G_matrix(N)
print(f'Constraint coefficients = {H}')
G_list = [g_k[0] for g_k in G]
print(f'Constraint RHS = {G_list}')

from scipy.optimize import linprog
L = L_fun(N)
L_ = [-j for j in L]
u_bounds = (0, 90)
result = linprog(L_, A_ub=H, b_ub=G_list, bounds=[u_bounds] * N)
optimal_U = result.x.tolist()
print('Optimal solution:', result.x.tolist())
print('Optimal objective value:', -result.fun)

U_Transpose = Matrix([optimal_U]).T.tolist()
r_set = []
for n in range(1, N + 1):
    r_n = Matrix([Q_matrix(n)]) * Matrix(U_Transpose[:n]) + Matrix([mu_star_fun(n)])
    r_set.append(r_n.tolist()[0][0])
print(f'Daily profit = {r_set}')
print(f'Total profit = {sum(r_set)}')

x_k = x_0
for i in range(len(optimal_U)):
    x_k = A[i] * x_k + B[i] * optimal_U[i]
    print(f'Day {i + 1}: order u_{i + 1} = {optimal_U[i]:.6g}, initial inventory x_{i + 2} = {x_k:.6g}')
