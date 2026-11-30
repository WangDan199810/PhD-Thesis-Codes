from sympy import *
from scipy.optimize import linprog

Cs = 0.55                # storage cost per unit
Pd = 8                   # disposal revenue
a = [0.213980029,0.260270829 ,0.130190489 ,0.156715248 ,0.270833333 ,0.104821803,0.21773555 ,0.201612903,0.151291513]  # daily spoilage rate
g = 150                  # warehouse capacity
b = 0.7962304410140657   # sales-share coefficient
Price_set = [46.6,46.6, 46.6, 46.6, 21.54, 45.9, 45.9, 45.9,44.9]  # prices by day
Co = 15                  # order cost
xr_set = [33.5, 36.5, 63.9, 49.24, 31.43, 65.75, 52.95, 73.38, 47.35]  # actual initial inventory

def Sc_A_B(P_set):
    Sc_set, A = [], []
    for j in range(len(P_set)):
        Sc_k = (Co/P_set[j])**b
        Sc_set.append( Sc_k )
        A.append( (1-a[j])*(1-Sc_k) )
    B = [1] *len(P_set)
    return Sc_set, A, B

def M(k, A, B):
    terms = []
    for i in range(k):
        if i < k - 1:
            factors = A[i+1:k]
            Con_A = 1
            for num in factors:
                Con_A *= num
            Con_A = Con_A * B[i]
        else:
            Con_A = B[k-1]
        terms.append(Con_A)
    return terms

def mu_fun(k,A,xr):
    if k == 1:
        return xr
    factors = A[1:k]
    Con_ = xr
    for factor in factors:
        Con_ *= factor
    return Con_

def γ(k,P_set,Sc_set):
    return P_set[k-1]*Sc_set[k-1] + Pd*a[k-1]*(1-Sc_set[k-1]) - Cs

def Q_matrix(k,P_set,Sc_set,A,B):
    Q = []
    for M_elements in M(k-1,A,B):
        Q.append( γ(k-1,P_set,Sc_set) * M_elements )
    Q.append( -Co )
    return Q

def L_fun(N,P_set,Sc_set,A,B):
    Q_k = []
    for k in range(1,N+1):
        R_k = Q_matrix(k,P_set,Sc_set,A,B)
        for j in range(N-len(R_k)):
            R_k.append(0)
        Q_k.append(R_k)
    L = Matrix.zeros(1, N)
    for i in Q_k:
        L = L + Matrix([i])
    return  L.tolist()[0]

def H_G_matrix(N,A,B,xr):
    H, G = [], []
    for n in range(1,N+1):
        Q_n = M(n,A,B)
        for j in range(N-len(Q_n)):
            Q_n.append(0)
        H.append(Q_n)
        G.append(g-mu_fun(n,A,xr))
    return H,G

def Check_each_stage(P_set, xr):
    Sc_set, A, B = Sc_A_B(P_set)
    n = len(P_set)
    L = L_fun(n,P_set,Sc_set,A,B)
    L_ = [-j for j in L]
    H, G = H_G_matrix(n,A,B,xr)

    u_bounds = (0, 90)
    result = linprog(L_, A_ub=H, b_ub=G, bounds=[u_bounds]*n)
    optimal_U = result.x.tolist()
    return optimal_U

Multiple_stages_U = []
for k in range(len(Price_set)):
    P_set = Price_set[k:]
    xr = xr_set[k]
    optimal_U = Check_each_stage(P_set, xr)

    Sc_set, A, B = Sc_A_B(P_set)

    x_k = xr
    print(f'\nDay {k+1}: actual initial inventory x0_{k+1}={x_k}')
    for i in range(len(optimal_U)):
        if i == 0:
            x_k = x_k + optimal_U[i]
        else:
            x_k = A[i]*x_k + B[i]*optimal_U[i]
        print(f'Day {i+1}: planned order u_{i+1} = {optimal_U[i]:.6g}, planned initial inventory x_{i+2} = {x_k:.6g}')

    Multiple_stages_U.append(optimal_U[0])
print(Multiple_stages_U)

r_set = []
for i in range(len(Multiple_stages_U)):
    if i == 0:
        r = -Co*Multiple_stages_U[i]
        print(f'r[{i+1}] = {r}')
        r_set.append(r)
    else:
        D = (x_k - xr_set[i] - a[i]*x_k)/(1-a[i])
        r = Price_set[i]*D + Pd*a[i]*(x_k - D) - Cs*x_k - Co*Multiple_stages_U[i]
        print(f'r[{i+1}] = {r}')
        r_set.append(r)
    x_k = xr_set[i] + Multiple_stages_U[i]

print(r_set)
print(sum(r_set))
print(f'7-day subset (01.10-07.10) = {sum(r_set[1:8])}')
