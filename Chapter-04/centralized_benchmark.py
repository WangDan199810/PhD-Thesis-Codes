# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")


import argparse
import time
from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple

import numpy as np

import config as C
import demand_profit as dp
import initial_state as ist
import inventory_dynamics as inv
import inventory_dynamics_py as inv_readable
import softplus as _sp
from config import P, E, M, S, SOFT_BOUND, Struct, Econ
from demand_profit import DIM_DAY, WindowEvaluator
from initial_state import State

class Space:
    def __init__(self, p: Struct = None, e: Econ = None):
        self.p = P if p is None else p
        self.e = E if e is None else e
        self.pf_floor = self.e.p_online_floor
        self.ps_floor = self.e.p_store_floor
        self.q_ceil = float(C.quantity_ceiling())
        self.ret_ceil = float(C.ret_order_ceiling())

    def clip(self, dec) -> np.ndarray:
        arr = np.asarray(dec, dtype=np.float64)
        shape = arr.shape
        flat = arr.ravel()
        if flat.size % DIM_DAY:
            raise ValueError(f"决策向量长度 {flat.size} 不是 {DIM_DAY} 的整数倍")
        d = flat.reshape(-1, DIM_DAY)
        pc = C.PRICE_CEIL
        for row in d:
            row[0] = min(max(row[0], 0.0), self.q_ceil)
            row[1] = min(max(row[1], 0.0), self.q_ceil)
            row[2] = min(max(row[2], self.pf_floor), pc)
            row[3] = min(max(row[3], self.pf_floor), pc)
            row[4] = min(max(row[4], self.pf_floor), pc)
            row[5] = min(max(row[5], self.pf_floor), pc)
            row[6] = min(max(row[6], 0.0), self.ret_ceil)
            row[7] = min(max(row[7], 0.0), self.ret_ceil)
            row[8] = min(max(row[8], self.ps_floor), pc)
            row[9] = min(max(row[9], self.ps_floor), pc)
        return d.reshape(shape)

    def theta(self, dec) -> np.ndarray:
        return _sp.encode(self.clip(dec), self.pf_floor, self.ps_floor).ravel()

    def decision(self, th) -> np.ndarray:
        return self.clip(_sp.decode(np.asarray(th, dtype=np.float64),
                                    self.pf_floor, self.ps_floor))

    def bounds(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        ub = np.empty(n)
        for i in range(n):
            m = i % DIM_DAY
            if m in (0, 1):
                ub[i] = _sp.inv(self.q_ceil)
            elif m in (6, 7):
                ub[i] = _sp.inv(self.ret_ceil)
            else:
                ub[i] = _sp.inv(max(C.PRICE_CEIL, 1.0))
        return np.full(n, -SOFT_BOUND), ub


@dataclass
class Policy:
    m: float = 1.0
    pn_ratio: float = 1.0

    def expand(self, dec1: np.ndarray, ds: np.ndarray, k_start: int,
               horizon: int, p: Struct = None) -> np.ndarray:
        p = P if p is None else p
        base = np.asarray(dec1, dtype=np.float64).ravel()[:DIM_DAY]
        out = np.empty((horizon, DIM_DAY))
        D1 = float(ds[min(k_start, len(ds)) - 1])
        for j in range(horizon):
            k = min(k_start + j, len(ds))
            ratio = (float(ds[k - 1]) / D1) if D1 > 0 else 1.0
            row = base.copy()
            row[0] = base[0] * self.m * ratio
            row[1] = base[1] * self.m * ratio
            row[6] = base[6] * self.m * ratio
            row[7] = base[7] * self.m * ratio
            row[3] = E.p_online_floor + self.pn_ratio * (base[2] - E.p_online_floor)
            row[5] = E.p_online_floor + self.pn_ratio * (base[4] - E.p_online_floor)
            row[9] = E.p_store_floor + self.pn_ratio * (base[8] - E.p_store_floor)
            out[j] = row
        return out


@dataclass
class DayRecord:
    k: int
    D: float
    dec: np.ndarray
    profit: float
    stock: float
    discarded: float
    sold: np.ndarray
    shipped: np.ndarray
    window_obj_a: float
    window_obj_b: float
    n_eval: int
    seconds: float
    pl: dict = None
    stockp: dict = None
    ofc_order: np.ndarray = None
    spill: dict = None
    metrics: dict = None
    stages: tuple = None


class Solver:
    def __init__(self, global_algo: str = "de", refine: str = "nm+lbfgs+nm",
                 budget: int = 6000, popsize: int = 15, seed: int = 20250101,
                 verbose: bool = True, maxiter_powell: int = 4000,
                 maxiter_nm: int = 5000):
        self.space = Space()
        self.ev = WindowEvaluator()
        self.ds = self.ev.dseries
        self.global_algo = global_algo
        self.refine = refine
        self.budget = int(budget)
        self.popsize = int(popsize)
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.verbose = verbose
        self.maxiter_powell = int(maxiter_powell)
        self.maxiter_nm = int(maxiter_nm)
        self._warmup()

    def _warmup(self, horizon: int = None) -> None:
        horizon = min(S.H, S.K) if horizon is None else horizon
        st = ist.build_state(P)
        st.ofc[0, 5, 0] = 10.0
        st.ret[0, 3, 0] = 10.0
        row = np.zeros(DIM_DAY)
        row[2] = row[4] = self.space.pf_floor + 4.0
        row[3] = row[5] = self.space.pf_floor + 2.0
        row[8] = self.space.ps_floor + 6.0
        row[9] = self.space.ps_floor + 3.0
        self.ev.evaluate(st, np.tile(row, (horizon, 1)), 1, horizon)

    def heuristic_rows(self, D: float) -> List[np.ndarray]:
        rows = []
        for dpf, dpsf in ((4.0, 6.0), (6.0, 9.0), (9.0, 13.0), (2.0, 4.0)):
            rows.append(np.array([
                0.30 * D, 0.30 * D,
                self.space.pf_floor + dpf, self.space.pf_floor + max(dpf - 4.0, 0.5),
                self.space.pf_floor + dpf, self.space.pf_floor + max(dpf - 4.0, 0.5),
                0.10 * D, 0.10 * D,
                self.space.ps_floor + dpsf, self.space.ps_floor + max(dpsf - 5.0, 0.5)]))
        return rows

    def search_day_action(self, state: State, k: int, horizon: int,
                          x0: np.ndarray = None) -> Tuple[np.ndarray, float]:
        lb, ub = self._search_bounds()
        D = float(self.ds[k - 1])

        def unpack(x: np.ndarray) -> Tuple[np.ndarray, Policy]:
            dec1 = self.space.decision(x[:DIM_DAY])
            pol = Policy(m=float(np.clip(x[DIM_DAY], 0.2, 3.0)),
                         pn_ratio=float(np.clip(x[DIM_DAY + 1], 0.1, 1.0)))
            return dec1, pol

        def objective(xx: np.ndarray) -> np.ndarray:
            xx = np.atleast_2d(xx)
            decs = np.empty((xx.shape[0], horizon, DIM_DAY))
            for i in range(xx.shape[0]):
                dec1, pol = unpack(xx[i])
                decs[i] = pol.expand(dec1, self.ds, k, horizon, P)
            return self.ev.evaluate(state, decs, k, horizon)

        starts = []
        for row in self.heuristic_rows(D):
            for m in (0.8, 1.0, 1.3):
                starts.append(np.concatenate([self.space.theta(row), [m, 0.75]]))
        if x0 is not None:
            starts.insert(0, np.asarray(x0, dtype=np.float64))
        starts = np.array(starts)
        vals = objective(starts)
        best_i = int(np.argmax(vals))
        best_x, best_v = starts[best_i].copy(), float(vals[best_i])

        if self.global_algo == "none":
            return best_x, best_v

        if self.global_algo in ("de", "pso", "cma"):
            got = self._run_global(objective, lb, ub, best_x, starts, vals)
            if got is not None and got[1] > best_v:
                best_x, best_v = got
        return best_x, best_v

    def _search_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        lb, ub = self.space.bounds(DIM_DAY)
        lb = np.concatenate([lb, [0.2, 0.1]])
        ub = np.concatenate([ub, [3.0, 1.0]])
        return lb, ub

    def _run_global(self, objective: Callable, lb: np.ndarray, ub: np.ndarray,
                    best_x: np.ndarray, starts: np.ndarray,
                    vals: np.ndarray):
        n = lb.size
        if self.global_algo == "de":
            from scipy.optimize import differential_evolution
            def neg(x):
                return -float(objective(x)[0])
            res = differential_evolution(
                neg, list(zip(lb, ub)), maxiter=max(1, self.budget // (self.popsize * n)),
                popsize=self.popsize, tol=1e-4, seed=self.seed,
                init=starts, polish=False, workers=1, updating="deferred")
            return (res.x.copy(), -float(res.fun)) if np.isfinite(res.fun) else None
        if self.global_algo == "pso":
            return self._pso(objective, lb, ub, starts, vals)
        if self.global_algo == "cma":
            try:
                import cma
            except ImportError:
                if self.verbose:
                    print("  [警告] 未安装 cma，退回 de")
                self.global_algo = "de"
                return self._run_global(objective, lb, ub, best_x, starts, vals)
            sigma = 0.25 * float(np.mean(ub - lb))
            es = cma.CMAEvolutionStrategy(list(best_x), sigma,
                                          {"bounds": [list(lb), list(ub)],
                                           "maxfevals": self.budget,
                                           "seed": self.seed,
                                           "verbose": -9})
            while not es.stop():
                xs = es.ask()
                fs = [-v for v in objective(np.array(xs))]
                es.tell(xs, fs)
            xbest = np.asarray(es.result.xbest, dtype=np.float64)
            return xbest, -float(es.result.fbest)
        return None

    def _pso(self, objective: Callable, lb: np.ndarray, ub: np.ndarray,
             starts: np.ndarray, vals: np.ndarray,
             n_particles: int = 32, iters: int = 60):
        n = lb.size
        iters = max(1, self.budget // n_particles)
        rng = self.rng
        X = np.empty((n_particles, n))
        k0 = min(n_particles, starts.shape[0])
        X[:k0] = starts[:k0]
        if k0 < n_particles:
            X[k0:] = lb + rng.random((n_particles - k0, n)) * (ub - lb)
        V = (rng.random((n_particles, n)) - 0.5) * 0.1 * (ub - lb)
        F = -objective(X)
        pbest, pbest_f = X.copy(), F.copy()
        gi = int(np.argmax(F)); gbest, gbest_f = X[gi].copy(), float(F[gi])
        w, c1, c2 = 0.72, 1.49, 1.49
        for _ in range(iters):
            r1 = rng.random((n_particles, n)); r2 = rng.random((n_particles, n))
            V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
            X = np.clip(X + V, lb, ub)
            F = -objective(X)
            better = F > pbest_f
            pbest[better], pbest_f[better] = X[better], F[better]
            gi = int(np.argmax(pbest_f))
            if pbest_f[gi] > gbest_f:
                gbest, gbest_f = pbest[gi].copy(), float(pbest_f[gi])
        return gbest, gbest_f

    def _refine_plans(self):
        nm = ("Nelder-Mead", {"maxiter": self.maxiter_nm,
                              "xatol": 1e-3, "fatol": 1e-4})
        lb_ = ("L-BFGS-B", {"maxiter": 300, "ftol": 1e-9, "gtol": 1e-6})
        pw = ("Powell", {"maxiter": self.maxiter_powell,
                         "xtol": 1e-4, "ftol": 1e-7})
        return {"none": [],
                "lbfgs": [lb_],
                "nm+lbfgs": [nm, lb_],
                "nm+lbfgs+nm": [nm, lb_, nm],
                "powell": [pw]}.get(self.refine, [lb_])

    def refine_window(self, state: State, k: int, horizon: int,
                      dec_window: np.ndarray) -> Tuple[np.ndarray, float]:
        from scipy.optimize import minimize
        n = horizon * DIM_DAY
        lb, ub = self.space.bounds(n)
        th0 = np.clip(self.space.theta(dec_window), lb, ub)
        f = lambda t: -self.ev.evaluate_one(
            state, self.space.decision(t).reshape(horizon, DIM_DAY), k, horizon)
        v0 = -f(th0)
        plans = self._refine_plans()
        if not plans:
            return self.space.decision(th0).reshape(horizon, DIM_DAY), v0
        cur = th0 - 0.01 * (ub - lb)
        best_th, best_v = th0, v0
        for method, opts in plans:
            try:
                res = minimize(f, cur, method=method,
                               bounds=list(zip(lb, ub)), options=opts)
                v = -float(res.fun)
            except Exception:
                continue
            if np.isfinite(v) and v > best_v:
                best_th, best_v, cur = res.x, v, res.x
        return (self.space.decision(best_th).reshape(horizon, DIM_DAY), best_v)

    def solve_day(self, state: State, k: int, warm_x: np.ndarray = None):
        horizon = min(S.H, S.K - k + 1)
        n0 = self.ev.n_calls
        t0 = time.time()
        x_best, obj_a = self.search_day_action(state, k, horizon, x0=warm_x)
        dec1, pol = (self.space.decision(x_best[:DIM_DAY]),
                     Policy(m=float(np.clip(x_best[DIM_DAY], 0.2, 3.0)),
                            pn_ratio=float(np.clip(x_best[DIM_DAY + 1], 0.1, 1.0))))
        dec_win = pol.expand(dec1, self.ds, k, horizon, P)
        dec_win, obj_b = self.refine_window(state, k, horizon, dec_win)
        return dec_win, obj_b, obj_a, self.ev.n_calls - n0


def run(global_algo: str = "de", refine: str = "nm+lbfgs+nm",
        budget: int = 6000,
        popsize: int = 15, seed: int = 20250101, verbose: bool = True,
        maxiter_powell: int = 4000, maxiter_nm: int = 5000,
        verify: bool = True) -> Tuple[List[DayRecord], float]:
    sv = Solver(global_algo=global_algo, refine=refine, budget=budget,
                popsize=popsize, seed=seed, verbose=verbose,
                maxiter_powell=maxiter_powell, maxiter_nm=maxiter_nm)
    st = ist.initial_state(verify=True)
    ws = inv.WS(P)
    records: List[DayRecord] = []
    total = 0.0
    disc = 1.0
    warm_x = None
    t_all = time.time()

    if verbose:
        print("=" * 100)
        print("集中式效率基准 Π^C —— 两步降维求解")
        print("=" * 100)
        print(f"结构: R={P.R}, r_th={P.r_th}, L_o={P.L_o}, L_os={P.L_os}, "
              f"strategy={P.strategy}(0=FEFO,1=LEFO), Q_max={P.Q_max}")
        print(f"经济: c_R={E.c_R}, c_o={E.c_o}, c_s={E.c_s}, h={E.h}, delta={E.delta}")
        print(f"仿真: K={S.K}, H={S.H}（预测窗口 {S.H*DIM_DAY} 维）")
        print(f"求解: 第1步全局={global_algo}(12维, 预算{budget}次求值) + "
              f"第2步精修={refine}({S.H*DIM_DAY}维)")
        print(f"边界: 价格上限={C.PRICE_CEIL}（模型假设）, 数量上限={C.quantity_ceiling()}")

    for k in range(1, S.K + 1):
        t0 = time.time()
        dec_win, obj_b, obj_a, n_eval = sv.solve_day(st, k, warm_x=warm_x)
        warm_x = np.concatenate([sv.space.theta(dec_win[0]),
                                 [1.0, 0.75]])
        st_next, disc_d, prof = inv.run_day_compiled(
            ws, sv.ev.pk, st, dec_win[0], float(sv.ds[k - 1]), validate=False)
        spec_detail = inv_readable.run_day(st, dec_win[0], float(sv.ds[k - 1]))
        dd = spec_detail["report"]["discard_detail"]
        spill = {"ofc": np.array([dd[f"OFC{o}"] for o in range(P.n_ofc)]),
                 "ret": np.array([dd[f"零售商{s}"] for s in range(P.n_ret)])}
        stockp = dp.stock_profile(st_next)
        metrics = dp.service_metrics(dec_win[0], spec_detail,
                                     float(sv.ds[k - 1]))
        stages = (st.ofc.copy(), st.ret.copy(),
                  spec_detail["state1"].ofc.copy(), spec_detail["state1"].ret.copy(),
                  spec_detail["state2"].ofc.copy(), spec_detail["state2"].ret.copy(),
                  spec_detail["state3"].ofc.copy(), spec_detail["state3"].ret.copy())
        total += disc * prof
        disc *= E.delta
        records.append(DayRecord(
            k=k, D=float(sv.ds[k - 1]), dec=dec_win[0].copy(), profit=prof,
            stock=st_next.total(), discarded=disc_d, sold=ws.sold.copy(),
            shipped=ws.shipped.copy(), window_obj_a=obj_a, window_obj_b=obj_b,
            n_eval=n_eval, seconds=time.time() - t0,
            pl=spec_detail["profit"], stockp=stockp,
            ofc_order=np.asarray(spec_detail["ofc_confirmed"], dtype=np.float64).copy(),
            spill=spill, metrics=metrics, stages=stages))
        st = st_next
        if verbose:
            print(f"  第{k:>3}天 窗口目标(12维)={obj_a:>10.2f} → (80维)={obj_b:>10.2f} "
                  f"| 当日利润={prof:>9.2f} 累计={total:>11.2f} "
                  f"| 求值={n_eval:>6} 用时={records[-1].seconds:>5.1f}s", flush=True)

    if verbose:
        print(f"\n总用时 {time.time()-t_all:.1f}s，总求值次数 {sv.ev.n_calls}")

    if verify:
        st_v = ist.initial_state()
        tot_v = 0.0
        n_bad = 0
        for r in records:
            rd = inv_readable.run_day(st_v, r.dec, r.D)
            if abs(rd["total"] - r.profit) > 1e-6:
                n_bad += 1
            tot_v += rd["total"]
            st_v = rd["state3"]
        err = abs(tot_v - total)
        if verbose:
            print(f"重放核对（规格层独立重算）: Π^C={tot_v:.4f}，"
                  f"与报告值差 {err:.3e}，逐日不符 {n_bad} 天")
        if err > 1e-6 or n_bad:
            raise RuntimeError(
                f"重放核对失败：报告的 Π^C={total:.6f} 与规格层重算 "
                f"{tot_v:.6f} 差 {err:.3e}（逐日不符 {n_bad} 天）。"
                f"说明报告的数值不是实际执行决策的真实利润，禁止使用该结果。")
    return records, float(total)


class _Result(dict):
    @property
    def files(self):
        return list(self.keys())


def save_npz(path: str, records: List[DayRecord], pi_c: float,
             meta: dict = None) -> _Result:
    K = len(records)
    n = P.n_ofc + P.n_ret
    p_, r_ = P.n_ofc, P.n_ret

    def _ofc(key):
        return np.array([[float(r.pl["ofc"][o][key]) for o in range(p_)]
                         for r in records])

    def _ret(key):
        return np.array([[float(r.pl["ret"][s][key]) for s in range(r_)]
                         for r in records])

    def _hold_band(which):
        lo = P.r_th if which == "f" else 1
        hi = P.R + 1 if which == "f" else P.r_th
        return np.array([[float(E.h * r.stockp["ofc"][o]["by_r"][lo:hi].sum())
                          for o in range(p_)] for r in records])

    def _hold_band_ret(which):
        lo = P.r_th if which == "f" else 1
        hi = P.R + 1 if which == "f" else P.r_th
        return np.array([[float(E.h * r.stockp["ret"][s]["by_r"][lo:hi].sum())
                          for s in range(r_)] for r in records])

    def _met(key):
        return np.array([float(r.metrics[key]) for r in records])

    def _stg(tau, node):
        idx = 2 * tau + (0 if node == "ofc" else 1)
        return np.array([r.stages[idx] for r in records])

    payload = {
        "k": np.array([r.k for r in records]),
        "D": np.array([r.D for r in records]),
        "dec": np.array([r.dec for r in records]),
        "profit": np.array([r.profit for r in records]),
        "stock": np.array([r.stock for r in records]),
        "spoil": np.array([r.discarded for r in records]),
        "sold": np.array([r.sold for r in records]).reshape(K, n, 2),
        "shipped": np.array([r.shipped for r in records]).reshape(K, r_, p_),
        "pi_c": np.array([pi_c]),
        "window_obj_a": np.array([r.window_obj_a for r in records]),
        "window_obj_b": np.array([r.window_obj_b for r in records]),
        "n_eval": np.array([r.n_eval for r in records]),
        "seconds": np.array([r.seconds for r in records]),
        "ofc_rev": _ofc("online_revenue"),
        "ofc_proc": _ofc("procurement"),
        "ofc_freight": _ofc("freight"),
        "ofc_op": _ofc("operating"),
        "ofc_hold": _ofc("holding"),
        "ofc_profit": _ofc("profit"),
        "ofc_hold_f": _hold_band("f"),
        "ofc_hold_n": _hold_band("n"),
        "ret_rev": _ret("store_revenue"),
        "ret_freight": _ret("freight"),
        "ret_op": _ret("operating"),
        "ret_hold": _ret("holding"),
        "ret_profit": _ret("profit"),
        "ret_hold_f": _hold_band_ret("f"),
        "ret_hold_n": _hold_band_ret("n"),
        "ofc_whole_rev": np.asarray(C.w_transfer_all(P, E)) * np.array(
            [[float(r.shipped[:, o].sum()) for o in range(p_)] for r in records]),
        "ret_purchase": np.array(
            [[float(np.dot(np.asarray(C.w_transfer_all(P, E)),
                           r.shipped[s, :])) for s in range(r_)]
             for r in records]).reshape(K, r_),
        "fill_rate": _met("fill_rate"),
        "potential_demand": _met("potential_demand"),
        "sold_total": _met("sold_total"),
        "stockout_fresh": _met("stockout_fresh"),
        "stockout_any": _met("stockout_any"),
        "ret_onhand_fresh": _met("ret_onhand_fresh"),
        "ret_onhand_near": _met("ret_onhand_near"),
        "ret_avg_r": np.array([[float(r.metrics[f"ret_avg_r_{s}"])
                                for s in range(r_)] for r in records]),
        "gamma_o": np.array([[float(r.metrics[f"gamma_o{o}"])
                              for o in range(p_)] for r in records]),
        "gamma_s": np.array([[float(r.metrics[f"gamma_s{s}"])
                              for s in range(r_)] for r in records]),
        "ofc_avg_r": np.array([[float(r.metrics[f"ofc_avg_r_{o}"])
                                for o in range(p_)] for r in records]),
        "ofc_rev_f": np.array([[float(r.dec[2 + 2 * o] * r.sold[o, 0])
                                for o in range(p_)] for r in records]),
        "ofc_rev_n": np.array([[float(r.dec[3 + 2 * o] * r.sold[o, 1])
                                for o in range(p_)] for r in records]),
        "ret_rev_f": np.array([[float(r.dec[8] * r.sold[p_ + s, 0])
                                for s in range(r_)] for r in records]),
        "ret_rev_n": np.array([[float(r.dec[9] * r.sold[p_ + s, 1])
                                for s in range(r_)] for r in records]),
        "ofc_order": np.array([r.ofc_order for r in records]).reshape(K, p_),
        "ofc_q_f": np.array([[float(r.sold[o, 0]) for o in range(p_)]
                             for r in records]),
        "ofc_q_n": np.array([[float(r.sold[o, 1]) for o in range(p_)]
                             for r in records]),
        "ofc_ship": np.array([[float(r.shipped[:, o].sum()) for o in range(p_)]
                              for r in records]),
        "ret_q_f": np.array([[float(r.sold[p_ + s, 0]) for s in range(r_)]
                             for r in records]),
        "ret_q_n": np.array([[float(r.sold[p_ + s, 1]) for s in range(r_)]
                             for r in records]),
        "ofc_spoil": np.array([r.spill["ofc"] for r in records]).reshape(K, p_),
        "ret_spoil": np.array([r.spill["ret"] for r in records]).reshape(K, r_),
        "ofc_oh_fresh": np.array([[r.stockp["ofc"][o]["on_hand_fresh"]
                                   for o in range(p_)] for r in records]),
        "ofc_oh_near": np.array([[r.stockp["ofc"][o]["on_hand_near"]
                                  for o in range(p_)] for r in records]),
        "ofc_transit": np.array([[r.stockp["ofc"][o]["in_transit"]
                                  for o in range(p_)] for r in records]),
        "ret_oh_fresh": np.array([[r.stockp["ret"][s]["on_hand_fresh"]
                                   for s in range(r_)] for r in records]),
        "ret_oh_near": np.array([[r.stockp["ret"][s]["on_hand_near"]
                                  for s in range(r_)] for r in records]),
        "ret_transit": np.array([[r.stockp["ret"][s]["in_transit"]
                                  for s in range(r_)] for r in records]),
        "ofc_by_r": np.array([[r.stockp["ofc"][o]["by_r"] for o in range(p_)]
                              for r in records]),
        "ret_by_r": np.array([[r.stockp["ret"][s]["by_r"] for s in range(r_)]
                              for r in records]),
        "st0_ofc": _stg(0, "ofc"), "st0_ret": _stg(0, "ret"),
        "st1_ofc": _stg(1, "ofc"), "st1_ret": _stg(1, "ret"),
        "st2_ofc": _stg(2, "ofc"), "st2_ret": _stg(2, "ret"),
        "st3_ofc": _stg(3, "ofc"), "st3_ret": _stg(3, "ret"),
        "meta_R": np.array([P.R]), "meta_r_th": np.array([P.r_th]),
        "meta_Q_max": np.array([P.Q_max]),
        "meta_L_o": np.array(P.L_o), "meta_L_os": np.array(P.L_os),
        "meta_strategy": np.array(P.strategy),
        "meta_c_R": np.array([E.c_R]), "meta_c_o": np.array([E.c_o]),
        "meta_c_s": np.array([E.c_s]), "meta_h": np.array([E.h]),
        "meta_delta": np.array([E.delta]), "meta_D0": np.array([M.D0]),
        "meta_w_transfer": C.w_transfer_all(P, E),
        "meta_c_T_o": np.array([E.c_T_o]),
        "meta_c_T_s": np.array([C.c_T_s(o) for o in range(p_)]),
        "meta_c_T_s0": np.array([E.c_T_s0]),
        "meta_c_T_s_kappa": np.array([E.c_T_s_kappa]),
        "meta_awl_lo": np.array([C.analysis_window()[0]]),
        "meta_awl_hi": np.array([C.analysis_window()[1]]),
        "meta_init_mode": np.array([C.I.mode]),
        "meta_init_scale": np.array([C.I.scale]),
        "meta_init_pipeline": np.array([int(C.I.pipeline)]),
        "meta_aF_o": np.array(M.aF_o), "meta_aN_o": np.array(M.aN_o),
        "meta_aF_s": np.array([M.aF_s]), "meta_aN_s": np.array([M.aN_s]),
        "meta_bF_o": np.array([M.bF_o]), "meta_bN_o": np.array([M.bN_o]),
        "meta_bF_s": np.array([M.bF_s]), "meta_bN_s": np.array([M.bN_s]),
        "meta_lam": np.array([M.lam]), "meta_price_ceil": np.array([C.PRICE_CEIL]),
        "meta_K": np.array([S.K]),
        "meta_H": np.array([S.H]),
        "meta_W": np.array([S.H]),
        "meta_n_ofc": np.array([p_]), "meta_n_ret": np.array([r_]),
    }
    payload["ofc_profit_node"] = payload["ofc_profit"] + payload["ofc_whole_rev"]
    payload["ret_profit_node"] = payload["ret_profit"] - payload["ret_purchase"]

    snapshot = {k: v for k, v in payload.items() if k.startswith("meta_")}
    if meta:
        for kk, vv in meta.items():
            payload[f"meta_{kk}"] = np.atleast_1d(np.asarray(vv))
    payload.update(snapshot)
    return _Result(payload)


def rebuild_npz(path: str, out: str = None) -> None:
    out = path if out is None else out
    z = dict(np.load(path, allow_pickle=False))
    dec_all = np.asarray(z["dec"], dtype=np.float64)
    K = dec_all.shape[0]
    st = ist.initial_state(verify=True)
    recs: List[DayRecord] = []
    worst = 0.0
    t0 = time.time()
    for i in range(K):
        d = dec_all[i]
        D = float(z["D"][i])
        st0 = st
        detail = inv_readable.run_day(st, d, D)
        dd = detail["report"]["discard_detail"]
        ofc_order = np.asarray(detail["ofc_confirmed"], dtype=np.float64).copy()
        st3 = detail["state3"]
        stockp = dp.stock_profile(st3)
        prof = detail["profit"]
        worst = max(worst, abs(float(prof["total"]) - float(z["profit"][i])))
        recs.append(DayRecord(
            k=int(z["k"][i]) if "k" in z else i + 1, D=D, dec=d.copy(),
            profit=float(z["profit"][i]), stock=float(st3.total()),
            discarded=float(detail["discarded"]), sold=np.asarray(detail["sold"]),
            shipped=np.asarray(detail["shipped"]),
            window_obj_a=float(z["window_obj_a"][i]) if "window_obj_a" in z else 0.0,
            window_obj_b=float(z["window_obj_b"][i]) if "window_obj_b" in z else 0.0,
            n_eval=int(z["n_eval"][i]) if "n_eval" in z else 0,
            seconds=float(z["seconds"][i]) if "seconds" in z else 0.0,
            pl=prof, stockp=stockp, ofc_order=ofc_order,
            spill={"ofc": np.array([dd[f"OFC{o}"] for o in range(P.n_ofc)]),
                   "ret": np.array([dd[f"零售商{s}"] for s in range(P.n_ret)])},
            metrics=dp.service_metrics(d, detail, D),
            stages=(st0.ofc.copy(), st0.ret.copy(),
                    detail["state1"].ofc.copy(), detail["state1"].ret.copy(),
                    detail["state2"].ofc.copy(), detail["state2"].ret.copy(),
                    st3.ofc.copy(), st3.ret.copy())))
        st = st3
    if worst > 1e-6:
        raise RuntimeError(
            f"重放核对失败：重放利润与 npz 中存的利润最大差 {worst:.3e}。"
            f"该 npz 的轨迹与当前代码的动力学不一致，拒绝覆盖它。")
    keep = ("global_algo", "refine", "budget", "seed", "demand_shape",
            "generator", "created")
    meta = {kk[5:]: z[kk] for kk in (f"meta_{q}" for q in keep) if kk in z.files}
    meta["rebuild"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_npz(out, recs, float(z["pi_c"][0]), meta=meta)
    print(f"已重放 K={K} 天并写入：{out}（重放与存盘利润最大差 {worst:.2e}，"
          f"用时 {time.time()-t0:.1f}s）")


def main(argv: Sequence[str] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=S.K)
    ap.add_argument("--H", "--W", dest="H", type=int, default=S.H)
    ap.add_argument("--shape", default=S.demand_shape,
                    choices=["base", "growth", "decline", "sine"])
    ap.add_argument("--global-algo", default="de",
                    choices=["de", "cma", "pso", "none"])
    ap.add_argument("--refine", default="nm+lbfgs+nm",
                    choices=["none", "lbfgs", "nm+lbfgs", "nm+lbfgs+nm",
                             "powell"])
    ap.add_argument("--maxiter-nm", type=int, default=5000)
    ap.add_argument("--budget", type=int, default=6000)
    ap.add_argument("--popsize", type=int, default=15)
    ap.add_argument("--seed", type=int, default=20250101)
    ap.add_argument("--price-ceil", type=float, default=None)
    ap.add_argument("--q-max", type=float, default=None)
    ap.add_argument("--validate", type=int, default=None, choices=[0, 1])
    ap.add_argument("--out", default="run_centralized.npz")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--rebuild", default=None, metavar="旧NPZ")
    args = ap.parse_args(argv)

    if args.rebuild is not None:
        rebuild_npz(args.rebuild, out=args.out)
        return 0

    import config as _c
    if (args.K, args.H, args.shape) != (_c.S.K, _c.S.H, _c.S.demand_shape):
        _c.S = _c.S.__class__(**{**_c.S.__dict__, "K": args.K, "H": args.H,
                                 "demand_shape": args.shape})
    if args.q_max is not None:
        _c.P = _c.P.__class__(**{**_c.P.__dict__, "Q_max": float(args.q_max)})
        _c.QUANTITY_CEIL = None
    if args.price_ceil is not None:
        _c.PRICE_CEIL = float(args.price_ceil)
    if args.validate is not None:
        _c.VALIDATE_EVERY_DAY = bool(args.validate)
    globals().update(P=_c.P, S=_c.S)
    dp._PACK_CACHE.clear()

    records, pi_c = run(global_algo=args.global_algo, refine=args.refine,
                        budget=args.budget, popsize=args.popsize,
                        seed=args.seed, verbose=not args.quiet,
                        maxiter_nm=args.maxiter_nm,
                        verify=not args.no_verify)
    save_npz(args.out, records, pi_c,
             meta={"global_algo": args.global_algo, "refine": args.refine,
                   "budget": args.budget, "seed": args.seed,
                   "demand_shape": args.shape,
                   "generator": "centralized_benchmark.py",
                   "created": time.strftime("%Y-%m-%d %H:%M:%S")})
    na = max(len(records) - 5, 1)
    daily = sum(r.profit for r in records[:na]) / na
    print("\n" + "=" * 78)
    print(f"  求解完成：Π^C = {pi_c:.4f}")
    print(f"  日均链利润（前 {na} 天）= {daily:.3f}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())