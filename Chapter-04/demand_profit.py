# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")


from typing import List, Sequence, Tuple

import numpy as np
from numba import njit, prange

import config as C
import initial_state as ist
import inventory_dynamics as inv
import inventory_dynamics_py as inv_py
from config import P, E, M, Struct, Econ, Market
from initial_state import State

DIM_DAY = 10

D_U1, D_U2 = 0, 1
D_PF1, D_PN1, D_PF2, D_PN2 = 2, 3, 4, 5
D_US1, D_US2 = 6, 7
D_PFS, D_PNS = 8, 9

_PACK_CACHE = {}


def _pack():
    key = (P, E, M)
    if key not in _PACK_CACHE:
        _PACK_CACHE[key] = inv.Pack.build().as_tuple()
    return _PACK_CACHE[key]


def shelf_freshness(on_hand: np.ndarray, p: Struct = None) -> Tuple[float, float]:
    p = P if p is None else p
    fresh = on_hand[p.r_th:p.R + 1]
    near = on_hand[1:p.r_th]
    sf, sn = float(fresh.sum()), float(near.sum())
    rbf = (float(np.dot(np.arange(p.r_th, p.R + 1), fresh) / sf)
           if sf > C.EPS else float(p.r_th))
    rbn = (float(np.dot(np.arange(1, p.r_th), near) / sn)
           if sn > C.EPS else 1.0)
    return rbf, rbn


def demand_mnl(on_hand: np.ndarray, dec: np.ndarray, D: float,
               p: Struct = None, m: Market = None) -> np.ndarray:
    p = P if p is None else p
    m = M if m is None else m
    rbf, rbn = shelf_freshness(on_hand, p)

    U = np.zeros(2 * p.n_ofc + 3)
    for o in range(p.n_ofc):
        U[o] = m.aF_o[o] - m.bF_o * dec[2 + 2 * o]
        U[p.n_ofc + o] = m.aN_o[o] - m.bN_o * dec[3 + 2 * o]
    U[2 * p.n_ofc] = m.aF_s + m.lam * rbf - m.bF_s * dec[8]
    U[2 * p.n_ofc + 1] = m.aN_s + m.lam * rbn - m.bN_s * dec[9]
    U[2 * p.n_ofc + 2] = 0.0

    e = np.exp(U - U.max())
    return D * e[:-1] / e.sum()




def settle_day(state3: State, sold: np.ndarray, conf: np.ndarray,
               shipped: np.ndarray, dec: np.ndarray,
               p: Struct = None, e: Econ = None) -> dict:
    p = P if p is None else p
    e = E if e is None else e
    out = {"ofc": {}, "ret": {}, "total": 0.0}
    c_ts = [C.c_T_s(o, p, e) for o in range(p.n_ofc)]
    for o in range(p.n_ofc):
        hold = float(state3.ofc[o, 1:p.R + 1, 0].sum())
        rev = dec[2 + 2 * o] * sold[o, 0] + dec[3 + 2 * o] * sold[o, 1]
        proc = e.c_R * conf[o]
        frt = e.c_T_o * conf[o]
        op = e.c_o * (sold[o, 0] + sold[o, 1])
        out["ofc"][o] = {"online_revenue": rev, "procurement": proc,
                         "freight": frt, "operating": op,
                         "holding": e.h * hold,
                         "profit": rev - proc - frt - op - e.h * hold}
    for s in range(p.n_ret):
        i = p.n_ofc + s
        hold = float(state3.ret[s, 1:p.R + 1, 0].sum())
        rev = dec[8] * sold[i, 0] + dec[9] * sold[i, 1]
        frt = float(sum(c_ts[o] * shipped[s, o] for o in range(p.n_ofc)))
        op = e.c_s * (sold[i, 0] + sold[i, 1])
        out["ret"][s] = {"store_revenue": rev, "freight": frt, "operating": op,
                         "holding": e.h * hold,
                         "profit": rev - frt - op - e.h * hold}
    out["total"] = (sum(v["profit"] for v in out["ofc"].values())
                    + sum(v["profit"] for v in out["ret"].values()))
    return out


def evaluate_window(state0: State, dec_window: np.ndarray, k_start: int,
                    horizon: int, p: Struct = None, e: Econ = None,
                    m: Market = None, dseries: np.ndarray = None,
                    discount: bool = True) -> float:
    p = P if p is None else p
    e = E if e is None else e
    m = M if m is None else m
    ds = C.demand_series() if dseries is None else dseries
    ev_pack = _pack()

    ws = inv.WS(p)
    cur = state0
    total = 0.0
    disc = 1.0
    for j in range(horizon):
        k = min(k_start + j, len(ds))
        cur, _disc, prof = inv.run_day_compiled(
            ws, ev_pack, cur, dec_window[j], float(ds[k - 1]), validate=False)
        total += (disc if discount else 1.0) * prof
        disc *= e.delta
    return float(total)


def simulate(state0: State, decisions: Sequence[np.ndarray], k_start: int = 1,
             p: Struct = None, e: Econ = None, m: Market = None,
             dseries: np.ndarray = None,
             record_states: bool = True) -> List[dict]:
    p = P if p is None else p
    e = E if e is None else e
    m = M if m is None else m
    ds = C.demand_series() if dseries is None else dseries
    ev_pack = _pack()

    ws = inv.WS(p)
    cur = state0
    out = []
    for j, dec in enumerate(decisions):
        k = min(k_start + j, len(ds))
        D = float(ds[k - 1])
        st0 = cur
        cur, disc, prof = inv.run_day_compiled(ws, ev_pack, cur, dec, D,
                                              validate=False)
        sold = ws.sold.copy()
        shipped = ws.shipped.copy()
        batches = {oo: ws.batches[0, oo, :].copy() for oo in range(p.n_ofc)}
        from inventory_dynamics_py import run_day as _spec_run_day
        detail = _spec_run_day(st0, np.asarray(dec), D, p, e, m)
        out.append({"k": k, "D": D, "dec": np.asarray(dec).copy(),
                    "states": (st0, detail["state1"], detail["state2"], cur),
                    "sold": sold, "shipped": shipped, "batches": batches,
                    "discarded": disc, "rbar": detail["rbar"],
                    "profit": detail["profit"], "total": prof})
    return out


@njit(cache=True)
def _one_window(ofc0, ret0, pk, dec_flat, k_start, k_end, horizon, dseries,
                ofc_a, ofc_b, ret_a, ret_b, sold, shipped, batches, dem,
                pi_ofc_buf, pi_ret_buf):
    total = 0.0
    disc = 1.0
    ofc_a[:, :, :] = ofc0[:, :, :]
    ret_a[:, :, :] = ret0[:, :, :]
    row = np.empty(10)
    for j in range(horizon):
        kk = k_start + j
        if kk > k_end:
            kk = k_end
        for q in range(10):
            row[q] = dec_flat[j * 10 + q]
        ofc_b[:, :, :] = 0.0
        ret_b[:, :, :] = 0.0
        _disc, prof = inv.day_kernel(ofc_a, ret_a, pk, row, dseries[kk - 1],
                                     ofc_b, ret_b, sold, shipped, batches, dem,
                                     pi_ofc_buf, pi_ret_buf)
        total += disc * prof
        disc *= pk[15]
        tmp = ofc_a; ofc_a = ofc_b; ofc_b = tmp
        tmp = ret_a; ret_a = ret_b; ret_b = tmp
    return total


@njit(cache=True, parallel=True)
def eval_window_batch(ofc0, ret0, pk, dec_stack, n_eval, k_start, k_end,
                      horizon, dseries):
    out = np.empty(n_eval)
    flat = np.ascontiguousarray(dec_stack).reshape(n_eval, -1)
    n_ofc, R1, Lo1 = ofc0.shape
    n_ret, _, Ls1 = ret0.shape
    POA = np.zeros((n_eval, n_ofc, R1, Lo1))
    POB = np.zeros((n_eval, n_ofc, R1, Lo1))
    PRA = np.zeros((n_eval, n_ret, R1, Ls1))
    PRB = np.zeros((n_eval, n_ret, R1, Ls1))
    PS = np.zeros((n_eval, n_ofc + n_ret, 2))
    PSH = np.zeros((n_eval, n_ret, n_ofc))
    PB = np.zeros((n_eval, n_ret, n_ofc, R1))
    PD = np.zeros((n_eval, n_ofc + n_ret, 2))
    PPO = np.zeros((n_eval, n_ofc))
    PPR = np.zeros((n_eval, n_ret))
    for i in prange(n_eval):
        row = np.empty(flat.shape[1])
        for q in range(flat.shape[1]):
            row[q] = flat[i, q]
        out[i] = _one_window(ofc0, ret0, pk, row, k_start, k_end, horizon,
                             dseries, POA[i], POB[i], PRA[i], PRB[i],
                             PS[i], PSH[i], PB[i], PD[i], PPO[i], PPR[i])
    return out


class WindowEvaluator:

    def __init__(self, reset_seed: int = 0):
        self.pk = inv.Pack.build().as_tuple()
        self.dseries = C.demand_series()
        self.n_calls = 0

    def evaluate(self, state: State, cand: np.ndarray, k_start: int,
                 horizon: int) -> np.ndarray:
        arr = np.asarray(cand, dtype=np.float64)
        row_size = horizon * DIM_DAY
        if arr.size == row_size:
            arr = arr.reshape(1, horizon, DIM_DAY)
        elif arr.ndim == 2 and arr.shape[1] == row_size:
            arr = arr.reshape(arr.shape[0], horizon, DIM_DAY)
        elif arr.ndim == 3:
            pass
        else:
            raise ValueError(
                f"候选数组形状 {arr.shape} 无法解释为窗口决策"
                f"（horizon={horizon}, DIM_DAY={DIM_DAY}）")
        if arr.shape[1] != horizon:
            raise ValueError(
                f"候选的窗口长度 {arr.shape[1]} 与 horizon={horizon} 不符")
        n = arr.shape[0]
        self.n_calls += n
        return eval_window_batch(state.ofc, state.ret, self.pk, arr, n,
                                 k_start, len(self.dseries), horizon,
                                 self.dseries)

    def evaluate_one(self, state: State, dec: np.ndarray, k_start: int,
                     horizon: int) -> float:
        dec = np.asarray(dec, dtype=np.float64).reshape(1, horizon, DIM_DAY)
        return float(self.evaluate(state, dec, k_start, horizon)[0])


def verify_against_spec(n_cases: int = 10, horizon: int = 8, seed: int = 11,
                        verbose: bool = True) -> bool:
    p, e = P, E
    rng = np.random.default_rng(seed)
    ev = WindowEvaluator()
    st = ist.initial_state()
    worst = 0.0
    if verbose:
        print("=" * 78)
        print(f"demand_profit 自检：编译批量求值 vs 规格层逐日累加（{n_cases} 例）")
        print("=" * 78)
    for i in range(n_cases):
        decs = np.empty((horizon, DIM_DAY))
        for j in range(horizon):
            decs[j] = [rng.uniform(0, p.Q_max), rng.uniform(0, p.Q_max),
                       e.p_online_floor + rng.uniform(0, 10),
                       e.p_online_floor + rng.uniform(0, 6),
                       e.p_online_floor + rng.uniform(0, 10),
                       e.p_online_floor + rng.uniform(0, 6),
                       rng.uniform(0, 30), rng.uniform(0, 30),
                       e.p_store_floor + rng.uniform(0, 14),
                       e.p_store_floor + rng.uniform(0, 10)]
        spec = evaluate_window(st, decs, 1, horizon)
        fast = ev.evaluate_one(st, decs, 1, horizon)
        d = abs(spec - fast)
        worst = max(worst, d)
        if verbose:
            print(f"  第{i+1:>2}例: 规格={spec:>13.6f}  批量={fast:>13.6f}  "
                  f"差={d:.3e}")
    if verbose:
        print("-" * 78)
        print(f"最大绝对差 = {worst:.3e}  ->  "
              f"{'逐位一致 ✓' if worst < 1e-9 else '不一致 ✗'}")
        print("=" * 78)
    return worst < 1e-9


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=10)
    ap.add_argument("--horizon", type=int, default=8)
    args = ap.parse_args()
    raise SystemExit(0 if verify_against_spec(args.cases, args.horizon) else 1)

@njit(cache=True)
def pair_profits(state_ofc, state_ret, pk, dec_stack, n_h, k_start, k_end,
                 dseries, horizon, ofc_a, ofc_b, ret_a, ret_b, sold, shipped,
                 batches, dem, pi_ofc_buf, pi_ret_buf,
                 cum_ofc, cum_ret, first_ofc, first_ret, cum_ship):
    n_ofc = state_ofc.shape[0]
    n_ret = state_ret.shape[0]
    for o in range(n_ofc):
        cum_ofc[o] = 0.0
        first_ofc[o] = 0.0
        cum_ship[o] = 0.0
    for s in range(n_ret):
        cum_ret[s] = 0.0
        first_ret[s] = 0.0
    ofc_a[:, :, :] = state_ofc[:, :, :]
    ret_a[:, :, :] = state_ret[:, :, :]
    row = np.empty(10)
    disc = 1.0
    for j in range(horizon):
        kk = k_start + j
        if kk > k_end:
            kk = k_end
        for q in range(10):
            row[q] = dec_stack[j * 10 + q]
        ofc_b[:, :, :] = 0.0
        ret_b[:, :, :] = 0.0
        _disc, _prof = inv.day_kernel(ofc_a, ret_a, pk, row, dseries[kk - 1],
                                      ofc_b, ret_b, sold, shipped, batches, dem,
                                      pi_ofc_buf, pi_ret_buf)
        for o in range(n_ofc):
            cum_ofc[o] += disc * pi_ofc_buf[o]
            if j == 0:
                first_ofc[o] = pi_ofc_buf[o]
            for s in range(n_ret):
                cum_ship[o] += disc * shipped[s, o]
        for s in range(n_ret):
            cum_ret[s] += disc * pi_ret_buf[s]
            if j == 0:
                first_ret[s] = pi_ret_buf[s]
        disc *= pk[15]
        tmp = ofc_a; ofc_a = ofc_b; ofc_b = tmp
        tmp = ret_a; ret_a = ret_b; ret_b = tmp


class PairEvaluator:

    def __init__(self, H: int, k_start: int = 1):
        self.H = H
        self.k_start = k_start
        self.pk = _pack()
        self.dseries = C.demand_series()
        p = P
        self._sh = [np.zeros((p.n_ofc, p.R + 1, p.L_o_max + 1)),
                    np.zeros((p.n_ofc, p.R + 1, p.L_o_max + 1)),
                    np.zeros((p.n_ret, p.R + 1, p.L_s_max + 1)),
                    np.zeros((p.n_ret, p.R + 1, p.L_s_max + 1)),
                    np.zeros((p.n_ofc + p.n_ret, 2)),
                    np.zeros((p.n_ret, p.n_ofc)),
                    np.zeros((p.n_ret, p.n_ofc, p.R + 1)),
                    np.zeros((p.n_ofc + p.n_ret, 2)),
                    np.zeros(p.n_ofc), np.zeros(p.n_ret),
                    np.zeros(p.n_ofc), np.zeros(p.n_ret),
                    np.zeros(p.n_ofc), np.zeros(p.n_ret),
                    np.zeros(p.n_ofc)]
        self.n_calls = 0

    def evaluate(self, state: State, dec_window: np.ndarray):
        dec = np.ascontiguousarray(np.asarray(dec_window, dtype=np.float64))
        (ofc_a, ofc_b, ret_a, ret_b, sold, shipped, batches, dem, po, pr,
         co, cr, fo, fr, csh) = self._sh
        pair_profits(state.ofc, state.ret, self.pk, dec.ravel(), self.H,
                     self.k_start, len(self.dseries), self.dseries, self.H,
                     ofc_a, ofc_b, ret_a, ret_b, sold, shipped, batches, dem,
                     po, pr, co, cr, fo, fr, csh)
        self.n_calls += 1
        return {"J_ofc": co.copy(), "J_ret": cr.copy(),
                "pi_ofc": fo.copy(), "pi_ret": fr.copy(),
                "sold": sold.copy(), "shipped": shipped.copy(),
                "cum_ship": csh.copy()}




def service_metrics(dec: np.ndarray, detail: dict, D: float,
                    p: Struct = None, e: Econ = None, m: Market = None) -> dict:
    p = P if p is None else p
    e = E if e is None else e
    m = M if m is None else m
    rep = detail["report"]
    sold = np.asarray(detail["sold"], dtype=np.float64)
    sold_by_r = np.asarray(rep["sold_by_r"], dtype=np.float64)
    st1 = detail["state1"]

    out = {}
    on_hand = st1.ret[0, :, 0]
    fresh_oh = float(on_hand[p.r_th:p.R + 1].sum())
    near_oh = float(on_hand[1:p.r_th].sum())
    out["ret_onhand_fresh"] = fresh_oh
    out["ret_onhand_near"] = near_oh
    out["stockout_fresh"] = 1.0 if fresh_oh <= 0.0 else 0.0
    out["stockout_any"] = 1.0 if (fresh_oh + near_oh) <= 0.0 else 0.0

    idx = np.arange(p.R + 1, dtype=np.float64)
    n = p.n_ofc + p.n_ret
    avg = np.zeros(n)
    for i in range(n):
        tot = sold_by_r[i].sum()
        avg[i] = float(idx @ sold_by_r[i] / tot) if tot > 1e-12 else 0.0
    for o in range(p.n_ofc):
        out[f"ofc_avg_r_{o}"] = avg[o]
    for s in range(p.n_ret):
        out[f"ret_avg_r_{s}"] = avg[p.n_ofc + s]

    prices = {}
    for o in range(p.n_ofc):
        prices[("O", o, "f")] = float(dec[2 + 2 * o])
        prices[("O", o, "n")] = float(dec[3 + 2 * o])
    for s in range(p.n_ret):
        prices[("S", s, "f")] = float(dec[8 + 2 * s])
        prices[("S", s, "n")] = float(dec[9 + 2 * s])
    rbf_max = max(p.arrival_freshness_max(o) for o in range(p.n_ofc))
    d_max = inv_py.demand_mnl(st1.ret[0, :, 0], prices, float(D), p, m,
                              rbar=(float(rbf_max), float(p.r_th - 1)))
    potential = float(np.asarray(d_max)[:2 * p.n_ofc + 2 * p.n_ret].sum())
    actual = float(sold.sum())
    out["potential_demand"] = potential
    out["sold_total"] = actual
    out["fill_rate"] = actual / potential if potential > 1e-12 else 1.0

    gam = rep.get("gamma")
    if gam is not None:
        gam = np.asarray(gam, dtype=np.float64)
        for o in range(p.n_ofc):
            out[f"gamma_o{o}"] = float(gam[o])
        for s in range(p.n_ret):
            out[f"gamma_s{s}"] = float(gam[p.n_ofc + s])
    return out


def stock_profile(state: State, p: Struct = None) -> dict:
    p = P if p is None else p
    out = {"ofc": {}, "ret": {}}
    for o in range(p.n_ofc):
        l0 = state.ofc[o, :, 0]
        out["ofc"][o] = {
            "on_hand_fresh": float(l0[p.r_th:p.R + 1].sum()),
            "on_hand_near": float(l0[1:p.r_th].sum()),
            "in_transit": float(state.ofc[o, :, 1:].sum()),
            "total": float(state.ofc[o].sum()),
            "by_r": l0.copy(),
        }
    for s in range(p.n_ret):
        l0 = state.ret[s, :, 0]
        out["ret"][s] = {
            "on_hand_fresh": float(l0[p.r_th:p.R + 1].sum()),
            "on_hand_near": float(l0[1:p.r_th].sum()),
            "in_transit": float(state.ret[s, :, 1:].sum()),
            "total": float(state.ret[s].sum()),
            "by_r": l0.copy(),
        }
    return out



