# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")


from typing import Dict, Tuple

import numpy as np

import config as C
import initial_state as ist
from config import P, E, M, Struct, Econ, Market, TOL
from initial_state import State

FRESH, NEAR = 0, 1
FEFO, LEFO = 0, 1
PRINT_NONE, PRINT_SUMMARY, PRINT_FULL = 0, 1, 2


def stage1_advance_one_node(X: np.ndarray, R: int, Lmax: int,
                            out: np.ndarray = None) -> np.ndarray:
    if out is None:
        out = np.zeros_like(X)
    else:
        out.fill(0.0)
    for r in range(1, R):
        out[r, 0] = X[r + 1, 0] + X[r + 1, 1]
    for l in range(1, Lmax):
        for r in range(1, R):
            out[r, l] = X[r + 1, l + 1]
    return out


def stage1(st: State, p: Struct = None, out: State = None,
           report: dict = None) -> Tuple[State, float]:
    p = P if p is None else p
    if out is None:
        out = ist.build_state(p)

    disc = 0.0
    disc_detail = {}
    for o in range(p.n_ofc):
        d = float(st.ofc[o, 1, :p.L_o[o] + 1].sum())
        disc += d
        disc_detail[f"OFC{o}"] = d
        stage1_advance_one_node(st.ofc[o], p.R, p.L_o[o], out.ofc[o])
    for s in range(p.n_ret):
        d = float(st.ret[s, 1, :].sum())
        disc += d
        disc_detail[f"零售商{s}"] = d
        stage1_advance_one_node(st.ret[s], p.R, p.L_s_max, out.ret[s])

    if report is not None:
        report["discard"] = disc
        report["discard_detail"] = disc_detail
    return out, disc


def confirm_supplier(p: Struct, ofc_request: np.ndarray) -> np.ndarray:
    req = np.asarray(ofc_request, dtype=np.float64)
    tot = float(req.sum())
    if tot <= 0.0:
        return np.zeros_like(req)
    if tot <= p.Q_max:
        return req.copy()
    return req * (p.Q_max / tot)


def shipping_capacity(st1: State, o: int, s: int, p: Struct = None) -> float:
    p = P if p is None else p
    rmin = p.R_min(o)
    return float(st1.ofc[o, rmin:, 0].sum())


def pick_batches(stock_col: np.ndarray, need: float, r_min: int, strategy: int,
                 R: int) -> Tuple[np.ndarray, np.ndarray, float]:
    new_col = stock_col.copy()
    delta = np.zeros(R + 1, dtype=np.float64)
    remaining = float(need)
    order = range(r_min, R + 1) if strategy == FEFO else range(R, r_min - 1, -1)
    for r in order:
        if remaining <= 0.0:
            break
        take = min(remaining, new_col[r])
        delta[r] = take
        new_col[r] -= take
        remaining -= take
    return new_col, delta, remaining


def stage2(st1: State, dec: np.ndarray, p: Struct = None,
           report: dict = None) -> Tuple[State, np.ndarray, Dict]:
    p = P if p is None else p
    st2 = st1.copy()

    conf = confirm_supplier(p, np.array([dec[0], dec[1]]))
    for o in range(p.n_ofc):
        if conf[o] > 0:
            st2.ofc[o, p.R, p.L_o[o]] += conf[o]

    shipped = np.zeros((p.n_ret, p.n_ofc))
    batches: Dict[Tuple[int, int], np.ndarray] = {}
    cap_log = {}
    for o in range(p.n_ofc):
        for s in range(p.n_ret):
            need = float(dec[6 + o])
            cap = shipping_capacity(st2, o, s, p)
            cap_log[(o, s)] = cap
            ship = min(need, cap)
            col, delta, short = pick_batches(st2.ofc[o, :, 0], ship,
                                             p.R_min(o), p.strategy[o], p.R)
            st2.ofc[o, :, 0] = col
            st2.ret[s, :, p.L_os[o]] += delta
            shipped[s, o] = ship - short
            batches[(o, s)] = delta

    if report is not None:
        report["ofc_confirmed"] = conf
        report["shipped"] = shipped
        report["batches"] = batches
        report["cap"] = cap_log
    return st2, shipped, batches


def shelf_freshness(on_hand: np.ndarray, p: Struct = None) -> Tuple[float, float]:
    p = P if p is None else p
    fresh = on_hand[p.r_th:p.R + 1]
    near = on_hand[1:p.r_th]
    sf, sn = float(fresh.sum()), float(near.sum())
    if sf > C.EPS:
        rbf = float(np.dot(np.arange(p.r_th, p.R + 1), fresh) / sf)
    else:
        rbf = float(p.r_th)
    if sn > C.EPS:
        rbn = float(np.dot(np.arange(1, p.r_th), near) / sn)
    else:
        rbn = 1.0
    return rbf, rbn


def demand_mnl(on_hand: np.ndarray, prices: Dict, D: float,
               p: Struct = None, m: Market = None,
               report: dict = None, rbar: Tuple[float, float] = None
               ) -> np.ndarray:
    p = P if p is None else p
    m = M if m is None else m
    rbf, rbn = shelf_freshness(on_hand, p) if rbar is None else rbar

    U = np.zeros(2 * p.n_ofc + 3)
    for o in range(p.n_ofc):
        U[o] = m.aF_o[o] - m.bF_o * prices[("O", o, "f")]
        U[p.n_ofc + o] = m.aN_o[o] - m.bN_o * prices[("O", o, "n")]
    U[2 * p.n_ofc] = m.aF_s + m.lam * rbf - m.bF_s * prices[("S", 0, "f")]
    U[2 * p.n_ofc + 1] = m.aN_s + m.lam * rbn - m.bN_s * prices[("S", 0, "n")]
    U[2 * p.n_ofc + 2] = 0.0

    umax = float(U.max())
    e = np.exp(U - umax)
    Phi = float(e.sum())
    d = D * e / Phi

    gam = np.empty(p.n_ofc + p.n_ret)
    for o in range(p.n_ofc):
        x = float(np.clip(U[p.n_ofc + o] - U[o], -700.0, 700.0))
        gam[o] = 1.0 / (1.0 + np.exp(x))
    for s in range(p.n_ret):
        x = float(np.clip(U[2 * p.n_ofc + 1] - U[2 * p.n_ofc], -700.0, 700.0))
        gam[p.n_ofc + s] = 1.0 / (1.0 + np.exp(x))

    if report is not None:
        report["rbar"] = (rbf, rbn)
        report["U"] = U
        report["expU"] = e
        report["Phi"] = Phi
        report["demand"] = d
        report["gamma"] = gam
        report["outside"] = float(D) * e[2 * p.n_ofc + 2] / Phi
    return d


def sell_grade(stock_col: np.ndarray, demand: float, r_lo: int, r_hi: int,
               by_r: np.ndarray = None) -> Tuple[np.ndarray, float]:
    new_col = stock_col.copy()
    remaining = float(demand)
    for r in range(r_hi, r_lo - 1, -1):
        if remaining <= 0.0:
            break
        take = min(remaining, new_col[r])
        new_col[r] -= take
        remaining -= take
        if by_r is not None:
            by_r[r] += take
    return new_col, float(demand) - remaining


def stage3(st2: State, d: np.ndarray, p: Struct = None,
           report: dict = None) -> Tuple[State, np.ndarray]:
    p = P if p is None else p
    st3 = st2.copy()
    n = p.n_ofc + p.n_ret
    sold = np.zeros((n, 2))
    sold_by_r = np.zeros((n, p.R + 1))
    detail = {}
    for o in range(p.n_ofc):
        col, q_f = sell_grade(st3.ofc[o, :, 0], d[o], p.r_th, p.R, sold_by_r[o])
        col, q_n = sell_grade(col, d[p.n_ofc + o], 1, p.r_th - 1, sold_by_r[o])
        st3.ofc[o, :, 0] = col
        sold[o, 0], sold[o, 1] = q_f, q_n
        detail[f"OFC{o}"] = (q_f, q_n)
    for s in range(p.n_ret):
        i = p.n_ofc + s
        col, q_f = sell_grade(st3.ret[s, :, 0], d[2 * p.n_ofc], p.r_th, p.R,
                              sold_by_r[i])
        col, q_n = sell_grade(col, d[2 * p.n_ofc + 1], 1, p.r_th - 1,
                              sold_by_r[i])
        st3.ret[s, :, 0] = col
        sold[i, 0], sold[i, 1] = q_f, q_n
        detail[f"零售商{s}"] = (q_f, q_n)
    if report is not None:
        report["sold"] = sold
        report["sold_detail"] = detail
        report["sold_by_r"] = sold_by_r
    return st3, sold


def settle(st3: State, sold: np.ndarray, conf: np.ndarray, shipped: np.ndarray,
           dec: np.ndarray, p: Struct = None, e: Econ = None,
           report: dict = None) -> dict:
    p = P if p is None else p
    e = E if e is None else e
    out = {"ofc": {}, "ret": {}, "total": 0.0}
    c_ts = [C.c_T_s(o, p, e) for o in range(p.n_ofc)]

    for o in range(p.n_ofc):
        hold = float(st3.ofc[o, 1:p.R + 1, 0].sum())
        revenue = dec[2 + 2 * o] * sold[o, 0] + dec[3 + 2 * o] * sold[o, 1]
        proc = e.c_R * conf[o]
        freight = e.c_T_o * conf[o]
        op = e.c_o * (sold[o, 0] + sold[o, 1])
        out["ofc"][o] = {"online_revenue": revenue, "procurement": proc,
                         "freight": freight,
                         "operating": op, "holding": e.h * hold,
                         "profit": revenue - proc - freight - op - e.h * hold}
    for s in range(p.n_ret):
        i = p.n_ofc + s
        hold = float(st3.ret[s, 1:p.R + 1, 0].sum())
        revenue = dec[8] * sold[i, 0] + dec[9] * sold[i, 1]
        freight = float(sum(c_ts[o] * shipped[s, o] for o in range(p.n_ofc)))
        op = e.c_s * (sold[i, 0] + sold[i, 1])
        out["ret"][s] = {"store_revenue": revenue, "freight": freight,
                         "operating": op, "holding": e.h * hold,
                         "profit": revenue - freight - op - e.h * hold}
    out["total"] = (sum(v["profit"] for v in out["ofc"].values())
                    + sum(v["profit"] for v in out["ret"].values()))
    if report is not None:
        report["profit"] = out
    return out


def run_day(st: State, dec: np.ndarray, D: float, p: Struct = None,
            e: Econ = None, m: Market = None, print_level: int = PRINT_NONE
            ) -> dict:
    p = P if p is None else p
    e = E if e is None else e
    m = M if m is None else m
    rep: dict = {}

    if print_level >= PRINT_FULL:
        print("\n" + "=" * 78)
        print(f"【单日运行】D(k) = {D:.4f}")
        print("=" * 78)
        ist.print_state(st, p, title="阶段 0：当日起始状态 X(k^0)", indent="")

    st1, disc = stage1(st, p, report=rep)
    if print_level >= PRINT_SUMMARY:
        detail = "，".join(f"{k}={v:.2f}" for k, v in rep["discard_detail"].items())
        print(f"\n[阶段 1] 自然时间推进：当日报废 {disc:.4f}（{detail}）")
    if print_level >= PRINT_FULL:
        print("  规则：在库与在途的 r 减 1；在途的 l 减 1；l:1→0 到货入库；r→0 报废")
        ist.print_state(st1, p, title="阶段 1 后 X(k^1)", indent="  ")

    st2, shipped, batches = stage2(st1, dec, p, report=rep)
    if print_level >= PRINT_SUMMARY:
        print(f"\n[阶段 2] 订购、定价与发货")
        for o in range(p.n_ofc):
            print(f"  供应商→OFC{o}: û={dec[o]:.4f}, 确认 u={rep['ofc_confirmed'][o]:.4f}"
                  f"（受 Q_max={p.Q_max} 约束），注入 (r={p.R}, l={p.L_o[o]})")
        for o in range(p.n_ofc):
            name = "FEFO(先到期先出)" if p.strategy[o] == FEFO else "LEFO(后到期先出)"
            cap = rep["cap"][(o, 0)]
            print(f"  OFC{o}→零售商: 策略={name}, û={dec[6 + o]:.4f}, Cap={cap:.4f}, "
                  f"实发={shipped[0, o]:.4f}")
    if print_level >= PRINT_FULL:
        print("  Cap 的构成（r >= R_min 的在库量）：")
        for o in range(p.n_ofc):
            rmin = p.R_min(o)
            col = st2.ofc[o, :, 0]
            print(f"    OFC{o}: R_min={rmin}, 阶段1后在库 "
                  f"{np.round(st1.ofc[o, :, 0], 2).tolist()}")
        print("  批次明细 Δ_r（各鲜度档实际发出量）：")
        for (o, s), dl in batches.items():
            got = {int(r): round(float(v), 4) for r, v in enumerate(dl) if v > TOL}
            print(f"    OFC{o}→零售商{s}: {got if got else '无'}")
        ist.print_state(st2, p, title="阶段 2 后 X(k^2)", indent="  ")

    prices = {("O", o, "f"): dec[2 + 2 * o] for o in range(p.n_ofc)}
    for o in range(p.n_ofc):
        prices[("O", o, "n")] = dec[3 + 2 * o]
    prices[("S", 0, "f")] = dec[8]
    prices[("S", 0, "n")] = dec[9]
    d = demand_mnl(st1.ret[0, :, 0], prices, D, p, m, report=rep)

    if print_level >= PRINT_SUMMARY:
        rbf, rbn = rep["rbar"]
        print(f"\n[需求] 货架鲜度 r̄_f={rbf:.4f}, r̄_n={rbn:.4f}（基于阶段1后在库列）")
        print(f"  Φ={rep['Phi']:.4f}（含外部选项 1）, 退出市场={rep['outside']:.4f}"
              f" / D={D:.2f}")
    if print_level >= PRINT_FULL:
        print("  逐选项效用（U = 基础吸引力 + 新鲜度项 − 价格项）：")
        for o in range(p.n_ofc):
            print(f"    线上OFC{o} 新鲜: U={rep['U'][o]:+.4f}, expU={rep['expU'][o]:.4f}, "
                  f"d={d[o]:.4f}")
        for o in range(p.n_ofc):
            print(f"    线上OFC{o} 临期: U={rep['U'][p.n_ofc + o]:+.4f}, "
                  f"expU={rep['expU'][p.n_ofc + o]:.4f}, d={d[p.n_ofc + o]:.4f}")
        print(f"    零售商 新鲜: U={rep['U'][2*p.n_ofc]:+.4f}, "
              f"expU={rep['expU'][2*p.n_ofc]:.4f}, d={d[2*p.n_ofc]:.4f}")
        print(f"    零售商 临期: U={rep['U'][2*p.n_ofc+1]:+.4f}, "
              f"expU={rep['expU'][2*p.n_ofc+1]:.4f}, d={d[2*p.n_ofc+1]:.4f}")
        print(f"    不购买  : U=0（规范化为1）, expU={rep['expU'][2*p.n_ofc+2]:.4f}")

    st3, sold = stage3(st2, d, p, report=rep)
    if print_level >= PRINT_SUMMARY:
        print(f"\n[阶段 3] 销售：")
        for k, (qf, qn) in rep["sold_detail"].items():
            print(f"  {k}: 新鲜 {qf:.4f}, 临期 {qn:.4f}")
    if print_level >= PRINT_FULL:
        print("  档位内扣减顺序：从 r=R 向下（最鲜优先）")
        ist.print_state(st3, p, title="阶段 3 后 X(k^3)（即次日初值）", indent="  ")

    prof = settle(st3, sold, rep["ofc_confirmed"], shipped, dec, p, e, report=rep)
    if print_level >= PRINT_SUMMARY:
        print(f"\n[结算] 发货即结算（决策与结算同日）：")
        for o in range(p.n_ofc):
            r = prof["ofc"][o]
            print(f"  Π^OFC{o}: 线上收入 {r['online_revenue']:9.4f} "
                  f"− 采购 {r['procurement']:9.4f} − 运营 {r['operating']:8.4f} "
                  f"− 仓储 {r['holding']:8.4f} = {r['profit']:10.4f}")
        for s in range(p.n_ret):
            r = prof["ret"][s]
            print(f"  Π^零售商{s}: 线下收入 {r['store_revenue']:9.4f} "
                  f"− 运营 {r['operating']:8.4f} − 仓储 {r['holding']:8.4f} "
                  f"= {r['profit']:10.4f}")
        print(f"  Π_total = {prof['total']:.4f}")

    pi_ofc = np.array([prof["ofc"][o]["profit"] for o in range(p.n_ofc)])
    pi_ret = np.array([prof["ret"][s]["profit"] for s in range(p.n_ret)])
    return {"state3": st3, "state1": st1, "state2": st2, "discarded": disc,
            "sold": sold, "shipped": shipped, "batches": batches, "demand": d,
            "rbar": rep["rbar"], "profit": prof, "ofc_confirmed": rep["ofc_confirmed"],
            "pi_ofc": pi_ofc, "pi_ret": pi_ret,
            "total": prof["total"], "report": rep}


def verify_kernel(n_days: int = 12, seed: int = 7, verbose: bool = True) -> bool:
    import inventory_dynamics as kern

    p, e, m = P, E, M
    rng = np.random.default_rng(seed)
    pk = kern.Pack.build().as_tuple()
    ws = kern.WS()
    st_spec = ist.initial_state()
    st_kern = ist.initial_state()
    worst = 0.0
    if verbose:
        print("=" * 78)
        print(f"逐位比对：可读版 vs 编译内核（{n_days} 组随机决策）")
        print("=" * 78)
    for k in range(n_days):
        dec = np.array([
            rng.uniform(0, p.Q_max), rng.uniform(0, p.Q_max),
            e.p_online_floor + rng.uniform(0, 10), e.p_online_floor + rng.uniform(0, 6),
            e.p_online_floor + rng.uniform(0, 10), e.p_online_floor + rng.uniform(0, 6),
            rng.uniform(0, 30), rng.uniform(0, 30),
            e.p_store_floor + rng.uniform(0, 14), e.p_store_floor + rng.uniform(0, 10)])
        D = float(rng.uniform(50, 150))
        r_spec = run_day(st_spec, dec, D)
        ws.load(st_kern)
        disc_k, prof_k = ws.step(pk, dec, D)
        ks = ws.state()
        d = max(abs(r_spec["total"] - prof_k),
                abs(r_spec["discarded"] - disc_k),
                float(np.abs(r_spec["state3"].ofc - ks.ofc).max()),
                float(np.abs(r_spec["state3"].ret - ks.ret).max()),
                float(np.abs(r_spec["sold"] - ws.sold).max()))
        worst = max(worst, d)
        if verbose:
            print(f"  第{k+1:>2}组: 链利润 规格={r_spec['total']:>12.6f} "
                  f"内核={prof_k:>12.6f}  最大差={d:.3e}")
        st_spec = r_spec["state3"]
        st_kern = ks.copy()
    if verbose:
        print("-" * 78)
        print(f"最大绝对差 = {worst:.3e}  ->  "
              f"{'逐位一致 ✓' if worst < 1e-9 else '不一致 ✗（禁止继续！）'}")
        print("=" * 78)
    return worst < 1e-9


def demo(days: int = 3, print_level: int = PRINT_FULL,
         decisions: np.ndarray = None) -> None:
    p, e, m = P, E, M
    st = ist.initial_state()
    ds = C.demand_series()
    if decisions is None:
        decisions = np.array([
            30.0, 30.0,
            e.p_online_floor + 4.0, e.p_online_floor + 1.5,
            e.p_online_floor + 4.0, e.p_online_floor + 1.5,
            10.0, 10.0,
            e.p_store_floor + 6.0, e.p_store_floor + 2.0])

    print("=" * 78)
    print("单日三阶段动力学演示（可读版）")
    print("=" * 78)
    print(f"R={p.R}, r_th={p.r_th}, r_min={p.r_min}, Q_max={p.Q_max}")
    print(f"L_o={p.L_o}, L_os={p.L_os}, strategy={p.strategy} (0=FEFO, 1=LEFO)")
    print(f"R_min={[p.R_min(o) for o in range(p.n_ofc)]}, "
          f"到店鲜度上限={[p.arrival_freshness_max(o) for o in range(p.n_ofc)]}")
    print(f"成本: c_R={e.c_R}, c_o={e.c_o}, c_s={e.c_s}, h={e.h}, delta={e.delta}")
    print(f"决策行: {np.round(decisions, 3).tolist()}")

    cum = 0.0
    for k in range(1, days + 1):
        print("\n" + "#" * 78)
        print(f"# 第 {k} 天（D(k)={ds[k-1]:.4f}）")
        print("#" * 78)
        r = run_day(st, decisions, ds[k - 1], print_level=print_level)
        cum += r["total"]
        print(f"\n>>> 第 {k} 天链利润 = {r['total']:.4f}，累计 = {cum:.4f}")
        st = r["state3"]


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--print", dest="print_level", type=int, default=2,
                    choices=[0, 1, 2])
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--verify-days", type=int, default=12)
    args = ap.parse_args(argv)

    if args.verify:
        return 0 if verify_kernel(n_days=args.verify_days) else 1
    demo(days=args.days, print_level=args.print_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())