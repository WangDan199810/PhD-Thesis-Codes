# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")


import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

_PURGE = ("config", "initial_state", "inventory_dynamics",
          "inventory_dynamics_py", "softplus", "demand_profit",
          "centralized_benchmark")

SLOT = {"u_ofc": (0, 1), "p_f_online": (2, 4), "p_n_online": (3, 5),
        "u_ret_order": (6, 7), "p_f_store": 8, "p_n_store": 9}


def run_case(args):
    for m in _PURGE:
        sys.modules.pop(m, None)
    import config as C
    C.P = C.P.__class__(**{**C.P.__dict__,
                           "Q_max": float(args.qmax),
                           "L_o": tuple(args.L_o),
                           "L_os": tuple(args.L_os),
                           "strategy": tuple(args.strategy)})
    C.S = C.S.__class__(**{**C.S.__dict__, "K": args.K, "H": args.H,
                           "demand_shape": args.shape})
    C.I = C.I.__class__(**{**C.I.__dict__, "mode": "paper", "scale": 1.0,
                           "pipeline": True})
    if args.price_ceil is not None:
        C.PRICE_CEIL = float(args.price_ceil)
    if args.validate is not None:
        C.VALIDATE_EVERY_DAY = bool(args.validate)
    if getattr(args, "burn_in", None) is not None or getattr(args, "tail", None) is not None:
        C.S = C.S.__class__(**{**C.S.__dict__,
                               "burn_in": (C.S.burn_in if args.burn_in is None
                                           else args.burn_in),
                               "tail": (C.S.tail if args.tail is None
                                        else args.tail)})
    C.QUANTITY_CEIL = None
    C.RET_ORDER_CEIL = None
    import demand_profit as dp
    dp._PACK_CACHE.clear()
    import centralized_benchmark as cb
    cb.P, cb.E, cb.M, cb.S = C.P, C.E, C.M, C.S
    cb.DIM_DAY = dp.DIM_DAY
    t0 = time.time()
    recs, pi = cb.run(global_algo=args.algo, refine=args.refine,
                      budget=args.budget, popsize=args.popsize, seed=args.seed,
                      verbose=False, maxiter_powell=args.maxiter_powell,
                      maxiter_nm=args.maxiter_nm, verify=True)
    return recs, pi, time.time() - t0, C, cb


def analyse(recs, pi, C, cb, secs, args, npz_extra=None) -> dict:
    P, E, M, S = C.P, C.E, C.M, C.S
    p_, r_ = P.n_ofc, P.n_ret
    K = len(recs)
    lo, hi = C.analysis_window()
    idx = np.arange(lo - 1, hi)
    W = len(idx)
    m = lambda a: float(np.mean(np.asarray(a)[idx]))
    m1 = lambda a: np.atleast_1d(
        np.mean(np.asarray(a)[idx].reshape(W, -1), axis=0))
    hmax = lambda a: float(np.asarray(a)[idx].max())
    dsum = lambda a: np.asarray(a).reshape(len(a), -1).sum(1)

    dec = np.array([r.dec for r in recs])
    shp = np.array([[r.shipped[s, o] for o in range(p_)]
                    for r in recs for s in range(r_)]).reshape(K, r_, p_)
    order = np.array([r.ofc_order for r in recs])
    D = np.array([r.D for r in recs])

    st1o = np.array([r.stages[2] for r in recs])
    st3o = np.array([r.stages[6] for r in recs])
    st3r = np.array([r.stages[7] for r in recs])
    cap = np.stack([[st1o[k, o, P.R_min(o):, 0].sum() for o in range(p_)]
                    for k in range(K)])

    q_ofc_f = np.array([[r.sold[o, 0] for o in range(p_)] for r in recs])
    q_ofc_n = np.array([[r.sold[o, 1] for o in range(p_)] for r in recs])
    q_ret_f = np.array([[r.sold[p_ + s, 0] for s in range(r_)] for r in recs])
    q_ret_n = np.array([[r.sold[p_ + s, 1] for s in range(r_)] for r in recs])

    oh_o = st3o[:, :, 1:P.R + 1, 0].sum(2)
    tr_o = st3o[:, :, :, 1:].sum((2, 3))
    oh_ret = st3r[:, :, 1:P.R + 1, 0].sum(2)
    tr_ret = st3r[:, :, :, 1:].sum((2, 3))
    fresh_o = st3o[:, :, P.r_th:P.R + 1, 0].sum(2)
    near_o = st3o[:, :, 1:P.r_th, 0].sum(2)
    fresh_ret = st3r[:, :, P.r_th:P.R + 1, 0].sum(2)
    near_ret = st3r[:, :, 1:P.r_th, 0].sum(2)

    rev_o = np.array([[r.pl["ofc"][o]["online_revenue"] for o in range(p_)]
                      for r in recs])
    proc_o = np.array([[r.pl["ofc"][o]["procurement"] for o in range(p_)]
                       for r in recs])
    frt_o = np.array([[r.pl["ofc"][o]["freight"] for o in range(p_)]
                      for r in recs])
    op_o = np.array([[r.pl["ofc"][o]["operating"] for o in range(p_)]
                     for r in recs])
    hold_o = np.array([[r.pl["ofc"][o]["holding"] for o in range(p_)]
                       for r in recs])
    prof_o = np.array([[r.pl["ofc"][o]["profit"] for o in range(p_)]
                       for r in recs])
    rev_ret = np.array([[r.pl["ret"][s]["store_revenue"] for s in range(r_)]
                        for r in recs])
    frt_ret = np.array([[r.pl["ret"][s]["freight"] for s in range(r_)]
                        for r in recs])
    op_ret = np.array([[r.pl["ret"][s]["operating"] for s in range(r_)]
                       for r in recs])
    hold_ret = np.array([[r.pl["ret"][s]["holding"] for s in range(r_)]
                         for r in recs])
    prof_ret = np.array([[r.pl["ret"][s]["profit"] for s in range(r_)]
                         for r in recs])
    profit = np.array([r.profit for r in recs])
    spoil_o = np.array([r.spill["ofc"] for r in recs]).reshape(K, p_)
    spoil_ret = np.array([r.spill["ret"] for r in recs]).reshape(K, r_)

    w = C.w_transfer_all(P, E)
    whole_rev = np.array([[float(w[o] * shp[r, 0, o]) for o in range(p_)]
                          for r in range(K)])
    purchase = np.array([[float(np.dot(w, shp[r, s, :])) for s in range(r_)]
                         for r in range(K)])
    prof_o_node = prof_o + whole_rev
    prof_ret_node = prof_ret - purchase

    assert whole_rev.shape == prof_o.shape == (K, p_), \
        f"whole_rev/prof_o 形状错误：{whole_rev.shape} / {prof_o.shape}"
    assert purchase.shape == prof_ret.shape == (K, r_), \
        f"purchase/prof_ret 形状错误：{purchase.shape} / {prof_ret.shape}"
    assert prof_o_node.shape == (K, p_) and prof_ret_node.shape == (K, r_), \
        f"节点口径利润形状错误：{prof_o_node.shape} / {prof_ret_node.shape}"

    met = lambda key: np.array([float(r.metrics[key]) for r in recs])

    cR, cTs = E.c_R, np.array(C.c_T_s_all(P, E))
    ofc_ul = {"f": dec[:, 2] - (cR + E.c_T_o + E.c_o),
              "n": dec[:, 3] - (cR + E.c_T_o + E.c_o),
              "f2": dec[:, 4] - (cR + E.c_T_o + E.c_o),
              "n2": dec[:, 5] - (cR + E.c_T_o + E.c_o)}
    ret_ul = {"f": dec[:, 8] - (w[0] + cTs[0]) - E.c_s,
              "n": dec[:, 9] - (w[0] + cTs[0]) - E.c_s,
              "f_II": dec[:, 8] - (w[1] + cTs[1]) - E.c_s,
              "n_II": dec[:, 9] - (w[1] + cTs[1]) - E.c_s}

    on_sold = q_ofc_f.sum(1) + q_ofc_n.sum(1)
    off_sold = q_ret_f.sum(1) + q_ret_n.sum(1)

    ne = npz_extra or {}
    out = {
        "K": K, "H": S.H, "window": (lo, hi), "W": W,
        "qmax": P.Q_max, "L_o": tuple(P.L_o), "L_os": tuple(P.L_os),
        "strategy": tuple(P.strategy), "shape": S.demand_shape,
        "secs": secs, "pi_c": float(pi),
        "D_bar": m(D), "profit_bar": m(profit), "profit_sum": m(profit) * W,
        "u_ofc_dec": m1(dec[:, 0:2]),
        "u_ret_dec": m1(dec[:, 6:8]),
        "p_f_online": m1(dec[:, [2, 4]]), "p_n_online": m1(dec[:, [3, 5]]),
        "p_f_store": m(dec[:, 8]), "p_n_store": m(dec[:, 9]),
        "u_ofc_real": m1(order), "ship": m1(shp[:, 0, :]),
        "q_ofc_f": m1(q_ofc_f), "q_ofc_n": m1(q_ofc_n),
        "q_ret_f": float(m(q_ret_f[:, 0])), "q_ret_n": float(m(q_ret_n[:, 0])),
        "oh_o": m1(oh_o), "tr_o": m1(tr_o),
        "oh_ret": float(m(oh_ret[:, 0])), "tr_ret": float(m(tr_ret[:, 0])),
        "fresh_o": m1(fresh_o), "near_o": m1(near_o),
        "fresh_ret": float(m(fresh_ret[:, 0])),
        "near_ret": float(m(near_ret[:, 0])),
        "rev_o": m1(rev_o), "proc_o": m1(proc_o), "frt_o": m1(frt_o),
        "op_o": m1(op_o), "hold_o": m1(hold_o), "prof_o": m1(prof_o),
        "rev_ret": float(m(rev_ret[:, 0])), "frt_ret": float(m(frt_ret[:, 0])),
        "op_ret": float(m(op_ret[:, 0])), "hold_ret": float(m(hold_ret[:, 0])),
        "prof_ret": float(m(prof_ret[:, 0])),
        "whole_rev": m1(whole_rev), "purchase": float(m(purchase[:, 0])),
        "prof_o_node": m1(prof_o_node),
        "prof_ret_node": float(m(prof_ret_node[:, 0])),
        "spoil_o": m1(spoil_o), "spoil_ret": float(m(spoil_ret[:, 0])),
        "fill_rate": m(met("fill_rate")),
        "potential": m(met("potential_demand")),
        "sold_total": m(met("sold_total")),
        "stockout_fresh_days": int((met("stockout_fresh")[idx] > 0.5).sum()),
        "stockout_any_days": int((met("stockout_any")[idx] > 0.5).sum()),
        "ret_avg_r": float(m(met(f"ret_avg_r_{r_-1}"))),
        "ofc_avg_r": np.array([m(met(f"ofc_avg_r_{o}")) for o in range(p_)]),
        "gamma_o": np.array([m(met(f"gamma_o{o}")) for o in range(p_)]),
        "gamma_s": float(m(met(f"gamma_s{r_-1}"))),
        "ofc_ul": {k: float(m(v)) for k, v in ofc_ul.items()},
        "ret_ul": {k: float(m(v)) for k, v in ret_ul.items()},
        "cTs": cTs, "w": w,
        "on_sold": float(m(on_sold)), "off_sold": float(m(off_sold)),
        "off_share": float(m(off_sold) / max(m(on_sold) + m(off_sold), 1e-9)),
        "ship_share_I": float(m(shp[:, 0, 0]) /
                              max(m(shp[:, 0, :].sum(1)), 1e-9)),
        "series": {
            "k": np.arange(1, K + 1), "D": D,
            "p_f_store": dec[:, 8], "p_n_store": dec[:, 9],
            "p_f_I": dec[:, 2], "p_f_II": dec[:, 4],
            "u_ofc_I": dec[:, 0], "u_ofc_II": dec[:, 1],
            "order_I": order[:, 0], "order_II": order[:, 1],
            "ship_I": shp[:, 0, 0], "ship_II": shp[:, 0, 1],
            "oh_I": oh_o[:, 0], "oh_II": oh_o[:, 1],
            "tr_I": tr_o[:, 0], "tr_II": tr_o[:, 1],
            "oh_ret": oh_ret[:, 0], "tr_ret": tr_ret[:, 0],
            "fresh_ret": fresh_ret[:, 0], "near_ret": near_ret[:, 0],
            "profit": profit, "spoil": spoil_o.sum(1) + spoil_ret[:, 0],
            "fill": met("fill_rate"), "ravg": met(f"ret_avg_r_{r_-1}"),
        },
        "P": P, "E": E, "M": M, "S": S,
        "p_max_used": hmax(dec[:, [2, 3, 4, 5, 8, 9]]),
        "p_max_gap": float(C.PRICE_CEIL) - hmax(dec[:, [2, 3, 4, 5, 8, 9]]),
        "qmax_used": hmax(dsum(order)),
        "qmax_slack": float(P.Q_max) - hmax(dsum(order)),
        "qmax_bind_days": int((dsum(order)[idx] >= P.Q_max - 1e-6).sum()),
        "ret_ceil_slack": (float(C.ret_order_ceiling())
                           - hmax(dec[:, 6:8])),
        "cap_bind_days": int((np.abs(shp[:, 0, :] - dec[:, 6:8]) < 1e-6)
                             .any(1)[idx].sum()),
        "d_rev_o": rev_o, "d_proc_o": proc_o, "d_frt_o": frt_o,
        "d_op_o": op_o, "d_hold_o": hold_o, "d_prof_o": prof_o,
        "d_whole_rev": whole_rev, "d_rev_ret": rev_ret,
        "d_frt_ret": frt_ret, "d_op_ret": op_ret, "d_hold_ret": hold_ret,
        "d_prof_ret": prof_ret.ravel(), "d_purchase": purchase.ravel(),
        "d_profit": profit, "d_prof_o_node": prof_o_node,
        "d_prof_ret_node": prof_ret_node.ravel(),
        "d_cap": cap, "d_ship": shp[:, 0, :],
        "d_whole_rev_npz": ne.get("whole_rev", whole_rev),
        "d_prof_o_node_npz": ne.get("prof_o_node", prof_o_node),
        "d_prof_ret_node_npz": ne.get("prof_ret_node",
                                      prof_ret_node).ravel(),
        "d_purchase_npz": ne.get("purchase", purchase).ravel(),
        "K_scale": max(float(np.abs(profit).sum()), 1.0),
    }
    return out


def check_identities(a, price_ceil=None) -> list:
    P, E = a["P"], a["E"]
    pc = float(price_ceil if price_ceil is not None else 60.0)
    ks = a["K_scale"]
    tol = 1e-9 * ks
    ck = []

    r = a["d_profit"] - (a["d_prof_o"].sum(1) + a["d_prof_ret"])
    ck.append(("逐日链利润 = Σ 内核口径节点利润", float(np.abs(r).max()),
               tol, "abs"))
    r = (a["d_profit"] - (a["d_prof_o"] + a["d_whole_rev"]).sum(1)
         - (a["d_prof_ret"] - a["d_purchase"]))
    ck.append(("逐日链利润 = Σ 转移价口径节点利润", float(np.abs(r).max()),
               tol, "abs"))
    r = (a["d_rev_o"] - a["d_proc_o"] - a["d_frt_o"] - a["d_op_o"]
         - a["d_hold_o"] - a["d_prof_o"])
    ck.append(("OFC 收支恒等式", float(np.abs(r).max()), tol, "abs"))
    r = (a["d_rev_o"] + a["d_whole_rev"] - a["d_proc_o"] - a["d_frt_o"]
         - a["d_op_o"] - a["d_hold_o"] - a["d_prof_o_node"])
    ck.append(("OFC 节点利润 = 线上收入 + 批发收入 − 采购 − 干线运费 − 运营 − 仓储",
               float(np.abs(r).max()), tol, "abs"))
    r = ((a["d_prof_o_node"].sum(1) + a["d_prof_ret_node"]) - a["d_profit"])
    ck.append(("Σ 节点利润（转移价损益表）= 链利润",
               float(np.abs(r).max()), tol, "abs"))
    r = a["d_whole_rev"] - a["d_whole_rev_npz"]
    ck.append(("分析口径 w^o·u^(o,s) = npz 的 ofc_whole_rev",
               float(np.abs(r).max()), tol, "abs"))
    r = (a["d_prof_o"] + a["d_whole_rev"]) - a["d_prof_o_node"]
    ck.append(("OFC 节点利润 ≡ 内核利润 + w^o·u^(o,s)",
               float(np.abs(r).max()), tol, "abs"))
    r = (a["d_rev_ret"].ravel() - a["d_purchase"] - a["d_frt_ret"].ravel()
         - a["d_op_ret"].ravel() - a["d_hold_ret"].ravel()
         - (a["d_prof_ret"] - a["d_purchase"]))
    ck.append(("零售商收支恒等式（转移价口径）", float(np.abs(r).max()),
               tol, "abs"))
    r = ((a["d_prof_ret"] - a["d_purchase"]) - a["d_prof_ret_node"]).ravel()
    ck.append(("零售商节点利润 ≡ 内核利润 − Σ_o w^o·u^(o,s)",
               float(np.abs(r).max()), tol, "abs"))
    ck.append(("分析层 ofc_profit_node = npz 的 ofc_profit_node",
               float(np.abs(a["d_prof_o_node"]
                            - a["d_prof_o_node_npz"]).max()), tol, "abs"))
    ck.append(("分析层 ret_profit_node = npz 的 ret_profit_node",
               float(np.abs(a["d_prof_ret_node"]
                            - a["d_prof_ret_node_npz"]).max()), tol, "abs"))
    ck.append(("w^o = c_R + c_T^o", float(np.abs(a["w"] - E.w_floor).max()),
               1e-12, "abs"))
    pf = E.p_online_floor
    ck.append(("线上价格 >= c_R+c_T^o+c_o",
               float(min((a["p_f_online"] - pf).min(),
                         (a["p_n_online"] - pf).min())), 1e-9, "ge"))
    ck.append(("价格 <= p_max",
               float(pc - max(a["p_f_online"].max(), a["p_n_online"].max(),
                              a["p_f_store"], a["p_n_store"])), 1e-9, "ge"))
    ck.append(("新鲜价 >= 临期价（各节点）",
               float(min((a["p_f_online"] - a["p_n_online"]).min(),
                         a["p_f_store"] - a["p_n_store"])), 1e-9, "ge"))
    ck.append(("实际发货 <= 零售商订购（Cap 生效）",
               float((a["u_ret_dec"] - a["ship"]).min()), 1e-9, "ge"))
    ck.append(("实际订购 <= Q_max（逐日）",
               float((a["qmax"]
                      - a["u_ofc_real"].reshape(len(a["u_ofc_real"]), -1)
                      .sum(1)).min()), 1e-9, "ge"))
    ck.append(("发货量 <= Cap^{o,s}（逐日逐 OFC）",
               float((a["d_cap"] - a["d_ship"]).min()), 1e-9, "ge"))
    return ck


def _row(name, *vals, fmt="{:>12.3f}"):
    cells = [fmt.format(v) if isinstance(v, (int, float, np.floating, np.integer))
             else str(v).rjust(12) for v in vals]
    return "  " + name.ljust(26) + "".join(cells)


def print_structure(a) -> None:
    P, E = a["P"], a["E"]
    lo, hi = a["window"]
    print("=" * 104)
    print(f"  数值实验 1：基准情形解的结构（论文 §5.2）")
    print("=" * 104)
    print(f"  Q_max={P.Q_max:g}   L^o={a['L_o']}   L^(o,s)={a['L_os']}   "
          f"strategy={a['strategy']}(0=FEFO,1=LEFO)   需求={a['shape']}")
    print(f"  K={a['K']}   H={a['H']}   分析窗口=[{lo},{hi}] 共 {a['W']} 天   "
          f"日均需求 D={a['D_bar']:.1f}")
    print(f"  Pi^C(全期)={a['pi_c']:.2f}   分析窗口日均链利润={a['profit_bar']:.3f}   "
          f"窗口累计={a['profit_sum']:.2f}")
    print(f"  求解用时={a['secs']:.1f}s")
    print("-" * 104)
    print(f"  {'指标（分析窗口日均）':<26}{'OFC I':>12}{'OFC II':>12}"
          f"{'零售商':>12}{'集团/合计':>12}")
    print("-" * 104)
    print(_row("新鲜档售价 p_f", a["p_f_online"][0], a["p_f_online"][1],
               a["p_f_store"], "—"))
    print(_row("临期档售价 p_n", a["p_n_online"][0], a["p_n_online"][1],
               a["p_n_store"], "—"))
    print(_row("价差 p_f − p_n",
               a["p_f_online"][0] - a["p_n_online"][0],
               a["p_f_online"][1] - a["p_n_online"][1],
               a["p_f_store"] - a["p_n_store"], "—"))
    print(_row("期望订购量 û", a["u_ofc_dec"][0], a["u_ofc_dec"][1],
               a["u_ret_dec"].sum(), "—"))
    print(_row("实际供货量 u", a["u_ofc_real"][0], a["u_ofc_real"][1],
               a["u_ofc_real"].sum(), "—"))
    print(_row("发往零售商 u^(o,s)", a["ship"][0], a["ship"][1],
               a["ship"].sum(), "—"))
    print(_row("线上销量（新鲜+临期）", a["q_ofc_f"][0] + a["q_ofc_n"][0],
               a["q_ofc_f"][1] + a["q_ofc_n"][1],
               a["q_ret_f"] + a["q_ret_n"], "—"))
    print(_row("期末在库", a["oh_o"][0], a["oh_o"][1], a["oh_ret"],
               a["oh_o"].sum() + a["oh_ret"]))
    print(_row("期末在途", a["tr_o"][0], a["tr_o"][1], a["tr_ret"],
               a["tr_o"].sum() + a["tr_ret"]))
    print(_row("节点利润（转移价口径）", a["prof_o_node"][0],
               a["prof_o_node"][1], a["prof_ret_node"],
               a["prof_o_node"].sum() + a["prof_ret_node"]))
    print(_row("节点利润（内核口径）", a["prof_o"][0], a["prof_o"][1],
               a["prof_ret"], a["prof_o"].sum() + a["prof_ret"]))
    print("-" * 104)
    share = np.array([a["prof_o_node"][0], a["prof_o_node"][1],
                      a["prof_ret_node"]])
    print(_row("利润占比 %", *(100 * share / share.sum()), 100.0, fmt="{:>12.2f}"))
    print("=" * 104)


def print_detail(a) -> None:
    P, E = a["P"], a["E"]
    print("\n" + "=" * 104)
    print("  一、定价结构（加价口径：售价 − 变动成本）")
    print("=" * 104)
    print(f"  {'项目':<34}{'OFC I':>14}{'OFC II':>14}{'零售商':>14}")
    print("-" * 104)
    print(_row("新鲜档售价", a["p_f_online"][0], a["p_f_online"][1],
               a["p_f_store"], fmt="{:>14.3f}"))
    print(_row("新鲜档单位毛利", a["ofc_ul"]["f"], a["ofc_ul"]["f2"],
               a["ret_ul"]["f"], fmt="{:>14.3f}"))
    print(_row("临期档售价", a["p_n_online"][0], a["p_n_online"][1],
               a["p_n_store"], fmt="{:>14.3f}"))
    print(_row("临期档单位毛利", a["ofc_ul"]["n"], a["ofc_ul"]["n2"],
               a["ret_ul"]["n"], fmt="{:>14.3f}"))
    print(f"  线上毛利分母 = c_R+c_T^o+c_o = {E.p_online_floor:.2f}（变动成本）；"
          f"零售商 = w^o+c_T^(o,s)+c_s")
    print(f"    w^o={a['w']}（=c_R+c_T^o={E.w_floor:.2f}）, "
          f"c_T^(o,s)={a['cTs']}（短 L 更贵）")

    print("\n" + "=" * 104)
    print("  二、收支结构（分析窗口日均，内核口径，元；收入为正、支出为负）")
    print("=" * 104)
    hdr = f"  {'项目':<26}{'OFC I':>13}{'OFC II':>13}{'零售商':>13}{'合计':>13}"
    print(hdr)
    print("-" * 104)
    print(_row("销售收入", a["rev_o"][0], a["rev_o"][1], a["rev_ret"],
               a["rev_o"].sum() + a["rev_ret"], fmt="{:>13.2f}"))
    print(_row("采购 −c_R·u^o", -a["proc_o"][0], -a["proc_o"][1], 0.0,
               -a["proc_o"].sum(), fmt="{:>13.2f}"))
    print(_row("干线运费 −c_T^o·u^o", -a["frt_o"][0], -a["frt_o"][1], 0.0,
               -a["frt_o"].sum(), fmt="{:>13.2f}"))
    print(_row("配送运费 −Σc_T^(o,s)", 0.0, 0.0, -a["frt_ret"],
               -a["frt_ret"], fmt="{:>13.2f}"))
    print(_row("运营 −c·q", -a["op_o"][0], -a["op_o"][1], -a["op_ret"],
               -(a["op_o"].sum() + a["op_ret"]), fmt="{:>13.2f}"))
    print(_row("仓储 −h·I", -a["hold_o"][0], -a["hold_o"][1], -a["hold_ret"],
               -(a["hold_o"].sum() + a["hold_ret"]), fmt="{:>13.2f}"))
    print("-" * 104)
    print(_row("节点利润（内核口径）", a["prof_o"][0], a["prof_o"][1],
               a["prof_ret"], a["prof_o"].sum() + a["prof_ret"],
               fmt="{:>13.2f}"))
    print(_row("转移价口径节点利润", a["prof_o_node"][0], a["prof_o_node"][1],
               a["prof_ret_node"],
               a["prof_o_node"].sum() + a["prof_ret_node"], fmt="{:>13.2f}"))
    tot = a["profit_bar"]
    print(f"  转移价项：OFC 批发收入 +{a['whole_rev'].sum():.2f}，"
          f"零售商批发支出 −{a['purchase']:.2f}（链内对冲，Σ=0）")
    frt_all = a["frt_o"].sum() + a["frt_ret"]
    print(f"  运费合计 {frt_all:.2f} 元/日 = 链利润的 "
          f"{100*frt_all/tot:.2f}%；其中干线 {a['frt_o'].sum():.2f}、"
          f"配送 {a['frt_ret']:.2f}")

    print("\n" + "=" * 104)
    print("  三、库存与鲜度结构（分析窗口日均）")
    print("=" * 104)
    print(_row("在库（新鲜档 r>=r_th）", a["fresh_o"][0], a["fresh_o"][1],
               a["fresh_ret"], a["fresh_o"].sum() + a["fresh_ret"]))
    print(_row("在库（临期档 r<r_th）", a["near_o"][0], a["near_o"][1],
               a["near_ret"], a["near_o"].sum() + a["near_ret"]))
    print(_row("在库合计", a["oh_o"][0], a["oh_o"][1], a["oh_ret"],
               a["oh_o"].sum() + a["oh_ret"]))
    print(_row("在途合计", a["tr_o"][0], a["tr_o"][1], a["tr_ret"],
               a["tr_o"].sum() + a["tr_ret"]))
    print(_row("售出时平均鲜度 r̄", a["ofc_avg_r"][0], a["ofc_avg_r"][1],
               a["ret_avg_r"], "—"))
    print(_row("档内新鲜档占比 γ", a["gamma_o"][0], a["gamma_o"][1],
               a["gamma_s"], "—"))
    print(_row("日均报废", a["spoil_o"][0], a["spoil_o"][1], a["spoil_ret"],
               a["spoil_o"].sum() + a["spoil_ret"], fmt="{:>12.4f}"))
    tot_oh = a["oh_o"].sum() + a["oh_ret"]
    tot_tr = a["tr_o"].sum() + a["tr_ret"]
    print(f"  在库/在途 = {tot_oh:.2f} / {tot_tr:.2f} = "
          f"{100*tot_oh/max(tot_oh+tot_tr,1e-9):.1f}% / "
          f"{100*tot_tr/max(tot_oh+tot_tr,1e-9):.1f}%")

    print("\n" + "=" * 104)
    print("  四、渠道分工与服务水平")
    print("=" * 104)
    print(f"  线上销量 {a['on_sold']:.2f} 件/日，线下销量 {a['off_sold']:.2f} 件/日"
          f"  ⇒ 线下占比 {100*a['off_share']:.1f}%")
    print(f"  发货份额：OFC I {100*a['ship_share_I']:.1f}% / "
          f"OFC II {100*(1-a['ship_share_I']):.1f}%")
    print(f"  满足率（实际/反事实潜在需求）= {a['fill_rate']:.4f}   "
          f"潜在需求 {a['potential']:.2f} / 日均需求 {a['D_bar']:.1f}")
    print(f"  缺货天数（新鲜档空 / 全空）= {a['stockout_fresh_days']} / "
          f"{a['stockout_any_days']} 天（共 {a['W']} 天）")

    print("\n" + "=" * 104)
    print("  五、边界绑定诊断（分析窗口内）")
    print("=" * 104)
    print(f"  价格上限 p_max={a['price_ceil']:.1f}：窗口内最高价 "
          f"{a['p_max_used']:.3f}，缺口 {a['p_max_gap']:.3f} ⇒ "
          f"{'未绑定' if a['p_max_gap'] > 1e-6 else '已绑定！'}")
    print(f"  供应商产能 Q_max={a['qmax']:.1f}：窗口内两家合订量最大 "
          f"{a['qmax_used']:.3f}，缺口 {a['qmax_slack']:.3f}"
          f"（其中 {a['qmax_bind_days']} 天达到 Q_max）")
    print(f"  零售商订购数值栏杆：余量 {a['ret_ceil_slack']:.3f} ⇒ "
          f"{'未绑定（正确）' if a['ret_ceil_slack'] > 1e-6 else '已绑定（错误！）'}")
    print(f"  Cap 截断发货的天数 = {a['cap_bind_days']}（发货量被 Cap 顶住的天数）")
    print("=" * 104)


def print_checks(checks) -> bool:
    print("\n" + "=" * 104)
    print("  六、恒等式与边界核对")
    print("=" * 104)
    ok = True
    for name, res, tol, cmp_ in checks:
        good = (abs(res) <= tol) if cmp_ == "abs" else (res >= -tol)
        ok = ok and good
        print(f"  [{'OK ' if good else 'FAIL'}] {name:<42} 残差 = {res: .3e}"
              f"   (容差 {tol:.1e}, {cmp_})")
    print(f"  → {'全部通过' if ok else '存在未通过项！'}")
    print("=" * 104)
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--H", "--W", dest="H", type=int, default=8)
    ap.add_argument("--shape", default="base",
                    choices=["base", "growth", "decline", "sine"])
    ap.add_argument("--qmax", type=float, default=40.0)
    ap.add_argument("--L-o", dest="L_o", type=int, nargs=2, default=(2, 2))
    ap.add_argument("--L-os", dest="L_os", type=int, nargs=2, default=(2, 3))
    ap.add_argument("--strategy", type=int, nargs=2, default=(0, 1))
    ap.add_argument("--price-ceil", type=float, default=None)
    ap.add_argument("--algo", default="de", choices=["de", "cma", "pso", "none"])
    ap.add_argument("--refine", default="nm+lbfgs+nm",
                    choices=["none", "lbfgs", "nm+lbfgs", "nm+lbfgs+nm",
                             "powell"])
    ap.add_argument("--maxiter-nm", type=int, default=5000)
    ap.add_argument("--budget", type=int, default=6000)
    ap.add_argument("--popsize", type=int, default=15)
    ap.add_argument("--maxiter-powell", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20250101)
    ap.add_argument("--validate", type=int, default=None, choices=[0, 1])
    ap.add_argument("--burn-in", type=int, default=None)
    ap.add_argument("--tail", type=int, default=None)
    ap.add_argument("--post", metavar="已有NPZ", default=None)
    ap.add_argument("--tag", default="基准情形")
    ap.add_argument("--outdir", default=str(ROOT / "data"))
    ap.add_argument("--no-report", action="store_true")
    args = ap.parse_args(argv)

    OUT = Path(args.outdir)
    OUT.mkdir(parents=True, exist_ok=True)

    if args.post:
        npz = Path(args.post)
        for m in _PURGE:
            sys.modules.pop(m, None)
        import config as C
        if args.burn_in is not None or args.tail is not None:
            C.S = C.S.__class__(**{**C.S.__dict__,
                                   "burn_in": (C.S.burn_in if args.burn_in is None
                                               else args.burn_in),
                                   "tail": (C.S.tail if args.tail is None
                                            else args.tail)})
        else:
            z0 = np.load(str(npz), allow_pickle=False)
            if "meta_awl_lo" in z0.files:
                lo0 = int(np.ravel(z0["meta_awl_lo"])[0])
                hi0 = int(np.ravel(z0["meta_awl_hi"])[0])
                K0 = int(np.ravel(z0["meta_K"])[0])
                C.S = C.S.__class__(**{**C.S.__dict__,
                                       "burn_in": lo0 - 1, "tail": K0 - hi0})
        import report_npz as rp
        z = np.load(str(npz), allow_pickle=False)
        dec = np.asarray(z["dec"], dtype=float)
        D = np.asarray(z["D"], dtype=float)
        rp.print_level2(z, dec, D, None, path=str(npz))
        rp.print_level1(z, dec, D)
        return 0

    recs, pi, secs, C, cb = run_case(args)

    npz = OUT / f"{args.tag}.npz"
    z = cb.save_npz(str(npz), recs, pi, meta={
        "experiment": "E1_baseline_structure", "tag": args.tag,
        "demand_shape": args.shape, "K": args.K, "H": args.H,
        "qmax": args.qmax, "L_os": str(tuple(args.L_os)),
        "strategy": str(tuple(args.strategy)), "budget": args.budget,
        "popsize": args.popsize, "maxiter_powell": args.maxiter_powell,
        "maxiter_nm": args.maxiter_nm,
        "seed": args.seed, "algo": args.algo, "refine": args.refine,
        "generator": "Num_Exper_1.py",
        "created": time.strftime("%Y-%m-%d %H:%M:%S")})

    if args.no_report:
        return 0

    import report_npz as rp
    dec = np.asarray(z["dec"], dtype=float)
    D = np.asarray(z["D"], dtype=float)
    csv_path = OUT / f"{args.tag}_明细.csv"
    rp.print_level2(z, dec, D, str(csv_path), path=str(npz))
    rp.print_level1(z, dec, D)

    npz_extra = {"whole_rev": np.asarray(z["ofc_whole_rev"], dtype=float),
                 "prof_o_node": np.asarray(z["ofc_profit_node"], dtype=float),
                 "prof_ret_node": np.asarray(z["ret_profit_node"],
                                             dtype=float),
                 "purchase": np.asarray(z["ret_purchase"], dtype=float)}
    a = analyse(recs, pi, C, cb, secs, args, npz_extra=npz_extra)
    a["price_ceil"] = float(C.PRICE_CEIL)
    print_structure(a)
    print_detail(a)
    ok = print_checks(check_identities(a, a["price_ceil"]))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())