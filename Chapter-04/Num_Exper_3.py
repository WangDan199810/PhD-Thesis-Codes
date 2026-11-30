# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")


import argparse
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

Q_GRID = (40.0, 80.0)
L_GRID = ((2, 3), (3, 2))
STRAT_GRID = ((0, 0), (0, 1), (1, 0), (1, 1))
STRAT_CN = {(0, 0): "FEFO/FEFO", (0, 1): "FEFO/LEFO",
            (1, 0): "LEFO/FEFO", (1, 1): "LEFO/LEFO"}


def tag_of(qmax: float, L_os, strat) -> str:
    return f"Q{qmax:g}_L{L_os[0]}{L_os[1]}_s{strat[0]}{strat[1]}"


def is_aligned(L_os, strat) -> bool:
    fast = 0 if L_os[0] < L_os[1] else 1
    return strat[fast] == 0


def run_case(qmax: float, L_os, strat, args):
    for m in _PURGE:
        sys.modules.pop(m, None)
    import config as C
    C.P = C.P.__class__(**{**C.P.__dict__,
                           "Q_max": float(qmax),
                           "L_o": tuple(args.L_o),
                           "L_os": tuple(L_os),
                           "strategy": tuple(strat)})
    C.S = C.S.__class__(**{**C.S.__dict__, "K": args.K, "H": args.H,
                           "demand_shape": args.shape})
    C.I = C.I.__class__(**{**C.I.__dict__, "mode": "paper", "scale": 1.0,
                           "pipeline": True})
    if args.price_ceil is not None:
        C.PRICE_CEIL = float(args.price_ceil)
    C.QUANTITY_CEIL = None
    C.RET_ORDER_CEIL = None
    import demand_profit as dp
    dp._PACK_CACHE.clear()
    import centralized_benchmark as cb
    cb.P, cb.E, cb.M, cb.S = C.P, C.E, C.M, C.S
    t0 = time.time()
    recs, pi = cb.run(global_algo=args.algo, refine=args.refine,
                      budget=args.budget, popsize=args.popsize, seed=args.seed,
                      verbose=False, maxiter_powell=args.maxiter_powell,
                      maxiter_nm=args.maxiter_nm, verify=True)
    return recs, pi, time.time() - t0, C, cb


def analyse(recs, pi, C, cb, secs, qmax, L_os, strat) -> dict:
    P, E = C.P, C.E
    p_, r_ = P.n_ofc, P.n_ret
    K = len(recs)
    lo, hi = C.analysis_window()
    idx = np.arange(lo - 1, hi)
    W = len(idx)
    g = lambda a: float(np.mean(np.asarray(a)[idx]))
    gv = lambda a: np.atleast_1d(
        np.mean(np.asarray(a)[idx].reshape(W, -1), axis=0))

    dec = np.array([r.dec for r in recs])
    order = np.array([r.ofc_order for r in recs])
    shp = np.array([[r.shipped[s, o] for o in range(p_)]
                    for r in recs for s in range(r_)]).reshape(K, r_, p_)
    profit = np.array([r.profit for r in recs])
    st1o = np.array([r.stages[2] for r in recs])
    st1r = np.array([r.stages[3] for r in recs])
    st3o = np.array([r.stages[6] for r in recs])
    st3r = np.array([r.stages[7] for r in recs])
    prof_o = np.array([[r.pl["ofc"][o]["profit"] for o in range(p_)]
                       for r in recs])
    prof_ret = np.array([[r.pl["ret"][s]["profit"] for s in range(r_)]
                          for r in recs])
    rev_o = np.array([[r.pl["ofc"][o]["online_revenue"] for o in range(p_)]
                      for r in recs])
    frt_o = np.array([[r.pl["ofc"][o]["freight"] for o in range(p_)]
                      for r in recs])
    op_o = np.array([[r.pl["ofc"][o]["operating"] for o in range(p_)]
                     for r in recs])
    hold_o = np.array([[r.pl["ofc"][o]["holding"] for o in range(p_)]
                       for r in recs])
    frt_r = np.array([[r.pl["ret"][s]["freight"] for s in range(r_)]
                      for r in recs])
    op_r = np.array([[r.pl["ret"][s]["operating"] for s in range(r_)]
                     for r in recs])
    hold_r = np.array([[r.pl["ret"][s]["holding"] for s in range(r_)]
                       for r in recs])
    rev_r = np.array([[r.pl["ret"][s]["store_revenue"] for s in range(r_)]
                      for r in recs])
    w = C.w_transfer_all(P, E)
    whole = np.array([[float(w[o] * shp[r, 0, o]) for o in range(p_)]
                      for r in range(K)])
    purch = np.array([[float(np.dot(w, shp[r, s, :])) for s in range(r_)]
                      for r in range(K)])
    assert whole.shape == (K, p_) and purch.shape == (K, r_), "形状错误"
    met = lambda k: np.array([float(r.metrics[k]) for r in recs])

    oh_o = st3o[:, :, 1:P.R + 1, 0].sum(2)
    tr_o = st3o[:, :, :, 1:].sum((2, 3))
    oh_r = st3r[:, :, 1:P.R + 1, 0].sum(2)
    tr_r = st3r[:, :, :, 1:].sum((2, 3))
    ret_col = st1r[:, 0, :, 0]
    fi = np.arange(ret_col.shape[1], dtype=float)
    rbar_f = np.array([float(fi @ ret_col[k]) / max(ret_col[k].sum(), 1e-9)
                       for k in range(K)])
    spoil_o = np.array([r.spill["ofc"] for r in recs]).reshape(K, p_)
    spoil_r = np.array([r.spill["ret"] for r in recs]).reshape(K, r_)
    ship_tot = shp[:, 0, :].sum(1)

    cTs = np.array(C.c_T_s_all(P, E))
    row = {
        "标签": tag_of(qmax, L_os, strat), "Q_max": float(qmax),
        "L_os": tuple(int(x) for x in L_os),
        "strategy": tuple(int(x) for x in strat),
        "策略": STRAT_CN[tuple(strat)], "对齐": bool(is_aligned(L_os, strat)),
        "K": K, "H": int(C.S.H), "窗口": f"[{lo},{hi}]",
        "到店鲜度上限I": int(P.arrival_freshness_max(0)),
        "到店鲜度上限II": int(P.arrival_freshness_max(1)),
        "c_T^I,s": round(float(cTs[0]), 3), "c_T^II,s": round(float(cTs[1]), 3),
        "PiC全期": round(float(pi), 2),
        "PiC窗口": round(float(profit[idx].sum()), 2),
        "日均利润": round(g(profit), 3),
        "û合订": round(float(gv(dec[:, 0:2].sum(1))[0]), 4),
        "u合订": round(float(gv(order.sum(1))[0]), 4),
        "发货合计": round(float(gv(ship_tot)[0]), 4),
        "发货I": round(float(gv(shp[:, 0, 0])[0]), 4),
        "发货II": round(float(gv(shp[:, 0, 1])[0]), 4),
        "发货份额I%": round(100 * shp[idx, 0, 0].sum() /
                            max(shp[idx].sum(), 1e-9), 2),
        "p_f^I": round(float(gv(dec[:, 2])[0]), 4),
        "p_n^I": round(float(gv(dec[:, 3])[0]), 4),
        "p_f^II": round(float(gv(dec[:, 4])[0]), 4),
        "p_n^II": round(float(gv(dec[:, 5])[0]), 4),
        "p_f^s": round(float(gv(dec[:, 8])[0]), 4),
        "p_n^s": round(float(gv(dec[:, 9])[0]), 4),
        "在库": round(float(gv(oh_o.sum(1) + oh_r[:, 0])[0]), 4),
        "在途": round(float(gv(tr_o.sum(1) + tr_r[:, 0])[0]), 4),
        "在库占%": round(100 * float(gv(oh_o.sum(1) + oh_r[:, 0])[0]) /
                         max(float(gv(oh_o.sum(1) + oh_r[:, 0])[0] +
                                   gv(tr_o.sum(1) + tr_r[:, 0])[0]), 1e-9), 2),
        "货架鲜度r̄_f": round(g(rbar_f), 4),
        "售出鲜度R": round(g(met("ret_avg_r_0")), 4),
        "售出鲜度I": round(float(gv(met("ofc_avg_r_0"))[0]), 4),
        "售出鲜度II": round(float(gv(met("ofc_avg_r_1"))[0]), 4),
        "γ_零售商": round(g(met("gamma_s0")), 4),
        "γ_I": round(float(gv(met("gamma_o0"))[0]), 4),
        "γ_II": round(float(gv(met("gamma_o1"))[0]), 4),
        "线上销量": round(float(gv(np.array(
            [[r.sold[o, 0] + r.sold[o, 1] for o in range(p_)]
             for r in recs]).sum(1))[0]), 4),
        "线下销量": round(float(gv(np.array(
            [[r.sold[p_ + s, 0] + r.sold[p_ + s, 1] for s in range(r_)]
             for r in recs]).sum(1))[0]), 4),
        "满足率": round(g(met("fill_rate")), 4),
        "潜在需求": round(g(met("potential_demand")), 4),
        "缺货天数": int((met("stockout_fresh")[idx] > 0.5).sum()),
        "报废OFC_I": round(float(gv(spoil_o[:, 0])[0]), 4),
        "报废OFC_II": round(float(gv(spoil_o[:, 1])[0]), 4),
        "报废零售": round(float(gv(spoil_r[:, 0])[0]), 4),
        "报废合计": round(float(gv(spoil_o.sum(1) + spoil_r[:, 0])[0]), 4),
        "报废率%": round(100 * float(gv(spoil_o.sum(1) + spoil_r[:, 0])[0]) /
                         max(float(gv(order.sum(1))[0]), 1e-9), 3),
        "配送运费": round(float(gv(frt_r[:, 0])[0]), 4),
        "运费合计": round(float(gv(frt_o.sum(1) + frt_r[:, 0])[0]), 4),
        "运费占利润%": round(100 * float(gv(frt_o.sum(1) + frt_r[:, 0])[0]) /
                             max(g(profit), 1e-9), 2),
        "内核OFC_I": round(float(gv(prof_o[:, 0])[0]), 3),
        "内核OFC_II": round(float(gv(prof_o[:, 1])[0]), 3),
        "内核零售": round(float(gv(prof_ret[:, 0])[0]), 3),
        "转移OFC_I": round(float(gv(prof_o[:, 0] + whole[:, 0])[0]), 3),
        "转移OFC_II": round(float(gv(prof_o[:, 1] + whole[:, 1])[0]), 3),
        "转移零售": round(float(gv(prof_ret[:, 0] - purch[:, 0])[0]), 3),
        "求值次数": int(sum(r.n_eval for r in recs)),
        "用时s": round(secs, 1),
        "第2步提升": round(g(np.array([r.window_obj_b - r.window_obj_a
                                       for r in recs])), 3),
    }
    return row


def _fmt_2x2(rows, qmax, L_os, field, fmt="{:,.2f}") -> list:
    Lt = tuple(int(x) for x in L_os)
    by = {(float(r["Q_max"]), tuple(r["L_os"]), tuple(r["strategy"])): r
          for r in rows}
    L = []
    L.append(f"   【{field}】 (L^I,1,L^II,1)={Lt}")
    L.append("        %-14s%18s%18s" % ("", "OFC II = FEFO", "OFC II = LEFO"))
    for s1 in (0, 1):
        cells = []
        for s2 in (0, 1):
            r = by.get((float(qmax), Lt, (s1, s2)))
            cells.append("—" if r is None else fmt.format(r[field]))
        L.append("        %-14s%18s%18s" % (
            f"OFC I = {'FEFO' if s1 == 0 else 'LEFO'}", cells[0], cells[1]))
    return L


def build_report(rows: list) -> str:
    qs = sorted({r["Q_max"] for r in rows})
    Ls = sorted({tuple(r["L_os"]) for r in rows})
    L = []
    L.append("=" * 112)
    L.append("表 E3-A  Π^C（分析窗口累计，元）—— 4 张 2×2（行 = OFC I 策略，列 = OFC II 策略）")
    L.append("        完整口径：Q_max × (L^I,1,L^II,1) × (策略^I, 策略^II)")
    L.append("=" * 112)
    for q in qs:
        for Ls_ in Ls:
            L.append("")
            L.append(f"  ── Q_max={q:g}，到店运输时间 (L^I,1,L^II,1)={tuple(Ls_)} ──")
            L += _fmt_2x2(rows, q, Ls_, "PiC窗口")
    L.append("")
    L.append("=" * 112)
    L.append("表 E3-B  发货份额 OFC I（%）—— 谁拿到了下游的订单")
    L.append("=" * 112)
    for q in qs:
        for Ls_ in Ls:
            L.append("")
            L += _fmt_2x2(rows, q, Ls_, "发货份额I%", "{:.1f}")
    L.append("")
    L.append("=" * 112)
    L.append("表 E3-C  完整明细（按 Q_max, L^o,s, 策略）")
    L.append("=" * 112)
    cols = [("Q_max", 6), ("L_os", 10), ("策略", 12), ("对齐", 6),
            ("PiC窗口", 11), ("日均利润", 10), ("发货份额I%", 11),
            ("货架鲜度r̄_f", 12), ("售出鲜度R", 11), ("报废率%", 9),
            ("配送运费", 10), ("运费占利润%", 12),
            ("内核OFC_I", 11), ("内核OFC_II", 11), ("内核零售", 10)]
    L.append("  " + "".join(f"{c:>{w}}" for c, w in cols))
    L.append("-" * 112)
    for r in sorted(rows, key=lambda r: (r["Q_max"], r["L_os"], r["strategy"])):
        L.append("  " + "".join(
            f"{str(r[c]):>{w}}" for c, w in cols))
    L.append("")
    L.append("=" * 112)
    L.append("表 E3-D  「对齐 vs 错配」汇总（双优 = 短运输的那家同时用 FEFO）")
    L.append("=" * 112)
    L.append("  %-6s%-12s%-16s%12s%12s%10s"%(
        "Q_max", "L^o,s", "类别", "Π^C 均值", "Π^C 极差", "组数"))
    L.append("-" * 112)
    for q in qs:
        for Ls_ in Ls:
            for lab, flag in (("对齐（优势集中）", True), ("错配（优势拆散）", False)):
                v = [r["PiC窗口"] for r in rows
                     if r["Q_max"] == q and tuple(r["L_os"]) == tuple(Ls_)
                     and r["对齐"] is flag]
                if not v:
                    continue
                L.append("  %-6g%-12s%-16s%12.2f%12.2f%10d"%(
                    q, str(tuple(Ls_)), lab, float(np.mean(v)),
                    float(max(v) - min(v)), len(v)))
    L.append("")
    return "\n".join(L)


def build_index(rows: list) -> str:
    keys = list(rows[0].keys())
    out = [";".join(keys)]
    for r in sorted(rows, key=lambda r: (r["Q_max"], r["L_os"], r["strategy"])):
        out.append(";".join(str(r[k]) for k in keys))
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--H", type=int, default=8)
    ap.add_argument("--shape", default="base",
                    choices=["base", "growth", "decline", "sine"])
    ap.add_argument("--L-o", dest="L_o", type=int, nargs=2, default=(2, 2))
    ap.add_argument("--Q", type=float, nargs="+", default=list(Q_GRID))
    ap.add_argument("--only", default=None)
    ap.add_argument("--price-ceil", type=float, default=None)
    ap.add_argument("--algo", default="de", choices=["de", "cma", "pso", "none"])
    ap.add_argument("--refine", default="nm+lbfgs+nm",
                    choices=["none", "lbfgs", "nm+lbfgs", "nm+lbfgs+nm", "powell"])
    ap.add_argument("--budget", type=int, default=6000)
    ap.add_argument("--popsize", type=int, default=15)
    ap.add_argument("--maxiter-powell", type=int, default=4000)
    ap.add_argument("--maxiter-nm", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20250101)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--outdir", default=str(ROOT / "data" / "E3"))
    args = ap.parse_args(argv)

    OUT = Path(args.outdir)
    OUT.mkdir(parents=True, exist_ok=True)

    qs = [float(q) for q in args.Q]
    Ls = list(L_GRID)
    if args.only:
        head, tail = args.only.split("_")
        qs = [float(head[1:])]
        Ls = [tuple(int(c) for c in tail[1:])]
    combos = [(q, L_, s) for q in sorted(qs) for L_ in Ls for s in STRAT_GRID]

    if args.report:
        rows = []
        for q, L_, s in combos:
            f = OUT / f"{tag_of(q, L_, s)}.npz"
            if f.exists():
                rows.append(_row_from_npz(f))
        if not rows:
            print(f"{OUT} 下没有 npz（组合标签如 {tag_of(qs[0], Ls[0], (0,1))}.npz）")
            return 1
        _write_all(OUT, rows)
        return 0

    print("=" * 112)
    print("数值实验 3：运输时间 × 批次策略的交互作用")
    print(f"  Q_max ∈ {sorted(qs)}   L^(o,s) ∈ {Ls}   策略 ∈ {list(STRAT_GRID)}")
    print(f"  共 {len(combos)} 组；固定 K={args.K}，H={args.H}，L^o={tuple(args.L_o)}，需求={args.shape}")
    print(f"  求解：第1步 {args.algo}(12维,预算{args.budget}) + 第2步 {args.refine}(10H维)，seed={args.seed}")
    print("=" * 112)
    t0 = time.time()
    rows = []
    for i, (q, L_, s) in enumerate(combos, 1):
        tag = tag_of(q, L_, s)
        print(f"\n[{i}/{len(combos)}] Q_max={q:g}  L^(o,s)={L_}  "
              f"策略={STRAT_CN[s]}  ({tag})", flush=True)
        recs, pi, secs, C, cb = run_case(q, L_, s, args)
        npz = OUT / f"{tag}.npz"
        row = analyse(recs, pi, C, cb, secs, q, L_, s)
        row["文件"] = npz.name
        rows.append(row)
        print(f"      Π^C(全期)={pi:>10.2f}  窗口累计={row['PiC窗口']:>9.2f}"
              f"  发货I={row['发货份额I%']:>5.1f}%  货架鲜度={row['货架鲜度r̄_f']:>6.3f}"
              f"  报废率={row['报废率%']:>5.2f}%  运费占比={row['运费占利润%']:>5.2f}%"
              f"  用时={secs:>5.0f}s", flush=True)

    if not rows:
        return 1
    _write_all(OUT, rows)
    print(f"\n总用时 {(time.time()-t0)/60:.1f} 分钟")
    return 0


def _row_from_npz(npz: Path) -> dict:
    for m in _PURGE:
        sys.modules.pop(m, None)
    z = np.load(str(npz), allow_pickle=False)
    A = lambda k: np.asarray(z[k], dtype=np.float64)
    import config as C
    q = float(np.ravel(A("meta_Q_max"))[0])
    L_os = tuple(int(x) for x in np.ravel(A("meta_L_os")))
    strat = tuple(int(x) for x in np.ravel(A("meta_strategy")))
    lo, hi = C.analysis_window()
    idx = np.arange(lo - 1, hi)
    W = len(idx)
    g = lambda a: float(np.mean(np.asarray(a)[idx]))
    gv = lambda a: float(np.mean(np.asarray(a)[idx]))
    dec, shp = A("dec"), A("shipped")
    s01 = shp[:, 0, :]
    oh = (A("ofc_oh_fresh") + A("ofc_oh_near")).sum(1) + \
         (A("ret_oh_fresh") + A("ret_oh_near"))[:, 0]
    tr = A("ofc_transit").sum(1) + A("ret_transit")[:, 0]
    frt = A("ofc_freight").sum(1) + A("ret_freight")[:, 0]
    ret_col = A("st1_ret")[:, 0, :, 0]
    fi = np.arange(ret_col.shape[1], dtype=float)
    rbar = np.array([float(fi @ ret_col[k]) / max(ret_col[k].sum(), 1e-9)
                     for k in range(ret_col.shape[0])])
    row = {
        "标签": f"Q{q:g}_L{L_os[0]}{L_os[1]}_s{strat[0]}{strat[1]}",
        "Q_max": q, "L_os": tuple(int(x) for x in L_os),
        "strategy": tuple(int(x) for x in strat),
        "策略": STRAT_CN[strat], "对齐": bool(is_aligned(L_os, strat)),
        "K": int(np.ravel(A("meta_K"))[0]), "H": int(np.ravel(A("meta_H"))[0]),
        "窗口": f"[{lo},{hi}]",
        "到店鲜度上限I": int(C.P.R - C.P.L_o[0] - L_os[0]),
        "到店鲜度上限II": int(C.P.R - C.P.L_o[1] - L_os[1]),
        "c_T^I,s": round(float(C.c_T_s(0)), 3),
        "c_T^II,s": round(float(C.c_T_s(1)), 3),
        "PiC全期": round(float(A("pi_c")[0]), 2),
        "PiC窗口": round(float(A("profit")[idx].sum()), 2),
        "日均利润": round(g(A("profit")), 3),
        "û合订": round(gv(dec[:, 0:2].sum(1)), 4),
        "u合订": round(gv(A("ofc_order").sum(1)), 4),
        "发货合计": round(gv(s01.sum(1)), 4),
        "发货I": round(gv(s01[:, 0]), 4), "发货II": round(gv(s01[:, 1]), 4),
        "发货份额I%": round(100 * float(s01[idx, 0].sum()) /
                            max(float(s01[idx].sum()), 1e-9), 2),
        "p_f^I": round(gv(dec[:, 2]), 4), "p_n^I": round(gv(dec[:, 3]), 4),
        "p_f^II": round(gv(dec[:, 4]), 4), "p_n^II": round(gv(dec[:, 5]), 4),
        "p_f^s": round(gv(dec[:, 8]), 4), "p_n^s": round(gv(dec[:, 9]), 4),
        "在库": round(g(oh), 4), "在途": round(g(tr), 4),
        "在库占%": round(100 * g(oh) / max(g(oh) + g(tr), 1e-9), 2),
        "货架鲜度r̄_f": round(g(rbar), 4),
        "售出鲜度R": round(g(A("ret_avg_r")[:, 0]), 4),
        "售出鲜度I": round(g(A("ofc_avg_r")[:, 0]), 4),
        "售出鲜度II": round(g(A("ofc_avg_r")[:, 1]), 4),
        "γ_零售商": round(g(A("gamma_s")[:, 0]), 4),
        "γ_I": round(g(A("gamma_o")[:, 0]), 4),
        "γ_II": round(g(A("gamma_o")[:, 1]), 4),
        "线上销量": round(g((A("ofc_q_f") + A("ofc_q_n")).sum(1)), 4),
        "线下销量": round(g((A("ret_q_f") + A("ret_q_n")).sum(1)), 4),
        "满足率": round(g(A("fill_rate")), 4),
        "潜在需求": round(g(A("potential_demand")), 4),
        "缺货天数": int((A("stockout_fresh")[idx] > 0.5).sum()),
        "报废OFC_I": round(g(A("ofc_spoil")[:, 0]), 4),
        "报废OFC_II": round(g(A("ofc_spoil")[:, 1]), 4),
        "报废零售": round(g(A("ret_spoil")[:, 0]), 4),
        "报废合计": round(g(A("spoil")), 4),
        "报废率%": round(100 * g(A("spoil")) /
                         max(g(A("ofc_order").sum(1)), 1e-9), 3),
        "配送运费": round(g(A("ret_freight")[:, 0]), 4),
        "运费合计": round(g(frt), 4),
        "运费占利润%": round(100 * g(frt) / max(g(A("profit")), 1e-9), 2),
        "内核OFC_I": round(g(A("ofc_profit")[:, 0]), 3),
        "内核OFC_II": round(g(A("ofc_profit")[:, 1]), 3),
        "内核零售": round(g(A("ret_profit")[:, 0]), 3),
        "转移OFC_I": round(g(A("ofc_profit_node")[:, 0]), 3),
        "转移OFC_II": round(g(A("ofc_profit_node")[:, 1]), 3),
        "转移零售": round(g(A("ret_profit_node")[:, 0]), 3),
        "求值次数": int(A("n_eval").sum()),
        "用时s": round(float(A("seconds").sum()), 1),
        "第2步提升": round(g(A("window_obj_b") - A("window_obj_a")), 3),
        "文件": npz.name,
    }
    return row


def _write_all(OUT: Path, rows: list) -> None:
    txt = build_report(rows)
    print("\n" + txt)


if __name__ == "__main__":
    raise SystemExit(main())