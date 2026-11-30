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

Q_GRID = (20.0, 40.0, 60.0, 80.0)
H_GRID = (4, 5, 6, 7, 8, 9, 10, 11)
H_REF = 8
H_MAX = max(H_GRID)


def tag_of(qmax: float, H: int) -> str:
    return f"Q{qmax:g}_H{H:02d}"


def run_case(qmax: float, H: int, args):
    for m in _PURGE:
        sys.modules.pop(m, None)
    import config as C
    C.P = C.P.__class__(**{**C.P.__dict__,
                           "Q_max": float(qmax),
                           "L_o": tuple(args.L_o),
                           "L_os": tuple(args.L_os),
                           "strategy": tuple(args.strategy)})
    C.S = C.S.__class__(**{**C.S.__dict__, "K": args.K, "H": int(H),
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


def analyse(recs, pi, C, cb, secs, qmax: float, H: int) -> dict:
    P, E, S = C.P, C.E, C.S
    p_, r_ = P.n_ofc, P.n_ret
    K = len(recs)
    lo, hi = C.analysis_window()
    idx = np.arange(lo - 1, hi)
    W = len(idx)
    gm = lambda a: float(np.mean(np.asarray(a)[idx]))
    gv = lambda a: np.atleast_1d(
        np.mean(np.asarray(a)[idx].reshape(W, -1), axis=0))

    dec = np.array([r.dec for r in recs])
    order = np.array([r.ofc_order for r in recs])
    shp = np.array([[r.shipped[s, o] for o in range(p_)]
                    for r in recs for s in range(r_)]).reshape(K, r_, p_)
    D = np.array([r.D for r in recs])
    profit = np.array([r.profit for r in recs])
    st1o = np.array([r.stages[2] for r in recs])
    st3o = np.array([r.stages[6] for r in recs])
    st3r = np.array([r.stages[7] for r in recs])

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
    prof_ret = np.array([[r.pl["ret"][s]["profit"] for s in range(r_)]
                         for r in recs])
    rev_ret = np.array([[r.pl["ret"][s]["store_revenue"] for s in range(r_)]
                        for r in recs])
    frt_ret = np.array([[r.pl["ret"][s]["freight"] for s in range(r_)]
                        for r in recs])
    w = C.w_transfer_all(P, E)
    whole_rev = np.array([[float(w[o] * shp[r, 0, o]) for o in range(p_)]
                          for r in range(K)])
    purchase = np.array([[float(np.dot(w, shp[r, s, :])) for s in range(r_)]
                         for r in range(K)])
    met = lambda key: np.array([float(r.metrics[key]) for r in recs])
    oh_o = st3o[:, :, 1:P.R + 1, 0].sum(2)
    tr_o = st3o[:, :, :, 1:].sum((2, 3))
    oh_ret = st3r[:, :, 1:P.R + 1, 0].sum(2)
    tr_ret = st3r[:, :, :, 1:].sum((2, 3))
    q_ofc = np.array([[r.sold[o, 0] + r.sold[o, 1] for o in range(p_)]
                      for r in recs])
    q_ret = np.array([[r.sold[p_ + s, 0] + r.sold[p_ + s, 1]
                       for s in range(r_)] for r in recs])

    want_o = dec[:, 0:2].sum(1)
    got_o = order.sum(1)
    ratio = np.where(want_o > 1e-9, got_o / np.maximum(want_o, 1e-12), 1.0)
    want_ret = dec[:, 6:8].sum(1)
    got_ret = shp[:, 0, :].sum(1)
    ratio_ret = np.where(want_ret > 1e-9,
                         got_ret / np.maximum(want_ret, 1e-12), 1.0)

    row = {
        "标签": tag_of(qmax, H), "Q_max": float(qmax), "H": int(H),
        "K": K, "窗口": f"[{lo},{hi}]",
        "PiC全期": round(float(pi), 2),
        "PiC窗口": round(float(profit[idx].sum()), 2),
        "日均利润": round(gm(profit), 3),
        "û合订": round(float(gv(want_o)[0]), 4),
        "u合订": round(float(gv(got_o)[0]), 4),
        "满足比%": round(float(gv(ratio)[0] * 100), 2),
        "û零售商": round(float(gv(want_ret)[0]), 4),
        "发货": round(float(gv(got_ret)[0]), 4),
        "零售商满足比%": round(float(gv(ratio_ret)[0] * 100), 2),
        "p_f^I": round(float(gv(dec[:, 2])[0]), 4),
        "p_n^I": round(float(gv(dec[:, 3])[0]), 4),
        "p_f^II": round(float(gv(dec[:, 4])[0]), 4),
        "p_n^II": round(float(gv(dec[:, 5])[0]), 4),
        "p_f^s": round(float(gv(dec[:, 8])[0]), 4),
        "p_n^s": round(float(gv(dec[:, 9])[0]), 4),
        "在库": round(float(gv(oh_o.sum(1) + oh_ret[:, 0])[0]), 4),
        "在途": round(float(gv(tr_o.sum(1) + tr_ret[:, 0])[0]), 4),
        "在库占%": round(float(gv(oh_o.sum(1) + oh_ret[:, 0])[0] * 100 /
                                max(gv(oh_o.sum(1) + oh_ret[:, 0])[0] +
                                    gv(tr_o.sum(1) + tr_ret[:, 0])[0], 1e-9)), 2),
        "线上销量": round(float(gv(q_ofc.sum(1))[0]), 4),
        "线下销量": round(float(gv(q_ret.sum(1))[0]), 4),
        "总销量": round(gm(met("sold_total")), 4),
        "满足率": round(gm(met("fill_rate")), 4),
        "外部选项%": round(100 * (1 - gm(met("sold_total")) / gm(D)), 2),
        "缺货天数": int((met("stockout_fresh")[idx] > 0.5).sum()),
        "运费": round(float(gv(frt_o.sum(1) + frt_ret[:, 0])[0]), 4),
        "运费占利润%": round(100 * float(gv(frt_o.sum(1) + frt_ret[:, 0])[0]) /
                             max(gm(profit), 1e-9), 2),
        "日均报废": round(gm(np.array([r.discarded for r in recs])), 4),
        "报废率%": round(100 * gm(np.array([r.discarded for r in recs])) /
                         max(gm(got_o), 1e-9), 3),
        "内核OFC_I": round(float(gv(prof_o[:, 0])[0]), 3),
        "内核OFC_II": round(float(gv(prof_o[:, 1])[0]), 3),
        "内核零售商": round(float(gv(prof_ret[:, 0])[0]), 3),
        "转移OFC_I": round(float(gv(prof_o[:, 0] + whole_rev[:, 0])[0]), 3),
        "转移OFC_II": round(float(gv(prof_o[:, 1] + whole_rev[:, 1])[0]), 3),
        "转移零售商": round(float(gv(prof_ret[:, 0] - purchase[:, 0])[0]), 3),
        "发货份额I%": round(100 * float(gv(shp[:, 0, 0])[0]) /
                            max(float(gv(shp[:, 0, :].sum(1))[0]), 1e-9), 2),
        "第2步提升": round(float(gm(np.array([r.window_obj_b - r.window_obj_a
                                             for r in recs]))), 3),
        "求值次数": int(sum(r.n_eval for r in recs)),
        "用时s": round(secs, 1),
    }
    lead = P.L_o_max + P.L_s_max
    row["H_ge_lead+1"] = bool(H >= lead + 1)
    row["首单窗口内可售日"] = (1 + lead) <= H
    return row, dict(dec=dec, order=order, shp=shp, profit=profit, D=D,
                     lo=lo, hi=hi, rev_o=rev_o, proc_o=proc_o, frt_o=frt_o,
                     op_o=op_o, hold_o=hold_o, prof_o=prof_o,
                     prof_ret=prof_ret, rev_ret=rev_ret, frt_ret=frt_ret,
                     whole_rev=whole_rev, purchase=purchase,
                     oh_o=oh_o, tr_o=tr_o, oh_ret=oh_ret, tr_ret=tr_ret,
                     P=P, E=E, S=S)


def build_tables(rows: list) -> str:
    by = {(r["Q_max"], r["H"]): r for r in rows}
    qs = sorted({r["Q_max"] for r in rows})
    Hs = sorted({r["H"] for r in rows})
    L = []
    L.append("=" * 118)
    L.append("表 1  预测窗口长度的收敛性：**每行相对该行 H=%d 的 Π^C**（单位 %%）" % H_MAX)
    L.append("      读法：同一行内比较「窗口不够长损失多少」；行与行之间比较产能效应。")
    L.append("      基准：Q_max 行、H 列；「绝对量」两列给出元值，否则看不出差异是否有经济意义。")
    L.append("=" * 118)
    head = "  %-8s" % "Q_max" + "".join("%9s" % f"H={h}" for h in Hs) + \
           "%14s%14s%12s" % (f"Π^C(H={H_REF})", f"Π^C(H={H_MAX})", f"日均(H={H_REF})")
    L.append(head)
    L.append("-" * 118)
    for q in qs:
        ref = by.get((q, H_MAX))
        if ref is None:
            continue
        line = "  %-8g" % q
        for h in Hs:
            r = by.get((q, h))
            line += "%9s" % ("—" if r is None else
                             "%.2f" % (100 * r["PiC窗口"] / max(ref["PiC窗口"], 1e-9)))
        r8 = by.get((q, H_REF))
        line += "%14s%14s%12s" % (
            "—" if r8 is None else "%.2f" % r8["PiC窗口"],
            "%.2f" % ref["PiC窗口"],
            "—" if r8 is None else "%.3f" % r8["日均利润"])
        L.append(line)
    L.append("-" * 118)
    L.append("  注 1：H 的理论下界是 max{L^o, L^{o,s}} + 1 = max{2,3}+1 = 4；H=4 那一列是最有信息量的")
    L.append("        ——它回答「只满足理论下界会损失多少」。")
    L.append("  注 2：Π^C 一律为**分析窗口内累计**值（不是全期）；窗口随 L 自动取 [1+L^o_max+L^s_max, K-(L^o_max+L^s_max)-1]。")
    L.append("  注 3：本实验的对照量还有 H 对**求解代价**的影响（求值次数与用时），见表 3。")
    L.append("")

    L.append("=" * 118)
    L.append("表 2  绝对量：Π^C（分析窗口累计，元）")
    L.append("=" * 118)
    L.append("  %-8s" % "Q_max" + "".join("%12s" % f"H={h}" for h in Hs) +
             "%12s" % "极差%")
    L.append("-" * 118)
    for q in qs:
        vals = [(h, by[(q, h)]["PiC窗口"]) for h in Hs if (q, h) in by]
        if not vals:
            continue
        v = [x[1] for x in vals]
        line = "  %-8g" % q + "".join("%12.2f" % by[(q, h)]["PiC窗口"]
                                      for h in Hs)
        line += "%12.2f" % (100 * (max(v) - min(v)) / max(max(v), 1e-9))
        L.append(line)
    L.append("-" * 118)
    L.append("  极差% = (max-min)/max × 100，衡量「窗口+产能」组合带来的总离散度。")
    L.append("")

    L.append("=" * 118)
    L.append("表 3  求解代价与目标提升随 H 的变化（各 Q_max 平均）")
    L.append("=" * 118)
    L.append("  %-6s%14s%16s%16s%16s" % ("H", "求值次数", "用时 s", "第2步提升", "日均利润"))
    L.append("-" * 118)
    for h in Hs:
        rs = [by[(q, h)] for q in qs if (q, h) in by]
        if not rs:
            continue
        L.append("  %-6d%14.0f%16.1f%16.2f%16.3f" % (
            h, np.mean([r["求值次数"] for r in rs]),
            np.mean([r["用时s"] for r in rs]),
            np.mean([r["第2步提升"] for r in rs]),
            np.mean([r["日均利润"] for r in rs])))
    L.append("-" * 118)
    L.append("")
    return "\n".join(L)


def build_index(rows: list) -> str:
    keys = list(rows[0].keys())
    out = [";".join(keys)]
    for r in rows:
        out.append(";".join(str(r[k]) for k in keys))
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--shape", default="base",
                    choices=["base", "growth", "decline", "sine"])
    ap.add_argument("--L-o", dest="L_o", type=int, nargs=2, default=(2, 2))
    ap.add_argument("--L-os", dest="L_os", type=int, nargs=2, default=(2, 3))
    ap.add_argument("--strategy", type=int, nargs=2, default=(0, 1))
    ap.add_argument("--price-ceil", type=float, default=None)
    ap.add_argument("--Q", type=float, nargs="+", default=list(Q_GRID))
    ap.add_argument("--H", type=int, nargs="+", default=list(H_GRID))
    ap.add_argument("--only", default=None)
    ap.add_argument("--algo", default="de",
                    choices=["de", "cma", "pso", "none"])
    ap.add_argument("--refine", default="nm+lbfgs+nm",
                    choices=["none", "lbfgs", "nm+lbfgs", "nm+lbfgs+nm",
                             "powell"])
    ap.add_argument("--budget", type=int, default=6000)
    ap.add_argument("--popsize", type=int, default=15)
    ap.add_argument("--maxiter-powell", type=int, default=4000)
    ap.add_argument("--maxiter-nm", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20250101)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--outdir", default=str(ROOT / "data" / "E2"))
    args = ap.parse_args(argv)

    OUT = Path(args.outdir)
    OUT.mkdir(parents=True, exist_ok=True)
    qs = ([float(args.only)] if args.only else [float(q) for q in args.Q])
    Hs = [int(h) for h in args.H]

    if args.report:
        rows = []
        for q in sorted(qs):
            for h in sorted(Hs):
                npz = OUT / f"{tag_of(q, h)}.npz"
                if not npz.exists():
                    continue
                rows.append(_row_from_npz(npz))
        if not rows:
            print(f"{OUT} 下没有 npz")
            return 1
        _write_all(OUT, rows)
        return 0

    print("=" * 118)
    print("数值实验 2：预测窗口长度的收敛性")
    print(f"  Q_max ∈ {qs}")
    print(f"  H     ∈ {Hs}    （K={args.K}，共 {len(qs)*len(Hs)} 组）")
    print(f"  固定：L^o={tuple(args.L_o)}，L^(o,s)={tuple(args.L_os)}，"
          f"strategy={tuple(args.strategy)}（0=FEFO,1=LEFO），需求={args.shape}")
    print(f"  求解：第1步 {args.algo}(12维,预算{args.budget}) + 第2步 {args.refine}"
          f"(10H维)，seed={args.seed}")
    print("=" * 118)
    t_all = time.time()
    rows = []
    for i, q in enumerate(sorted(qs), 1):
        for j, h in enumerate(sorted(Hs), 1):
            tag = tag_of(q, h)
            print(f"\n[{len(rows)+1}/{len(qs)*len(Hs)}] Q_max={q:g}  H={h}"
                  f"  ({tag})", flush=True)
            recs, pi, secs, C, cb = run_case(q, h, args)
            npz = OUT / f"{tag}.npz"
            row, _ = analyse(recs, pi, C, cb, secs, q, h)
            row["文件"] = npz.name
            rows.append(row)
            print(f"      Π^C(全期)={pi:>10.2f}  窗口累计={row['PiC窗口']:>9.2f}"
                  f"  日均={row['日均利润']:>8.3f}  合订={row['u合订']:>6.3f}"
                  f"  满足比={row['满足比%']:>6.2f}%  用时={secs:>5.0f}s",
                  flush=True)

    if not rows:
        return 1
    _write_all(OUT, rows)
    print(f"\n总用时 {(time.time()-t_all)/60:.1f} 分钟")
    return 0


def _row_from_npz(npz: Path) -> dict:
    for m in _PURGE:
        sys.modules.pop(m, None)
    z = np.load(str(npz), allow_pickle=False)
    A = lambda k: np.asarray(z[k], dtype=np.float64)
    import config as C
    q = float(np.ravel(A("meta_Q_max"))[0])
    H = int(np.ravel(A("meta_H"))[0])
    K = int(np.ravel(A("meta_K"))[0])
    lo, hi = C.analysis_window()
    idx = np.arange(lo - 1, hi)
    g = lambda a: float(np.mean(np.asarray(a)[idx]))
    gv = lambda a: float(np.mean(np.asarray(a)[idx]))
    dec, shp, order = A("dec"), A("shipped"), A("ofc_order")
    ship01 = shp[:, 0, :]
    want_o, got_o = dec[:, 0:2].sum(1), order.sum(1)
    want_r, got_r = dec[:, 6:8].sum(1), ship01.sum(1)
    oh = (A("ofc_oh_fresh") + A("ofc_oh_near")).sum(1) + \
         (A("ret_oh_fresh") + A("ret_oh_near"))[:, 0]
    tr = A("ofc_transit").sum(1) + A("ret_transit")[:, 0]
    frt = A("ofc_freight").sum(1) + A("ret_freight")[:, 0]
    row = {
        "标签": f"Q{q:g}_H{H:02d}", "Q_max": q, "H": H, "K": K,
        "窗口": f"[{lo},{hi}]",
        "PiC全期": round(float(A("pi_c")[0]), 2),
        "PiC窗口": round(float(A("profit")[idx].sum()), 2),
        "日均利润": round(g(A("profit")), 3),
        "û合订": round(gv(want_o), 4), "u合订": round(gv(got_o), 4),
        "满足比%": round(100 * gv(np.where(want_o > 1e-9,
                                           got_o / np.maximum(want_o, 1e-12), 1.0)), 2),
        "û零售商": round(gv(want_r), 4), "发货": round(gv(got_r), 4),
        "零售商满足比%": round(100 * gv(np.where(want_r > 1e-9,
                                                 got_r / np.maximum(want_r, 1e-12), 1.0)), 2),
        "p_f^I": round(float(np.mean(dec[idx, 2])), 4),
        "p_n^I": round(float(np.mean(dec[idx, 3])), 4),
        "p_f^II": round(float(np.mean(dec[idx, 4])), 4),
        "p_n^II": round(float(np.mean(dec[idx, 5])), 4),
        "p_f^s": round(float(np.mean(dec[idx, 8])), 4),
        "p_n^s": round(float(np.mean(dec[idx, 9])), 4),
        "在库": round(g(oh), 4), "在途": round(g(tr), 4),
        "在库占%": round(100 * g(oh) / max(g(oh) + g(tr), 1e-9), 2),
        "线上销量": round(float(np.mean((A("ofc_q_f") + A("ofc_q_n")).sum(1)[idx])), 4),
        "线下销量": round(float(np.mean((A("ret_q_f") + A("ret_q_n")).sum(1)[idx])), 4),
        "总销量": round(g(A("sold_total")), 4),
        "满足率": round(g(A("fill_rate")), 4),
        "外部选项%": round(100 * (1 - g(A("sold_total")) / g(A("D"))), 2),
        "缺货天数": int((A("stockout_fresh")[idx] > 0.5).sum()),
        "运费": round(g(frt), 4),
        "运费占利润%": round(100 * g(frt) / max(g(A("profit")), 1e-9), 2),
        "日均报废": round(g(A("spoil")), 4),
        "报废率%": round(100 * g(A("spoil")) / max(g(got_o), 1e-9), 3),
        "内核OFC_I": round(float(np.mean(A("ofc_profit")[:, 0][idx])), 3),
        "内核OFC_II": round(float(np.mean(A("ofc_profit")[:, 1][idx])), 3),
        "内核零售商": round(float(np.mean(A("ret_profit")[:, 0][idx])), 3),
        "转移OFC_I": round(float(np.mean(A("ofc_profit_node")[:, 0][idx])), 3),
        "转移OFC_II": round(float(np.mean(A("ofc_profit_node")[:, 1][idx])), 3),
        "转移零售商": round(float(np.mean(A("ret_profit_node")[:, 0][idx])), 3),
        "发货份额I%": round(100 * float(np.sum(ship01[idx, 0])) /
                            max(float(np.sum(ship01[idx])), 1e-9), 2),
        "第2步提升": round(g(A("window_obj_b") - A("window_obj_a")), 3),
        "求值次数": int(A("n_eval").sum()),
        "用时s": round(float(A("seconds").sum()), 1),
        "文件": npz.name,
    }
    import config as _C
    row["H_ge_lead+1"] = bool(H >= _C.P.L_o_max + _C.P.L_s_max + 1)
    row["首单窗口内可售日"] = (1 + _C.P.L_o_max + _C.P.L_s_max) <= H
    return row


def _write_all(OUT: Path, rows: list) -> None:
    rows = sorted(rows, key=lambda r: (r["Q_max"], r["H"]))
    t1 = build_tables(rows)
    print("\n" + t1)


if __name__ == "__main__":
    raise SystemExit(main())