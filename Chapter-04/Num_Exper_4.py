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
SHAPES = ("base", "growth", "decline", "sine")
SHAPE_CN = {"base": "平稳", "growth": "线性递增", "decline": "线性递减",
            "sine": "周期震荡"}


def tag_of(qmax: float, shape: str) -> str:
    return f"Q{qmax:g}_D{shape}"


def run_case(qmax: float, shape: str, args):
    for m in _PURGE:
        sys.modules.pop(m, None)
    import config as C
    C.P = C.P.__class__(**{**C.P.__dict__,
                           "Q_max": float(qmax),
                           "L_o": tuple(args.L_o),
                           "L_os": tuple(args.L_os),
                           "strategy": tuple(args.strategy)})
    C.S = C.S.__class__(**{**C.S.__dict__, "K": args.K, "H": args.H,
                           "demand_shape": shape})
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


def _elasticity(x, y) -> float:
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    m = (x > 1e-9) & (y > 1e-9)
    if m.sum() < 3 or x[m].std() < 1e-12:
        return float("nan")
    return float(np.polyfit(np.log(x[m]), np.log(y[m]), 1)[0])


def _ratio_slope(t, D, S) -> float:
    t = np.asarray(t, dtype=float)
    r = np.asarray(S, dtype=float) / np.maximum(np.asarray(D, dtype=float), 1e-9)
    if len(t) < 3:
        return float("nan")
    return float(np.polyfit(t, r, 1)[0])


def _resid_elasticity(t, D, S) -> float:
    D = np.asarray(D, dtype=float); S = np.asarray(S, dtype=float)
    t = np.asarray(t, dtype=float)
    m = (D > 1e-9) & (S > 1e-9)
    if m.sum() < 4:
        return float("nan"), float("nan")
    lx, ly, tt = np.log(D[m]), np.log(S[m]), t[m]
    rx = lx - np.polyval(np.polyfit(tt, lx, 1), tt)
    ry = ly - np.polyval(np.polyfit(tt, ly, 1), tt)
    if rx.std() < 1e-12:
        return float("nan"), float(rx.std())
    return float(np.polyfit(rx, ry, 1)[0]), float(rx.std())


def _best_lag(x, y, maxlag: int = 7) -> tuple:
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 4 or x.std() < 1e-12 or y.std() < 1e-12:
        return 0, float("nan"), float("nan")
    best, bl, c0 = -np.inf, 0, float("nan")
    for L in range(-maxlag, maxlag + 1):
        if L >= 0:
            a, b = x[:n - L], y[L:]
        else:
            a, b = x[-L:], y[:n + L]
        if len(a) < 4 or a.std() < 1e-12 or b.std() < 1e-12:
            continue
        c = float(np.corrcoef(a, b)[0, 1])
        if L == 0:
            c0 = c
        if c > best:
            best, bl = c, L
    return bl, best, c0


def analyse(recs, pi, C, cb, secs, qmax, shape) -> dict:
    P, E, S = C.P, C.E, C.S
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
    D = np.array([r.D for r in recs])
    st3o = np.array([r.stages[6] for r in recs])
    st3r = np.array([r.stages[7] for r in recs])
    prof_o = np.array([[r.pl["ofc"][o]["profit"] for o in range(p_)]
                       for r in recs])
    prof_ret = np.array([[r.pl["ret"][s]["profit"] for s in range(r_)]
                         for r in recs])
    frt_o = np.array([[r.pl["ofc"][o]["freight"] for o in range(p_)]
                      for r in recs])
    frt_r = np.array([[r.pl["ret"][s]["freight"] for s in range(r_)]
                      for r in recs])
    w = C.w_transfer_all(P, E)
    whole = np.array([[float(w[o] * shp[r, 0, o]) for o in range(p_)]
                      for r in range(K)])
    purch = np.array([[float(np.dot(w, shp[r, s, :])) for s in range(r_)]
                      for r in range(K)])
    met = lambda k: np.array([float(r.metrics[k]) for r in recs])

    oh = st3o[:, :, 1:P.R + 1, 0].sum(2).sum(1) + \
         st3r[:, :, 1:P.R + 1, 0].sum(2).sum(1)
    tr = st3o[:, :, :, 1:].sum((2, 3)).sum(1) + \
         st3r[:, :, :, 1:].sum((2, 3)).sum(1)
    stock = oh + tr
    ret_col = st3r[:, 0, :, 0]
    fi = np.arange(ret_col.shape[1], dtype=float)
    shelf = np.array([float(fi @ ret_col[k]) / max(ret_col[k].sum(), 1e-9)
                      for k in range(K)])
    spoil = np.array([r.discarded for r in recs])

    t = np.arange(1, W + 1, dtype=float)
    Dw, sw, ohw, trw = D[idx], stock[idx], oh[idx], tr[idx]
    el = _elasticity(Dw, sw)
    el_oh = _elasticity(Dw, ohw)
    el_tr = _elasticity(Dw, trw)
    lam, lam_sd = _resid_elasticity(t, Dw, sw)
    lam_oh, _ = _resid_elasticity(t, Dw, ohw)
    lam_tr, _ = _resid_elasticity(t, Dw, trw)
    apply_el = bool(lam_sd > 0.15)
    lag, lagc, lagc0 = _best_lag(Dw, sw)
    h = max(W // 2, 1)
    ratio_f = float(np.mean(sw[:h] / np.maximum(Dw[:h], 1e-9)))
    ratio_b = float(np.mean(sw[h:] / np.maximum(Dw[h:], 1e-9)))
    sl_ratio = _ratio_slope(t, Dw, sw)
    sl_ratio_oh = _ratio_slope(t, Dw, ohw)
    sl_ratio_tr = _ratio_slope(t, Dw, trw)

    row = {
        "标签": tag_of(qmax, shape), "Q_max": float(qmax), "shape": shape,
        "轨迹": SHAPE_CN[shape], "K": K, "H": int(S.H),
        "窗口": f"[{lo},{hi}]",
        "D窗口均值": round(float(Dw.mean()), 3),
        "D窗口首": round(float(Dw[0]), 3), "D窗口末": round(float(Dw[-1]), 3),
        "PiC全期": round(float(pi), 2),
        "PiC窗口": round(float(profit[idx].sum()), 2),
        "日均利润": round(g(profit), 3),
        "û合订": round(float(gv(dec[:, 0:2].sum(1))[0]), 4),
        "u合订": round(float(gv(order.sum(1))[0]), 4),
        "占Q_max%": round(100 * float(gv(order.sum(1))[0]) / float(qmax), 2),
        "发货": round(float(gv(shp[:, 0, :].sum(1))[0]), 4),
        "发货份额I%": round(100 * shp[idx, 0, 0].sum() /
                            max(shp[idx].sum(), 1e-9), 2),
        "p_f^s": round(float(gv(dec[:, 8])[0]), 4),
        "p_n^s": round(float(gv(dec[:, 9])[0]), 4),
        "p_f^I": round(float(gv(dec[:, 2])[0]), 4),
        "p_f^II": round(float(gv(dec[:, 4])[0]), 4),
        "在库": round(float(g(oh)), 4), "在途": round(float(g(tr)), 4),
        "库存合计": round(float(g(stock)), 4),
        "在库占%": round(100 * g(oh) / max(g(stock), 1e-9), 2),
        "货架鲜度": round(float(g(shelf)), 4),
        "售出鲜度R": round(g(met("ret_avg_r_0")), 4),
        "弹性(库存/需求)": round(el, 4),
        "弹性(在库/需求)": round(el_oh, 4),
        "弹性(在途/需求)": round(el_tr, 4),
        "去趋势弹性": round(lam, 4),
        "去趋势弹性(库存)": round(lam, 4),
        "去趋势弹性(在库)": round(lam_oh, 4),
        "去趋势弹性(在途)": round(lam_tr, 4),
        "判据": ("弹性" if apply_el else "比值"),
        "判据适用": ("弹性" if apply_el else "比值"),
        "去趋势lnD标准差": round(lam_sd, 4),
        "比值斜率": round(sl_ratio, 5),
        "比值斜率(库存)": round(sl_ratio, 5),
        "比值斜率(在库)": round(sl_ratio_oh, 5),
        "比值斜率(在途)": round(sl_ratio_tr, 5),
        "库存需求比_前": round(ratio_f, 4),
        "库存需求比_后": round(ratio_b, 4),
        "比_前": round(ratio_f, 4), "比_后": round(ratio_b, 4),
        "链利润": round(g(profit), 3),
        "前后比变化%": round(100 * (ratio_b - ratio_f) / max(ratio_f, 1e-9), 2),
        "响应滞后天": int(lag), "滞后处相关": round(lagc, 4),
        "零滞后相关": round(lagc0, 4) if lagc0 == lagc0 else None,
        "线上销量": round(float(gv(np.array(
            [[r.sold[o, 0] + r.sold[o, 1] for o in range(p_)]
             for r in recs]).sum(1))[0]), 4),
        "线下销量": round(float(gv(np.array(
            [[r.sold[p_ + s, 0] + r.sold[p_ + s, 1] for s in range(r_)]
             for r in recs]).sum(1))[0]), 4),
        "总销量": round(g(met("sold_total")), 4),
        "满足率": round(g(met("fill_rate")), 4),
        "外部选项%": round(100 * (1 - g(met("sold_total")) / g(D)), 2),
        "缺货天数": int((met("stockout_fresh")[idx] > 0.5).sum()),
        "报废合计": round(float(g(spoil)), 4),
        "报废率%": round(100 * float(g(spoil)) /
                         max(float(gv(order.sum(1))[0]), 1e-9), 3),
        "运费占利润%": round(100 * float(gv(frt_o.sum(1) + frt_r[:, 0])[0]) /
                             max(g(profit), 1e-9), 2),
        "内核OFC_I": round(float(gv(prof_o[:, 0])[0]), 3),
        "内核OFC_II": round(float(gv(prof_o[:, 1])[0]), 3),
        "内核零售": round(float(gv(prof_ret[:, 0])[0]), 3),
        "转移OFC_I": round(float(gv(prof_o[:, 0] + whole[:, 0])[0]), 3),
        "转移OFC_II": round(float(gv(prof_o[:, 1] + whole[:, 1])[0]), 3),
        "转移零售": round(float(gv(prof_ret[:, 0] - purch[:, 0])[0]), 3),
        "序列": dict(D=D, stock=stock, oh=oh, tr=tr, profit=profit,
                     order=order.sum(1), shelf=shelf, spoil=spoil,
                     lo=lo, hi=hi),
        "求值次数": int(sum(r.n_eval for r in recs)),
        "用时s": round(secs, 1),
    }
    return row


def build_report(rows: list) -> str:
    qs = sorted({r["Q_max"] for r in rows})
    sh = [s for s in SHAPES if any(r["shape"] == s for r in rows)]
    L = []
    L.append("=" * 120)
    L.append("表 E4-A  四种需求轨迹 × 两种产能：核心结果（分析窗口 [6,24] 日均）")
    L.append("=" * 120)
    cols = [("Q_max", 6), ("轨迹", 10), ("D窗口均值", 11), ("PiC窗口", 11),
            ("日均利润", 10), ("u合订", 9), ("占Q_max%", 10),
            ("总销量", 9), ("满足率", 9), ("外部选项%", 11)]
    L.append("  " + "".join(f"{c:>{w}}" for c, w in cols))
    L.append("-" * 120)
    for q in qs:
        for s in sh:
            r = next((x for x in rows if x["Q_max"] == q and x["shape"] == s), None)
            if r:
                L.append("  " + "".join(f"{str(r[c]):>{w}}" for c, w in cols))
        L.append("")
    L.append("=" * 120)
    L.append("表 E4-B  ★ 储备行为判据")
    L.append("  【趋势型需求 base/growth/decline】主判据 = 库存/需求比 的时间斜率（1/天）：")
    L.append("       >0 ⇒ 库存在相对需求变厚 = 提前储备；≈0 ⇒ 同比例跟随；<0 ⇒ 相对收紧")
    L.append("  【周期型需求 sine】主判据 = 去趋势弹性 d ln S~ / d ln D~ 与 响应滞后：")
    L.append("       弹性 >1 ⇒ 超比例响应；滞后 <0 ⇒ 库存领先需求（提前储备）")
    L.append("  ★ 对趋势型轨迹，去趋势弹性**不可解释**（lnD 与 t 共线，去趋势把变异一起剥掉）——")
    L.append("    表中用「判据」一栏标明该组应当读哪一列。")
    L.append("=" * 120)
    cols2 = [("Q_max", 6), ("轨迹", 8), ("判据", 6), ("比值斜率", 10),
             ("比值斜率(在库)", 14), ("比值斜率(在途)", 14),
             ("去趋势弹性", 12), ("去趋势lnD标准差", 16)]
    L.append("  " + "".join(f"{c:>{w}}" for c, w in cols2))
    L.append("-" * 120)
    for q in qs:
        for s in sh:
            r = next((x for x in rows if x["Q_max"] == q and x["shape"] == s), None)
            if r:
                L.append("  " + "".join(f"{str(r[c]):>{w}}" for c, w in cols2))
        L.append("")
    L.append("=" * 120)
    L.append("表 E4-C  库存/需求比的前后半段与响应滞后")
    L.append("=" * 120)
    cols3 = [("Q_max", 6), ("轨迹", 8), ("比_前", 9), ("比_后", 9),
             ("前后比变化%", 12), ("响应滞后天", 11), ("滞后处相关", 11),
             ("零滞后相关", 11), ("货架鲜度", 10), ("报废率%", 9)]
    L.append("  " + "".join(f"{c:>{w}}" for c, w in cols3))
    L.append("-" * 120)
    for q in qs:
        for s in sh:
            r = next((x for x in rows if x["Q_max"] == q and x["shape"] == s), None)
            if r:
                L.append("  " + "".join(f"{str(r[c]):>{w}}" for c, w in cols3))
        L.append("")
    L.append("  响应滞后天 = 使 corr(D(t), 库存(t+lag)) 最大的 lag（正=库存滞后于需求、")
    L.append("             负=库存领先于需求即提前储备）。**只对 sine 有信息量**：")
    L.append("             对单调的 growth/decline，任何 lag 的相关都接近 1，无判别力。")
    L.append("")
    L.append("=" * 120)
    L.append("表 E4-D  节点利润与服务（转移价口径，元/日）")
    L.append("=" * 120)
    cols4 = [("Q_max", 6), ("轨迹", 10), ("转移OFC_I", 12), ("转移OFC_II", 12),
             ("转移零售", 11), ("链利润", 10), ("发货份额I%", 12),
             ("线上销量", 10), ("线下销量", 10), ("缺货天数", 10)]
    L.append("  " + "".join(f"{c:>{w}}" for c, w in cols4))
    L.append("-" * 120)
    for q in qs:
        for s in sh:
            r = next((x for x in rows if x["Q_max"] == q and x["shape"] == s), None)
            if r:
                L.append("  " + "".join(f"{str(r[c]):>{w}}" for c, w in cols4))
        L.append("")
    return "\n".join(L)


def build_index(rows: list) -> str:
    keys = [k for k in rows[0].keys() if k != "序列"]
    out = [";".join(keys)]
    for r in sorted(rows, key=lambda r: (r["Q_max"], r["shape"])):
        out.append(";".join(str(r[k]) for k in keys))
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--H", type=int, default=8)
    ap.add_argument("--L-o", dest="L_o", type=int, nargs=2, default=(2, 2))
    ap.add_argument("--L-os", dest="L_os", type=int, nargs=2, default=(2, 3))
    ap.add_argument("--strategy", type=int, nargs=2, default=(0, 1))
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
    ap.add_argument("--outdir", default=str(ROOT / "data" / "E4"))
    args = ap.parse_args(argv)

    OUT = Path(args.outdir)
    OUT.mkdir(parents=True, exist_ok=True)
    qs = sorted(float(q) for q in args.Q)
    shapes = [args.only] if args.only else list(SHAPES)
    combos = [(q, s) for q in qs for s in shapes]

    if args.report:
        rows = []
        for q, s in combos:
            f = OUT / f"{tag_of(q, s)}.npz"
            if f.exists():
                rows.append(_row_from_npz(f))
        if not rows:
            print(f"{OUT} 下没有 npz")
            return 1
        _write_all(OUT, rows)
        return 0

    print("=" * 120)
    print("数值实验 4：时变需求下的储备行为")
    print(f"  Q_max ∈ {qs}   D(k) ∈ {shapes}   共 {len(combos)} 组")
    print(f"  固定 K={args.K}，H={args.H}，L^o={tuple(args.L_o)}，"
          f"L^(o,s)={tuple(args.L_os)}，strategy={tuple(args.strategy)}")
    print(f"  求解：第1步 {args.algo}(12维,预算{args.budget}) + 第2步 {args.refine}，seed={args.seed}")
    print("=" * 120)
    t0 = time.time()
    rows = []
    for i, (q, s) in enumerate(combos, 1):
        tag = tag_of(q, s)
        print(f"\n[{i}/{len(combos)}] Q_max={q:g}  D={s}（{SHAPE_CN[s]}）  ({tag})",
              flush=True)
        recs, pi, secs, C, cb = run_case(q, s, args)
        row = analyse(recs, pi, C, cb, secs, q, s)
        rows.append(row)
        print(f"      Π^C(全期)={pi:>10.2f}  窗口累计={row['PiC窗口']:>9.2f}"
              f"  u合订={row['u合订']:>6.3f}  弹性={row['弹性(库存/需求)']:>6.3f}"
              f"  去趋势弹性={row['去趋势弹性(库存)']:>7.3f}"
              f"  滞后={row['响应滞后天']:>3d}天  用时={secs:>5.0f}s", flush=True)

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
    shape = str(np.ravel(z["meta_demand_shape"])[0])
    K = int(np.ravel(A("meta_K"))[0])
    lo = max(int(np.ravel(A("meta_awl_lo"))[0]), 1)
    hi = min(int(np.ravel(A("meta_awl_hi"))[0]), K)
    idx = np.arange(lo - 1, hi); W = len(idx)
    g = lambda a: float(np.mean(np.asarray(a)[idx]))
    gv = lambda a: float(np.mean(np.asarray(a)[idx]))
    D = A("D"); dec = A("dec"); shp = A("shipped"); s01 = shp[:, 0, :]
    oh = (A("ofc_oh_fresh") + A("ofc_oh_near")).sum(1) + \
         (A("ret_oh_fresh") + A("ret_oh_near"))[:, 0]
    tr = A("ofc_transit").sum(1) + A("ret_transit")[:, 0]
    stock = oh + tr
    ret_col = A("st3_ret")[:, 0, :, 0]
    fi = np.arange(ret_col.shape[1], dtype=float)
    shelf = np.array([float(fi @ ret_col[k]) / max(ret_col[k].sum(), 1e-9)
                      for k in range(ret_col.shape[0])])
    frt = A("ofc_freight").sum(1) + A("ret_freight")[:, 0]
    t = np.arange(1, W + 1, dtype=float)
    Dw, sw, ohw, trw = D[idx], stock[idx], oh[idx], tr[idx]
    h = max(W // 2, 1)
    ratio_f = float(np.mean(sw[:h] / np.maximum(Dw[:h], 1e-9)))
    ratio_b = float(np.mean(sw[h:] / np.maximum(Dw[h:], 1e-9)))
    lag, lagc, lagc0 = _best_lag(Dw, sw)
    row = {
        "标签": f"Q{q:g}_D{shape}", "Q_max": q, "shape": shape,
        "轨迹": SHAPE_CN[shape], "K": K, "H": int(np.ravel(A("meta_H"))[0]),
        "窗口": f"[{lo},{hi}]",
        "D窗口均值": round(float(Dw.mean()), 3),
        "D窗口首": round(float(Dw[0]), 3), "D窗口末": round(float(Dw[-1]), 3),
        "PiC全期": round(float(A("pi_c")[0]), 2),
        "PiC窗口": round(float(A("profit")[idx].sum()), 2),
        "日均利润": round(g(A("profit")), 3),
        "û合订": round(gv(dec[:, 0:2].sum(1)), 4),
        "u合订": round(gv(A("ofc_order").sum(1)), 4),
        "占Q_max%": round(100 * gv(A("ofc_order").sum(1)) / q, 2),
        "发货": round(gv(s01.sum(1)), 4),
        "发货份额I%": round(100 * float(s01[idx, 0].sum()) /
                            max(float(s01[idx].sum()), 1e-9), 2),
        "p_f^s": round(gv(dec[:, 8]), 4), "p_n^s": round(gv(dec[:, 9]), 4),
        "p_f^I": round(gv(dec[:, 2]), 4), "p_f^II": round(gv(dec[:, 4]), 4),
        "在库": round(g(oh), 4), "在途": round(g(tr), 4),
        "库存合计": round(g(stock), 4),
        "在库占%": round(100 * g(oh) / max(g(stock), 1e-9), 2),
        "货架鲜度": round(g(shelf), 4),
        "售出鲜度R": round(g(A("ret_avg_r")[:, 0]), 4),
        "弹性(库存/需求)": round(_elasticity(Dw, sw), 4),
        "弹性(在库/需求)": round(_elasticity(Dw, ohw), 4),
        "弹性(在途/需求)": round(_elasticity(Dw, trw), 4),
        "去趋势弹性": round(_resid_elasticity(t, Dw, sw)[0], 4),
        "去趋势弹性(库存)": round(_resid_elasticity(t, Dw, sw)[0], 4),
        "去趋势弹性(在库)": round(_resid_elasticity(t, Dw, ohw)[0], 4),
        "去趋势弹性(在途)": round(_resid_elasticity(t, Dw, trw)[0], 4),
        "判据": ("弹性" if _resid_elasticity(t, Dw, sw)[1] > 0.15 else "比值"),
        "判据适用": ("弹性" if _resid_elasticity(t, Dw, sw)[1] > 0.15 else "比值"),
        "去趋势lnD标准差": round(_resid_elasticity(t, Dw, sw)[1], 4),
        "比值斜率": round(_ratio_slope(t, Dw, sw), 5),
        "比值斜率(库存)": round(_ratio_slope(t, Dw, sw), 5),
        "比值斜率(在库)": round(_ratio_slope(t, Dw, ohw), 5),
        "比值斜率(在途)": round(_ratio_slope(t, Dw, trw), 5),
        "库存需求比_前": round(ratio_f, 4), "库存需求比_后": round(ratio_b, 4),
        "比_前": round(ratio_f, 4), "比_后": round(ratio_b, 4),
        "链利润": round(g(A("profit")), 3),
        "前后比变化%": round(100 * (ratio_b - ratio_f) / max(ratio_f, 1e-9), 2),
        "响应滞后天": int(lag), "滞后处相关": round(lagc, 4),
        "零滞后相关": round(lagc0, 4) if lagc0 == lagc0 else None,
        "线上销量": round(gv((A("ofc_q_f") + A("ofc_q_n")).sum(1)), 4),
        "线下销量": round(gv((A("ret_q_f") + A("ret_q_n")).sum(1)), 4),
        "总销量": round(g(A("sold_total")), 4),
        "满足率": round(g(A("fill_rate")), 4),
        "外部选项%": round(100 * (1 - g(A("sold_total")) / g(D)), 2),
        "缺货天数": int((A("stockout_fresh")[idx] > 0.5).sum()),
        "报废合计": round(g(A("spoil")), 4),
        "报废率%": round(100 * g(A("spoil")) /
                         max(gv(A("ofc_order").sum(1)), 1e-9), 3),
        "运费占利润%": round(100 * g(frt) / max(g(A("profit")), 1e-9), 2),
        "内核OFC_I": round(g(A("ofc_profit")[:, 0]), 3),
        "内核OFC_II": round(g(A("ofc_profit")[:, 1]), 3),
        "内核零售": round(g(A("ret_profit")[:, 0]), 3),
        "转移OFC_I": round(g(A("ofc_profit_node")[:, 0]), 3),
        "转移OFC_II": round(g(A("ofc_profit_node")[:, 1]), 3),
        "转移零售": round(g(A("ret_profit_node")[:, 0]), 3),
        "序列": dict(D=D, stock=stock, oh=oh, tr=tr, profit=A("profit"),
                     order=A("ofc_order").sum(1), shelf=shelf,
                     spoil=A("spoil"), lo=lo, hi=hi),
        "求值次数": int(A("n_eval").sum()),
        "用时s": round(float(A("seconds").sum()), 1),
    }
    return row


def _write_all(OUT: Path, rows: list) -> None:
    txt = build_report(rows)
    print("\n" + txt)


if __name__ == "__main__":
    raise SystemExit(main())