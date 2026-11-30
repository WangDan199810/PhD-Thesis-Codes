# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")


import argparse
import csv
import os
import time

import numpy as np

SEP = ";"
_BLOCK_TAGS = "CDEFG"


def _f(z, key, default=None):
    return float(z[key][0]) if key in z.files else default


def _s(z, key, fmt="{:.2f}", default="—"):
    v = _f(z, key, None)
    return default if v is None else fmt.format(v)


def _vec(z, key, fmt="{:.2f}", default="—"):
    if key not in z.files:
        return default
    return "[" + ", ".join(fmt.format(float(v)) for v in np.ravel(z[key])) + "]"


def _arr(z, key, width=None, K=None) -> np.ndarray:
    K = len(z["dec"]) if K is None else K
    if key in z.files:
        a = np.asarray(z[key], dtype=np.float64)
        if a.ndim == 1:
            a = a.reshape(K, -1)
        return a
    return np.full((K, 1 if width is None else width), np.nan)


def _flat(z, key, K=None) -> np.ndarray:
    K = len(z["dec"]) if K is None else K
    if key not in z.files:
        return np.full((K, 1), np.nan)
    return np.asarray(z[key], dtype=np.float64).reshape(K, -1)


def _window(z) -> tuple:
    K = len(z["dec"])
    lo = int(_f(z, "meta_awl_lo", 1) or 1)
    hi = int(_f(z, "meta_awl_hi", K) or K)
    return max(lo, 1), min(hi, K)


def _sel(z) -> np.ndarray:
    lo, hi = _window(z)
    return np.arange(lo - 1, hi)


def _meta_nodes(z) -> tuple:
    n_ofc = int(_f(z, "meta_n_ofc", 0) or 0)
    n_ret = int(_f(z, "meta_n_ret", 0) or 0)
    if n_ofc == 0:
        n_ofc = int(z["ofc_order"].shape[1]) if "ofc_order" in z.files else 2
    if n_ret == 0:
        n_ret = max(int(z["sold"].shape[1]) - n_ofc, 1) if "sold" in z.files else 1
    return n_ofc, n_ret


def print_header(z, path: str = "") -> None:
    K = int(_f(z, "meta_K", len(z["dec"])) or len(z["dec"]))
    lo, hi = _window(z)
    w = _sel(z)
    pi_all = float(z["profit"].sum())
    pi_win = float(np.asarray(z["profit"], dtype=np.float64)[w].sum())
    print("=" * 118)
    print("集中式效率基准 Π^C —— 结果回放")
    if path:
        mt = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(path)))
        print(f"文件：{path}, 日期（{mt}）")
    print("=" * 118)
    print("参数:\n"
          f" L^o={_vec(z,'meta_L_o','{:.0f}')}, "
          f"L^(o,s)={_vec(z,'meta_L_os','{:.0f}')}, "
          f"batch strategy={_vec(z,'meta_strategy','{:.0f}')};\n"
          f" R={_s(z,'meta_R','{:.0f}')}, r_th={_s(z,'meta_r_th','{:.0f}')}, "
          f"c_R={_s(z,'meta_c_R')}, c_o={_s(z,'meta_c_o')}, c_s={_s(z,'meta_c_s')}, "
          f"h={_s(z,'meta_h')}, δ={_s(z,'meta_delta')}, "
          f"Q_max={_s(z,'meta_Q_max','{:.0f}')};\n"
          f" w^o（报告用转移价，只影响节点分配、不影响 Π^C）={_vec(z,'meta_w_transfer')} 元/件;\n"
          f" 运输成本（谁订货谁付）: c_T^o(供应商→OFC)={_s(z,'meta_c_T_o')} 元/件, "
          f"c_T^(o,s)(OFC→零售商)={_vec(z,'meta_c_T_s')} 元/件 "
          f"= c_T_s0 {_s(z,'meta_c_T_s0')} + {_s(z,'meta_c_T_s_kappa')}×"
          f"(L^s_max − L^(o,s)) 快件加价;\n"
          f" D(k)={z['meta_demand_shape'][0] if 'meta_demand_shape' in z.files else '—'}, "
          f"价格上限={_s(z,'meta_price_ceil')}, "
          f"初值模式={z['meta_init_mode'][0] if 'meta_init_mode' in z.files else '—'}"
          f"(scale={_s(z,'meta_init_scale')}, "
          f"pipeline={bool(_f(z,'meta_init_pipeline',1))});\n"
          f" aF_o={_vec(z,'meta_aF_o')}, aN_o={_vec(z,'meta_aN_o')}, "
          f"bF_o={_s(z,'meta_bF_o')}, bN_o={_s(z,'meta_bN_o')}, "
          f"aF_s={_s(z,'meta_aF_s')}, aN_s={_s(z,'meta_aN_s')}, "
          f"bF_s={_s(z,'meta_bF_s')}, bN_s={_s(z,'meta_bN_s')}, "
          f"λ={_s(z,'meta_lam')}; K={K}, H={_s(z,'meta_H','{:.0f}')}")
    print(f"分析窗口 AWL = [{lo}, {hi}]（共 {hi-lo+1} 天）：前 {lo-1} 天为预热期、"
          f"后 {K-hi} 天为末端清算期，均不计入分析；仿真与优化目标仍是全期 {K} 天。")
    print(f"窗口内总利润 Π^C = {pi_win:.4f}（日均 {pi_win/(hi-lo+1):.4f}）")
    print(f"全期总利润 Π^C = {pi_all:.4f}（日均 {pi_all/K:.4f}；"
          f"含预热期与末端清算，**不用于论文结论**）")


def _ofc_pl_cols(detail: bool):
    rev = ([("新鲜销售", "ofc_rev_f", +1), ("临期销售", "ofc_rev_n", +1)]
           if detail else [("销售", "ofc_rev", +1)])
    return rev + [("批发收入", "ofc_whole_rev", +1),
                  ("采购", "ofc_proc", -1), ("运输", "ofc_freight", -1),
                  ("运营", "ofc_op", -1), ("仓储", "ofc_hold", -1),
                  ("总计", "ofc_profit_node", +1)]


def _ret_pl_cols(detail: bool):
    rev = ([("新鲜销售", "ret_rev_f", +1), ("临期销售", "ret_rev_n", +1)]
           if detail else [("销售", "ret_rev", +1)])
    return rev + [("批发采购", "ret_purchase", -1), ("运输", "ret_freight", -1),
                  ("运营", "ret_op", -1), ("仓储", "ret_hold", -1),
                  ("总计", "ret_profit_node", +1)]


def _width(key, n_ofc, n_ret) -> int:
    return n_ret if key.startswith("ret_") else n_ofc


def _table_decisions(z, dec, idx, D, n_ofc, n_ret) -> tuple:
    hdr = ["day", "D(k)"]
    for o in range(n_ofc):
        hdr += [f"û^{o+1}", f"u^{o+1}"]
    for o in range(n_ofc):
        hdr += [f"p_f^{o+1}", f"p_n^{o+1}"]
    for o in range(n_ofc):
        hdr += [f"û^{o+1}s", f"u^{o+1}s"]
    for s in range(n_ret):
        hdr += [f"p_f^s{s+1}", f"p_n^s{s+1}"]

    order = _arr(z, "ofc_order", n_ofc)
    ship = _flat(z, "shipped")
    rows = []
    for i in idx:
        row = [f"{i+1}", f"{D[i]:.2f}"]
        for o in range(n_ofc):
            row += [f"{dec[i, o]:.4f}", f"{order[i, o]:.4f}"]
        for o in range(n_ofc):
            row += [f"{dec[i, 2 + 2 * o]:.4f}", f"{dec[i, 3 + 2 * o]:.4f}"]
        for o in range(n_ofc):
            row += [f"{dec[i, 6 + o]:.4f}", f"{ship[i, o]:.4f}"]
        for s in range(n_ret):
            row += [f"{dec[i, 8 + 2 * s]:.4f}", f"{dec[i, 9 + 2 * s]:.4f}"]
        rows.append(row)
    return hdr, rows


def _table_pl(z, dec, idx, D, n_ofc, n_ret, detail: bool) -> tuple:
    blocks = [[(f"OFC{o+1}-{nm}", key, sg, o)
               for nm, key, sg in _ofc_pl_cols(detail)] for o in range(n_ofc)]
    blocks += [[(f"零售商{s+1}-{nm}", key, sg, s)
                for nm, key, sg in _ret_pl_cols(detail)] for s in range(n_ret)]
    hdr = ["day", "D(k)"] + [c[0] for b in blocks for c in b]

    cache = {}
    for b in blocks:
        for _, key, _, _ in b:
            if key not in cache:
                cache[key] = _arr(z, key, _width(key, n_ofc, n_ret))
    rows = []
    for i in idx:
        row = [f"{i+1}", f"{D[i]:.2f}"]
        for b in blocks:
            for _, key, sg, j in b:
                row.append(f"{cache[key][i, j] * sg:.4f}")
        rows.append(row)

    tail = []
    if "ofc_freight" in z.files:
        of = np.nansum(_arr(z, "ofc_freight", n_ofc)[idx], axis=0)
        rf = np.nansum(_arr(z, "ret_freight", n_ret)[idx], axis=0)
        tail.append("窗口内运输成本合计："
                    + "，".join(f"OFC{o+1} 供应商→OFC {of[o]:.2f}"
                                for o in range(n_ofc))
                    + "；"
                    + "，".join(f"零售商{s+1} OFC→零售商 {rf[s]:.2f}"
                                for s in range(n_ret))
                    + f"；全链运费 {of.sum()+rf.sum():.2f}")
    return hdr, rows, tail


def _stage_mat(z, tau: int, node: str, i: int, j: int):
    key = f"st{tau}_{node}"
    if key not in z.files:
        return None
    a = np.asarray(z[key], dtype=np.float64)
    return a[i, j]


def _split(mat, r_th: int, prev=None) -> dict:
    if mat is None:
        return dict(fresh=np.nan, near=np.nan, transit=np.nan, arrive=np.nan)
    col = mat[:, 0]
    arrive = (float("nan") if prev is None else float(prev[2:, 1].sum()))
    return dict(fresh=float(col[r_th:].sum()),
                near=float(col[1:r_th].sum()),
                transit=float(mat[:, 1:].sum()),
                arrive=arrive)


def _node_block(z, node: str, j: int, is_ofc: bool, r_th: int, idx, D,
                n_ofc: int, n_ret: int) -> tuple:
    hdr = ["day", "D(k)", "τ=0新鲜", "τ=0临期", "τ=1到货量", "τ=1在途量",
           "τ=1报废量"]
    if is_ofc:
        hdr += ["τ=1新鲜", "τ=1临期", "τ=2协商采购量", "τ=2发货量",
                "τ=2新鲜", "τ=2临期"]
    else:
        hdr += ["τ=2协商采购量", "τ=1&2新鲜", "τ=1&2临期"]
    hdr += ["τ=3新鲜销量", "τ=3临期销量"]

    spoil = _arr(z, "ofc_spoil" if is_ofc else "ret_spoil",
                 n_ofc if is_ofc else n_ret)
    q_f = _arr(z, "ofc_q_f" if is_ofc else "ret_q_f", n_ofc if is_ofc else n_ret)
    q_n = _arr(z, "ofc_q_n" if is_ofc else "ret_q_n", n_ofc if is_ofc else n_ret)
    ship = _arr(z, "ofc_ship", n_ofc)
    order = _arr(z, "ofc_order", n_ofc)
    shipped_all = _flat(z, "shipped")

    node = "ofc" if is_ofc else "ret"
    rows = []
    for pos, i in enumerate(idx):
        prev = (_stage_mat(z, 3, node, i - 1, j) if pos > 0 else None)
        s0 = _split(_stage_mat(z, 0, node, i, j), r_th)
        s1 = _split(_stage_mat(z, 1, node, i, j), r_th)
        s2 = _split(_stage_mat(z, 2, node, i, j), r_th)
        arrive = (float("nan") if prev is None else float(prev[2:, 1].sum()))
        row = [f"{i+1}", f"{D[i]:.2f}",
               f"{s0['fresh']:.4f}", f"{s0['near']:.4f}",
               ("N/A" if arrive != arrive else f"{arrive:.4f}"),
               f"{s1['transit']:.4f}", f"{spoil[i, j]:.4f}"]
        if is_ofc:
            row += [f"{s1['fresh']:.4f}", f"{s1['near']:.4f}",
                    f"{order[i, j]:.4f}", f"{ship[i, j]:.4f}",
                    f"{s2['fresh']:.4f}", f"{s2['near']:.4f}"]
        else:
            row += [f"{float(shipped_all[i, j*n_ofc:(j+1)*n_ofc].sum()):.4f}",
                    f"{s1['fresh']:.4f}", f"{s1['near']:.4f}"]
        row += [f"{q_f[i, j]:.4f}", f"{q_n[i, j]:.4f}"]
        rows.append(row)
    return hdr, rows


def _service_block(z, idx, n_ofc, n_ret) -> tuple:
    hdr = ["day", "D(k)", "满足率", "潜在需求", "实际销量",
           "新鲜缺货", "全档缺货", "零售商在库新鲜", "零售商在库临期"]
    for s in range(n_ret):
        hdr.append(f"零售商{s+1}售出平均鲜度")
    for o in range(n_ofc):
        hdr.append(f"OFC{o+1}线上售出平均鲜度")
    for o in range(n_ofc):
        hdr.append(f"γ_OFC{o+1}")
    for s in range(n_ret):
        hdr.append(f"γ_零售商{s+1}")

    fr = _arr(z, "fill_rate")
    pot = _arr(z, "potential_demand")
    act = _arr(z, "sold_total")
    sof = _arr(z, "stockout_fresh")
    soa = _arr(z, "stockout_any")
    rof = _arr(z, "ret_onhand_fresh")
    ron = _arr(z, "ret_onhand_near")
    rav = _arr(z, "ret_avg_r", n_ret)
    oav = _arr(z, "ofc_avg_r", n_ofc)
    gam_o = _arr(z, "gamma_o", n_ofc)
    gam_s = _arr(z, "gamma_s", n_ret)

    rows = []
    for i in idx:
        row = [f"{i+1}", f"{z['D'][i]:.2f}", f"{fr[i, 0]:.4f}",
               f"{pot[i, 0]:.4f}", f"{act[i, 0]:.4f}",
               f"{sof[i, 0]:.0f}", f"{soa[i, 0]:.0f}",
               f"{rof[i, 0]:.4f}", f"{ron[i, 0]:.4f}"]
        for s in range(n_ret):
            row.append(f"{rav[i, s]:.4f}")
        for o in range(n_ofc):
            row.append(f"{oav[i, o]:.4f}")
        for o in range(n_ofc):
            row.append(f"{gam_o[i, o]:.4f}")
        for s in range(n_ret):
            row.append(f"{gam_s[i, s]:.4f}")
        rows.append(row)

    tail = []
    if "fill_rate" in z.files:
        f = fr[idx, 0]
        n_so = int((sof[idx, 0] > 0.5).sum())
        tail.append(f"窗口内：满足率 均值 {np.nanmean(f):.4f}、"
                    f"最低 {np.nanmin(f):.4f}；"
                    f"新鲜档缺货 {n_so}/{len(idx)} 天；"
                    f"零售商售出平均鲜度 均值 "
                    f"{np.nanmean(rav[idx]):.4f}；"
                    f"线上售出平均鲜度 均值 {np.nanmean(oav[idx]):.4f}；"
                    f"γ 均值 线上 {np.nanmean(gam_o[idx]):.4f} / "
                    f"线下 {np.nanmean(gam_s[idx]):.4f}")
    return hdr, rows, tail


def _print_table(title: str, hdr, rows, note: str = "", tail=None) -> None:
    print("\n" + "-" * 118)
    print(title)
    if note:
        print(note)
    print("-" * 118)
    widths = [max(len(h), *(len(r[j]) for r in rows)) if rows else len(h)
              for j, h in enumerate(hdr)]
    line = " | ".join(h.rjust(widths[j]) for j, h in enumerate(hdr))
    print(line)
    print("-" * len(line))
    for r in rows:
        print(" | ".join(r[j].rjust(widths[j]) for j in range(len(hdr))))
    for t in (tail or ()):
        print(f"  {t}")


def print_level1(z, dec: np.ndarray, D: np.ndarray) -> None:
    n_ofc, n_ret = _meta_nodes(z)
    idx = _sel(z)

    hdr, rows = _table_decisions(z, dec, idx, D, n_ofc, n_ret)
    _print_table("决策变量（基本）", hdr, rows,
                 "  û=目标订购/发货量，u=受 Q_max（订购）或 Cap（发货）约束后的实际量")

    hdr, rows, tail = _table_pl(z, dec, idx, D, n_ofc, n_ret, detail=False)
    _print_table("收入 / 支出 / 总计（基本，元；收入为正、支出为负，逐行相加 = 总计）",
                 hdr, rows, tail=tail)


def print_level2(z, dec: np.ndarray, D: np.ndarray, csv_path: str,
                 path: str = "", only: str = None) -> str:
    n_ofc, n_ret = _meta_nodes(z)
    r_th = int(_f(z, "meta_r_th", 3) or 3)
    idx = _sel(z)
    lo, hi = _window(z)
    K = len(dec)

    t_dec = _table_decisions(z, dec, idx, D, n_ofc, n_ret)
    t_pl = _table_pl(z, dec, idx, D, n_ofc, n_ret, detail=True)
    t_nodes = [(_BLOCK_TAGS[o], "ofc", o, True) for o in range(n_ofc)]
    t_nodes += [(_BLOCK_TAGS[n_ofc + s], "ret", s, False) for s in range(n_ret)]
    t_svc = _service_block(z, idx, n_ofc, n_ret)

    pref = (only or "").strip().upper()
    blocks = []
    if pref in ("", "ALL", "A"):
        blocks.append(("A", "决策变量",
                       "û=目标订购/发货量，u=Q_max/Cap 约束后的实际量", t_dec))
    if pref in ("", "ALL", "B"):
        blocks.append(("B", "收入 / 支出 / 总计（元）",
                       "收入拆成新鲜/临期销售；支出为负；逐行相加 = 总计", t_pl))
    if pref in ("", "ALL") or pref in _BLOCK_TAGS:
        for tag, node, j, is_ofc in t_nodes:
            if pref not in ("", "ALL", tag):
                continue
            hdr, rows = _node_block(z, node, j, is_ofc, r_th, idx, D,
                                    n_ofc, n_ret)
            name = f"OFC {j+1}" if is_ofc else f"零售商 {j+1}"
            if is_ofc:
                note = ("库存/在途/销量均为对应阶段边界的量；报废发生在阶段 1。"
                        "OFC 块的 τ=3 销量只含线上对消费者的销售；"
                        "发往零售商的货已体现在 τ=2 发货量里（B2B 交割 ≠ 销售）。")
            else:
                note = ("库存/在途/销量均为对应阶段边界的量；报废发生在阶段 1。"
                        "零售商是最下游，阶段 2 只收货不发货，故无 τ=2 发货量；"
                        "且零售商在阶段 2 只在途入库、在库不变，故 τ=1 与 τ=2 "
                        "的在库相同，合并为 τ=1&2。")
            blocks.append((tag, name, note, (hdr, rows)))
    if pref in ("", "ALL", "H"):
        blocks.append(("H", "服务水平指标",
                       "满足率 = 实际销量 / 反事实潜在需求（货架按物理可达的最鲜度"
                       "铺货时的 MNL 需求，不含主动不购买）；"
                       "缺货 = 阶段 1 后零售商新鲜档在库为 0", t_svc))
    if not blocks:
        raise SystemExit(f"未知块名 {only!r}；可选：A B {' '.join(_BLOCK_TAGS)} H")

    return csv_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default=None)
    ap.add_argument("--level", type=int, default=1, choices=[1, 2])
    ap.add_argument("--csv", default=None)
    ap.add_argument("--block", default=None, metavar="块名")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    import glob
    if args.path is None:
        cands = sorted(glob.glob("*.npz"), key=os.path.getmtime, reverse=True)
        if not cands:
            print("当前目录下没有 .npz 结果文件。")
            print("请先运行求解，例如：")
            print("    python3 centralized_benchmark.py --out run.npz")
            return 2
        args.path = cands[0]
        print(f"（未指定文件，自动选用最新的：{args.path}）\n")
    elif not os.path.exists(args.path):
        print(f"找不到文件：{args.path}")
        cands = sorted(glob.glob("*.npz"), key=os.path.getmtime, reverse=True)
        if cands:
            print("当前目录下可用的 npz：")
            for c in cands:
                try:
                    zz = np.load(c)
                    print(f"    {c}   Π^C={float(zz['pi_c'][0]):.2f}  K={len(zz['dec'])}")
                except Exception:
                    print(f"    {c}   （无法读取）")
        return 2

    if args.list:
        cands = sorted(glob.glob("*.npz"), key=os.path.getmtime, reverse=True)
        print(f"{'文件':<34} {'Π^C':>12} {'K':>4} {'H':>4}  {'需求':<8} 求解设置")
        print("-" * 96)
        for c in cands:
            try:
                zz = np.load(c)
                algo = zz["meta_global_algo"][0] if "meta_global_algo" in zz.files else "—"
                ref = zz["meta_refine"][0] if "meta_refine" in zz.files else "—"
                H = int(zz["meta_H"][0]) if "meta_H" in zz.files else (
                    int(zz["meta_W"][0]) if "meta_W" in zz.files else -1)
                shp = zz["meta_demand_shape"][0] if "meta_demand_shape" in zz.files else "—"
                print(f"{c:<34} {float(zz['pi_c'][0]):>12.2f} "
                      f"{len(zz['dec']):>4} {H:>4}  {shp:<8} {algo}+{ref}")
            except Exception as ex:
                print(f"{c:<34} {'读取失败':>12}   {ex}")
        return 0

    z = np.load(args.path, allow_pickle=False)
    dec = np.asarray(z["dec"], dtype=np.float64)
    D = np.asarray(z["D"], dtype=np.float64)

    print_header(z, args.path)
    print_level1(z, dec, D)
    if args.level >= 2:
        csv_path = args.csv or (os.path.splitext(args.path)[0] + "_明细.csv")
        missing = [kk for kk in ("ofc_order", "ofc_freight", "ret_freight",
                                 "ofc_whole_rev", "ret_purchase",
                                 "ofc_profit_node", "st1_ofc", "fill_rate")
                   if kk not in z.files]
        if missing:
            print(f"\n⚠ 该 npz 缺少明细字段 {missing}，明细表会出现 nan/空列。")
            print("  这些字段随运费与服务指标一起加入，请用当前版本的")
            print("  centralized_benchmark.py 重新求解。")
        print_level2(z, dec, D, csv_path, path=args.path, only=args.block)
    lo, hi = _window(z)
    idx = _sel(z)
    pi_w = float(np.asarray(z["profit"], dtype=float)[idx].sum())
    print("\n" + "=" * 118)
    print(f"Π^C(窗口 {lo}~{hi}) = {pi_w:.4f}"
          f"    Π^C(全期 1~{len(z['dec'])}) = {float(z['profit'].sum()):.4f}")
    print("=" * 118)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())