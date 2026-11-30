# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import os
import shutil

import numpy as np

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

SHOW_FIGS = True
SAVE_FIGS = False

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_NPZ = os.path.join(HERE, "基准情形.npz")
DEFAULT_OUTDIR = HERE

C_OFC1 = "#083519"
C_OFC2 = "#1F4E9C"
C_RET1 = "#A32020"
C_BLACK = "#000000"
C_GRAY1 = "#5F5F5F"
C_GRAY2 = "#9A9A9A"
C_SHADE = "#EFEFEF"
C_GRID = "#D8D8D8"
C_AXIS = "#333333"
C_TEXT_NOTE = "#333333"

FIG_W = 6.30
FIG1_SIZE = (FIG_W, 5.25)
FIG2_SIZE = (FIG_W, 6.30)
FIG_FLOW_SIZE = (FIG_W, 5.70)
FIG6_SIZE = (FIG_W, 5.75)
DPI = 600

FS_BASE = 9.0
FS_LABEL = 9.0
FS_TICK = 8.0
FS_LEGEND = 7.5
FS_LEGEND_S = 6.8
FS_TITLE = 8.5
FS_NOTE = 7.0

LW = 1.0
LW_THIN = 0.8
MS = 3.0
DASH = (0, (4.0, 2.2))
DASHDOT = (0, (5.0, 1.8, 1.2, 1.8))

MONO = [
    ("#000000", "-",   "o", True),
    ("#000000", DASH,  "o", False),
    ("#6B6B6B", "-",   "s", True),
    ("#6B6B6B", DASH,  "s", False),
    ("#9C9C9C", "-",   "^", True),
    ("#9C9C9C", DASH,  "^", False),
    ("#3A3A3A", "-.",  "D", True),
]

def _st(i: int) -> tuple:
    return MONO[i % len(MONO)]

AXIS_PAD = 0.06
CLIP_RATIO = 1e9
EXTEND_TOL = 0.55

X_TICKS_ALL = list(range(1, 31))

LBL_DAYS = "Дни"
LBL_DAY = r"Дни"
UNIT = "кг"
LBL_ORDER = f"Объём заказа, {UNIT}"
LBL_SHIP = f"Объём отгрузки, {UNIT}"
LBL_PRICE = f"Цена, юани/{UNIT}"
LBL_QTY = f"Количество, {UNIT}"
LBL_PROFIT = "Прибыль, юани/день"
LBL_REVENUE = "Выручка, юани/день"

NODE_NAME = {"ofc1": "OFC I", "ofc2": "OFC II", "ret1": "Розничный магазин"}
NODE_COLOR = {"ofc1": C_OFC1, "ofc2": C_OFC2, "ret1": C_RET1}

P_0 = "(а)"
P_1 = "(б)"
P_2 = "(в)"
P_3 = "(г)"

LEG_PF = r"$p_f$: свежая категория"
LEG_PN = r"$p_n$: категория с истекающим сроком"

NOTE_SHADE = r"Серый фон: дни вне аналитического окна $[6;\,24]$"
NOTE_CLIP = "{tri}: значение выходит за пределы шкалы"
TRI = r"$\blacktriangle$"

def note_text(clipped: bool) -> str:
    parts = [NOTE_SHADE] + ([NOTE_CLIP.format(tri=TRI)] if clipped else [])
    return "; ".join(parts) + "."

TEX_PREAMBLE = (r"\usepackage[T2A]{fontenc}"
                r"\usepackage[english,russian]{babel}"
                r"\usepackage{amsmath}"
                r"\usepackage{amssymb}")

def setup_rendering(force_mathtext: bool = False) -> str:
    global TRI
    matplotlib.rcParams.update({
        "font.size": FS_BASE,
        "axes.labelsize": FS_LABEL,
        "axes.titlesize": FS_TITLE,
        "axes.unicode_minus": False,
        "legend.fontsize": FS_LEGEND,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "axes.linewidth": 0.7,
        "grid.color": C_GRID,
        "grid.linewidth": 0.45,
        "grid.linestyle": "-",
        "grid.alpha": 1.0,
        "legend.frameon": False,
        "legend.handlelength": 1.9,
        "legend.handletextpad": 0.45,
        "legend.columnspacing": 1.1,
        "legend.labelspacing": 0.30,
        "legend.borderaxespad": 0.25,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "mathtext.fontset": "cm",
        "text.latex.preamble": TEX_PREAMBLE,
    })
    if not force_mathtext and shutil.which("latex") and shutil.which("dvipng"):
        backup = dict(matplotlib.rcParams)
        try:
            matplotlib.rcParams["text.usetex"] = True
            probe = plt.figure(figsize=(1.4, 0.6))
            probe.text(0.05, 0.35, r"Проверка: $\hat{u}^{o,1}(k)$, $\tau=3$")
            probe.canvas.draw()
            plt.close(probe)
            TRI = r"$\blacktriangle$"
            return "usetex"
        except Exception as ex:
            matplotlib.rcParams.update(backup)
    matplotlib.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "mathtext.default": "it",
    })
    TRI = "▲"
    return "mathtext"

def load_npz(path: str):
    if not os.path.exists(path):
        raise SystemExit(f"找不到 npz：{path}")
    z = np.load(path, allow_pickle=False)
    for key in ("k", "dec", "ofc_order", "shipped", "meta_r_th", "meta_R"):
        if key not in z.files:
            raise SystemExit(f"{path} 缺少字段 {key!r}，请用当前版本的 "
                             f"centralized_benchmark.py 重新求解。")
    return z

def get_window(z) -> tuple:
    K = len(z["k"])
    lo = int(z["meta_awl_lo"][0]) if "meta_awl_lo" in z.files else 6
    hi = int(z["meta_awl_hi"][0]) if "meta_awl_hi" in z.files else min(24, K)
    return max(1, lo), min(K, hi)

def awl_slice(z) -> slice:
    lo, hi = get_window(z)
    return slice(lo - 1, hi)

def shade_spans(z) -> list:
    K = len(z["k"])
    lo, hi = get_window(z)
    spans = []
    if lo > 1:
        spans.append((0.5, lo - 0.5))
    if hi < K:
        spans.append((hi + 0.5, K + 0.5))
    return spans

def series(z, kind: str, idx: int) -> np.ndarray:
    if kind == "dec":
        return np.asarray(z["dec"], dtype=float)[:, idx]
    if kind == "order":
        return np.asarray(z["ofc_order"], dtype=float)[:, idx]
    if kind == "ship":
        return np.asarray(z["shipped"], dtype=float)[:, 0, idx]
    raise ValueError(f"未知数据源 {kind!r}")

def stage_split(z, node: str, j: int, tau: int) -> tuple:
    key = f"st{tau}_{node}"
    if key not in z.files:
        raise SystemExit(f"{key} 不在 npz 中，无法绘制阶段图。")
    r_th = int(z["meta_r_th"][0])
    mat = np.asarray(z[key], dtype=float)[:, j]
    col = mat[:, :, 0]
    return (col[:, r_th:].sum(axis=1),
            col[:, 1:r_th].sum(axis=1),
            mat[:, :, 1:].sum(axis=(1, 2)))

def arrival_series(z, node: str, j: int) -> np.ndarray:
    mat = np.asarray(z[f"st0_{node}"], dtype=float)[:, j]
    return mat[:, 2:, 1].sum(axis=1)

def spoil_series(z, node: str, j: int) -> np.ndarray:
    key = "ofc_spoil" if node == "ofc" else "ret_spoil"
    return np.asarray(z[key], dtype=float)[:, j]

def order_series(z, node: str, j: int) -> np.ndarray:
    return np.asarray(z["ofc_order"], dtype=float)[:, j]

def ship_series(z, j: int, o: int) -> np.ndarray:
    return np.asarray(z["shipped"], dtype=float)[:, j, o]

def sales_series(z, node: str, j: int) -> tuple:
    pref = "ofc" if node == "ofc" else "ret"
    return (np.asarray(z[f"{pref}_q_f"], dtype=float)[:, j],
            np.asarray(z[f"{pref}_q_n"], dtype=float)[:, j])

def selfcheck(z) -> None:
    for node, pref in (("ofc", "ofc"), ("ret", "ret")):
        for j, n in ((0, "I"), (1, "II")):
            if node == "ret" and j > 0:
                continue
            f, nn, _ = stage_split(z, node, j, 3)
            for name, got in (("fresh", f), ("near", nn)):
                key = f"{pref}_oh_{name}"
                if key in z.files:
                    ref = np.asarray(z[key], dtype=float)[:, j]
                    d = float(np.max(np.abs(got - ref)))
                    flag = "OK " if d < 1e-9 else "!! "

def lim_quantity(vals_awl, vals_all=None) -> tuple:
    vmax_awl = max(float(np.max(v)) for v in vals_awl)
    vmax_all = vmax_awl if vals_all is None else max(float(np.max(v)) for v in vals_all)
    top = vmax_all if vmax_all <= CLIP_RATIO * vmax_awl else vmax_awl
    return 0.0, top * (1.0 + AXIS_PAD)

def lim_price(vals_awl, vals_all, extend_tol: float = EXTEND_TOL) -> tuple:
    a_lo = min(float(np.min(v)) for v in vals_awl)
    a_hi = max(float(np.max(v)) for v in vals_awl)
    span = max(a_hi - a_lo, 1e-9)
    f_lo = min(float(np.min(v)) for v in vals_all)
    f_hi = max(float(np.max(v)) for v in vals_all)
    lo = f_lo if (a_lo - f_lo) <= extend_tol * span else a_lo
    hi = f_hi if (f_hi - a_hi) <= extend_tol * span else a_hi
    pad = (hi - lo) * AXIS_PAD
    return lo - pad, hi + pad

def _num(v, _pos=None) -> str:
    if abs(v) < 1e-12:
        return "0"
    s = f"{v:.6g}"
    return s.replace(".", ",")

def _save(fig, outdir: str, stem: str, formats, dpi: int) -> list:
    paths = []
    if SAVE_FIGS:
        os.makedirs(outdir, exist_ok=True)
        for ext in formats:
            p = os.path.join(outdir, f"{stem}.{ext}")
            fig.savefig(p, dpi=dpi, facecolor="white")
            paths.append(p)
    if SHOW_FIGS:
        plt.show(block=True)
    plt.close(fig)
    return paths

def _proxy(st: tuple, lw: float = LW, ms: float = MS):
    color, ls, mk, filled = st
    return Line2D([], [], color=color, linestyle=ls, linewidth=lw,
                  marker=mk, markersize=ms,
                  markerfacecolor=color if filled else "none",
                  markeredgecolor=color, markeredgewidth=0.7)

def _style_axis(ax, xstep: int = 2) -> None:
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color(C_AXIS)
        ax.spines[sp].set_linewidth(0.7)
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlim(0.5, len(X_TICKS_ALL) + 0.5)
    major = [k for k in X_TICKS_ALL if k % xstep == 0] or X_TICKS_ALL
    ax.xaxis.set_major_locator(FixedLocator(major))
    ax.xaxis.set_minor_locator(FixedLocator([k for k in X_TICKS_ALL if k % xstep != 0]))
    ax.yaxis.set_major_formatter(FuncFormatter(_num))

def _axis_titles(ax, y_title: str, panel_id: str = "", show_x: bool = True) -> None:
    ax.annotate(y_title, xy=(0.0, 1.0), xycoords="axes fraction",
                xytext=(0, 5), textcoords="offset points",
                ha="left", va="bottom", fontsize=FS_LABEL,
                annotation_clip=False)
    if panel_id:
        ax.annotate(panel_id, xy=(1.0, 1.0), xycoords="axes fraction",
                    xytext=(0, 5), textcoords="offset points",
                    ha="right", va="bottom", fontsize=FS_TITLE,
                    annotation_clip=False)
    if show_x:
        ax.annotate(LBL_DAYS, xy=(1.0, 0.0), xycoords="axes fraction",
                    xytext=(0, -19), textcoords="offset points",
                    ha="right", va="top", fontsize=FS_LABEL,
                    annotation_clip=False)

def _legend_box(ax, handles, labels, ncol: int = None,
                fontsize: float = FS_LEGEND_S) -> None:
    n = len(labels)
    if ncol is None:
        ncol = min(n, 4)
    nrows = -(-n // ncol)
    y0, y1 = ax.get_ylim()
    pad = 0.09 + 0.07 * (nrows - 1)
    ax.set_ylim(y0, y0 + (y1 - y0) * (1.0 + pad))

    leg = ax.legend(handles, labels, loc="upper right", ncol=ncol,
                    fontsize=fontsize, frameon=True, facecolor="white",
                    edgecolor="black", framealpha=1.0, borderpad=0.30,
                    labelspacing=0.20, handlelength=1.5, handletextpad=0.40,
                    columnspacing=0.9, borderaxespad=0.30)
    leg.get_frame().set_linewidth(0.6)
    leg.set_zorder(20)

def _shade(ax, z) -> None:
    for x0, x1 in shade_spans(z):
        ax.axvspan(x0, x1, color=C_SHADE, zorder=0)

def _mark_overflow(ax, k, y, y_top: float, color: str, dx: float = 0.0,
                   y_frac: float = 0.90) -> int:
    idx = np.where(y > y_top)[0]
    if idx.size == 0:
        return 0
    ax.plot(k[idx] + dx, np.full(idx.size, y_top * y_frac), linestyle="none",
            marker="^", markersize=3.0, markerfacecolor=color,
            markeredgecolor=color, markeredgewidth=0.25, zorder=9, clip_on=False)
    return int(idx.size)

def _figure_note(fig, text: str, y: float) -> None:
    fig.text(0.5, y, text, ha="center", va="bottom", fontsize=FS_NOTE,
             color=C_TEXT_NOTE, linespacing=1.4)

FIG1_TOP = [
    (1, "dec",   0, 1),
    (2, "order", 0, 0),
    (3, "dec",   1, 3),
    (4, "order", 1, 2),
]
FIG1_BOT = [
    (5, "dec",  6, 1),
    (6, "ship", 0, 0),
    (7, "dec",  7, 3),
    (8, "ship", 1, 2),
]
MARK_DX = 0.16

def _plot_pair_panel(ax, z, spec, kind_label: str) -> tuple:
    k = np.asarray(z["k"], dtype=int)
    a = awl_slice(z)
    y0, y1 = lim_quantity([series(z, s[1], s[2])[a] for s in spec],
                          [series(z, s[1], s[2]) for s in spec])
    handles, n_total = [], 0
    for i, (num, kind, idx, si) in enumerate(spec):
        y = series(z, kind, idx)
        color, ls, mk, filled = _st(si)
        is_target = (ls is DASH)
        handles.append(_proxy(_st(si)))
        ax.plot(k, y, color=color, linestyle=ls,
                linewidth=LW_THIN if is_target else LW,
                marker=mk, markersize=MS,
                markerfacecolor=color if filled else "none",
                markeredgecolor=color, markeredgewidth=0.7,
                zorder=3 if is_target else 4)
        n_out = _mark_overflow(ax, k, y, y1, color, (i - 1.5) * MARK_DX)
        n_total += n_out
    return handles, y1, n_total

def fig1_decision(z, outdir, formats, dpi) -> list:
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=FIG1_SIZE,
        gridspec_kw=dict(height_ratios=[2.6, 1.5], hspace=0.46))

    _shade(ax1, z)
    h1, top1, out1 = _plot_pair_panel(ax1, z, FIG1_TOP, "заказ")
    _style_axis(ax1, xstep=2)
    ax1.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5]))
    _axis_titles(ax1, LBL_ORDER, "(а)", show_x=False)
    _legend_box(ax1, h1, [str(s[0]) for s in FIG1_TOP], fontsize=FS_LEGEND)

    _shade(ax2, z)
    h2, top2, out2 = _plot_pair_panel(ax2, z, FIG1_BOT, "отгрузка")
    _style_axis(ax2, xstep=2)
    ax2.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5]))
    _axis_titles(ax2, LBL_SHIP, "(б)", show_x=True)
    _legend_box(ax2, h2, [str(s[0]) for s in FIG1_BOT], fontsize=FS_LEGEND)

    fig.subplots_adjust(left=0.045, right=0.975, top=0.955, bottom=0.105)

    return _save(fig, outdir, "fig1_decision", formats, dpi)

FIG2_NODES = [
    ("(а) OFC I",             2, 3),
    ("(б) OFC II",            4, 5),
    ("(в) Розничный магазин", 8, 9),
]

def fig2_price(z, outdir, formats, dpi) -> list:
    k = np.asarray(z["k"], dtype=int)
    a = awl_slice(z)

    fig, axes = plt.subplots(3, 1, figsize=FIG2_SIZE,
                             gridspec_kw=dict(hspace=0.62))
    for i, (ax, (title, f_idx, n_idx)) in enumerate(zip(axes, FIG2_NODES)):
        _shade(ax, z)
        vals = [series(z, "dec", idx) for idx in (f_idx, n_idx)]
        y0, y1 = lim_price([v[a] for v in vals], vals, extend_tol=1e9)
        for idx, st in ((f_idx, _st(1)), (n_idx, _st(0))):
            y = series(z, "dec", idx)
            color, ls, mk, filled = st
            ax.plot(k, y, color=color, linestyle=ls,
                    linewidth=LW_THIN if not filled else LW,
                    marker=mk, markersize=MS,
                    markerfacecolor=color if filled else "none",
                    markeredgecolor=color, markeredgewidth=0.7,
                    zorder=3 if not filled else 4)
        _style_axis(ax, xstep=3)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5]))
        _axis_titles(ax, LBL_PRICE, title, show_x=(i == 2))
        if i == 0:
            _legend_box(ax, [_proxy(_st(1)), _proxy(_st(0))],
                        ["1", "2"], ncol=2, fontsize=FS_LEGEND)

    fig.subplots_adjust(left=0.045, right=0.975, top=0.955, bottom=0.095)
    return _save(fig, outdir, "fig2_price", formats, dpi)

STAGE_STEMS = {3: "fig3_ofc1_flow", 4: "fig4_ofc2_flow", 5: "fig5_ret1_flow"}

STY_A = _st(0)
STY_B = _st(1)
STY_C = _st(2)

def _panel_specs(z, node: str, j: int) -> list:
    f0, n0, t0 = stage_split(z, node, j, 0)
    qf, qn = sales_series(z, node, j)
    panels = [
        (P_0, [(1, f0, STY_A), (2, n0, STY_B), (3, t0, STY_C)]),
        (P_1, [(4, arrival_series(z, node, j), STY_A),
               (5, spoil_series(z, node, j), STY_B)]),
    ]
    if node == "ofc":
        panels.append((P_2,
                       [(6, order_series(z, node, j), STY_A),
                        (7, ship_series(z, 0, j), STY_B)]))
        panels.append((P_3, [(8, qf, STY_A), (9, qn, STY_B)]))
    else:
        panels.append((P_2,
                       [(6, ship_series(z, j, 0), STY_A),
                        (7, ship_series(z, j, 1), STY_B)]))
        panels.append((P_3, [(8, qf, STY_A), (9, qn, STY_B)]))
    return panels

def fig_stage_flow(z, node: str, j: int, fig_no: int, outdir, formats, dpi) -> list:
    k = np.asarray(z["k"], dtype=int)
    a = awl_slice(z)
    panels = _panel_specs(z, node, j)

    fig, axes = plt.subplots(2, 2, figsize=FIG_FLOW_SIZE,
                             gridspec_kw=dict(hspace=0.52, wspace=0.24))
    for ax, (panel_id, series_list) in zip(axes.ravel(), panels):
        _shade(ax, z)
        y0, y1 = lim_quantity([vals[a] for _, vals, _ in series_list],
                              [vals for _, vals, _ in series_list])
        handles, labels = [], []
        for si, (num, vals, st) in enumerate(series_list):
            color, ls, mk, filled = st
            ax.plot(k, vals, color=color, linestyle=ls, linewidth=LW,
                    marker=mk, markersize=MS - 0.8,
                    markerfacecolor=color if filled else "none",
                    markeredgecolor=color, markeredgewidth=0.7, zorder=3 + si)
            handles.append(_proxy(st, lw=LW, ms=MS - 0.8))
            labels.append(str(num))
        _style_axis(ax, xstep=3)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5]))
        _axis_titles(ax, LBL_QTY, panel_id,
                     show_x=(panel_id in (P_2, P_3)))
        _legend_box(ax, handles, labels, fontsize=FS_LEGEND_S)

    fig.subplots_adjust(left=0.040, right=0.980, top=0.945, bottom=0.095)

    name = {("ofc", 0): "OFC I", ("ofc", 1): "OFC II", ("ret", 0): "零售店"}[(node, j)]
    return _save(fig, outdir, STAGE_STEMS[fig_no], formats, dpi)

def _pl_panel(ax, k, items, lw: float = LW, ms: float = MS, zero_line: bool = True,
              markers: bool = True) -> None:
    for lab, vals, st in items:
        color, ls, mk, filled = st
        ax.plot(k, vals, color=color, linestyle=ls, linewidth=lw,
                marker=mk if markers else None, markersize=ms,
                markerfacecolor=color if filled else "none",
                markeredgecolor=color, markeredgewidth=0.7,
                label=lab, zorder=3)
    if zero_line:
        ax.axhline(0.0, color="#8C8C8C", linewidth=0.6, zorder=1)
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(C_AXIS)
    ax.margins(y=0.12)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5]))
    ax.yaxis.set_major_formatter(FuncFormatter(_num))

def _revenue_series(A, sl) -> list:
    return [
        (5, A("ofc_rev_f")[sl, 0], _st(0)),
        (6, A("ofc_rev_n")[sl, 0], _st(1)),
        (7, A("ofc_rev_f")[sl, 1], _st(2)),
        (8, A("ofc_rev_n")[sl, 1], _st(3)),
        (9, A("ret_rev_f")[sl, 0], _st(4)),
        (10, A("ret_rev_n")[sl, 0], _st(5)),
    ]

def fig6_profit(z, outdir, formats, dpi) -> list:
    lo, hi = get_window(z)
    k = np.arange(lo, hi + 1)
    sl = slice(lo - 1, hi)
    A = lambda key: np.asarray(z[key], dtype=float)

    fig, axes = plt.subplots(2, 1, figsize=FIG6_SIZE,
                             gridspec_kw=dict(hspace=0.95))

    ax = axes[0]
    top_items = [
        (1, A("profit")[sl], _st(0)),
        (2, A("ofc_profit_node")[sl, 0], _st(2)),
        (3, A("ofc_profit_node")[sl, 1], _st(4)),
        (4, A("ret_profit_node")[sl, 0], _st(6)),
    ]
    _pl_panel(ax, k, top_items, lw=1.1, ms=2.6)
    _axis_titles(ax, LBL_PROFIT, "(а)", show_x=False)
    _legend_box(ax, [_proxy(st) for _, _, st in top_items],
                [str(n) for n, _, _ in top_items], fontsize=FS_LEGEND)
    ax = axes[1]
    rev_items = _revenue_series(A, sl)
    _pl_panel(ax, k, rev_items, lw=1.0, ms=2.4, zero_line=False)
    _axis_titles(ax, LBL_REVENUE, "(б)", show_x=True)
    _legend_box(ax, [_proxy(st) for _, _, st in rev_items],
                [str(n) for n, _, _ in rev_items], ncol=3, fontsize=FS_LEGEND)
    for ax in axes:
        ax.set_xlim(lo - 0.5, hi + 0.5)
        ax.xaxis.set_major_locator(FixedLocator([x for x in X_TICKS_ALL if x % 2 == 0]))
        ax.xaxis.set_minor_locator(FixedLocator([x for x in X_TICKS_ALL if x % 2]))
    fig.subplots_adjust(left=0.045, right=0.975, top=0.945, bottom=0.095)
    return _save(fig, outdir, "fig6_profit", formats, dpi)

def main() -> int:
    global SHOW_FIGS, SAVE_FIGS

    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=DEFAULT_NPZ)
    ap.add_argument("--outdir", default=DEFAULT_OUTDIR)
    ap.add_argument("--formats", default="png")
    ap.add_argument("--dpi", type=int, default=DPI)
    ap.add_argument("--only", default="1,2,3,4,5,6")
    ap.add_argument("--no-tex", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    SHOW_FIGS = not args.no_show
    SAVE_FIGS = bool(args.save)

    formats = [f.strip().lower().lstrip(".") for f in args.formats.split(",") if f.strip()]
    want = {int(s) for s in args.only.replace("，", ",").split(",") if s.strip()}

    setup_rendering(force_mathtext=args.no_tex)
    z = load_npz(args.npz)

    if 1 in want:
        fig1_decision(z, args.outdir, formats, args.dpi)
    if 2 in want:
        fig2_price(z, args.outdir, formats, args.dpi)
    if 3 in want:
        fig_stage_flow(z, "ofc", 0, 3, args.outdir, formats, args.dpi)
    if 4 in want:
        fig_stage_flow(z, "ofc", 1, 4, args.outdir, formats, args.dpi)
    if 5 in want:
        fig_stage_flow(z, "ret", 0, 5, args.outdir, formats, args.dpi)
    if 6 in want:
        fig6_profit(z, args.outdir, formats, args.dpi)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
