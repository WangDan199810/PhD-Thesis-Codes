# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")


from dataclasses import dataclass
import numpy as np

from config import P, S, I, Struct, Init, TOL, VALIDATE_EVERY_DAY


@dataclass
class State:
    ofc: np.ndarray
    ret: np.ndarray

    def copy(self) -> "State":
        return State(self.ofc.copy(), self.ret.copy())

    def total(self) -> float:
        return float(self.ofc.sum() + self.ret.sum())


def build_state(p: Struct, ofc: np.ndarray = None,
                ret: np.ndarray = None) -> State:
    if ofc is None:
        ofc = np.zeros((p.n_ofc, p.R + 1, p.L_o_max + 1))
    if ret is None:
        ret = np.zeros((p.n_ret, p.R + 1, p.L_s_max + 1))
    return State(ofc, ret)


def ofc_mask(p: Struct = None, o: int = 0) -> np.ndarray:
    p = P if p is None else p
    R, L = p.R, p.L_o[o]
    m = np.zeros((R + 1, L + 1), dtype=bool)
    top = R - L
    m[1:top + 1, 0] = True
    for l in range(1, L + 1):
        m[top + l, l] = True
    return m


def ret_mask(p: Struct = None, s: int = 0) -> np.ndarray:
    p = P if p is None else p
    R = p.R
    m = np.zeros((R + 1, p.L_s_max + 1), dtype=bool)
    top = max(p.arrival_freshness_max(o) for o in range(p.n_ofc))
    m[1:top + 1, 0] = True
    for o in range(p.n_ofc):
        if p.arrival_freshness_max(o) < p.r_th + p.r_min:
            continue
        for l in range(1, p.L_os[o] + 1):
            lo = max(p.R_min(o) - (p.L_os[o] - l), 1)
            hi = min(p.R - p.L_o[o] - (p.L_os[o] - l), R)
            m[lo:hi + 1, l] = True
    return m


def check(st: State, p: Struct = None, tag: str = "") -> None:
    p = P if p is None else p
    for o in range(p.n_ofc):
        a, m = st.ofc[o], ofc_mask(p, o)
        if not np.all(np.isfinite(a)):
            bad = np.argwhere(~np.isfinite(a))[:3]
            raise ValueError(f"[{tag}] OFC {o} 含 nan/inf：{bad.tolist()}")
        if np.any(a < -TOL):
            bad = np.argwhere(a < -TOL)[:3]
            raise ValueError(f"[{tag}] OFC {o} 含负库存：{bad.tolist()}")
        bad = np.argwhere((~m) & (np.abs(a) > TOL))
        if bad.size:
            raise ValueError(f"[{tag}] OFC {o} 支撑集之外非零：{bad[:3].tolist()}")
    for s in range(p.n_ret):
        a, m = st.ret[s], ret_mask(p, s)
        if not np.all(np.isfinite(a)):
            bad = np.argwhere(~np.isfinite(a))[:3]
            raise ValueError(f"[{tag}] 零售商 {s} 含 nan/inf：{bad.tolist()}")
        if np.any(a < -TOL):
            bad = np.argwhere(a < -TOL)[:3]
            raise ValueError(f"[{tag}] 零售商 {s} 含负库存：{bad.tolist()}")
        bad = np.argwhere((~m) & (np.abs(a) > TOL))
        if bad.size:
            raise ValueError(f"[{tag}] 零售商 {s} 支撑集之外非零：{bad[:3].tolist()}")


def check_if_enabled(st: State, p: Struct = None, tag: str = "") -> bool:
    if not VALIDATE_EVERY_DAY:
        return False
    check(st, p, tag=tag)
    return True


def initial_state(p: Struct = None, scale: float = None,
                  pipeline: bool = None, mode: str = None, init: Init = None,
                  *, verify: bool = True) -> State:
    p = P if p is None else p
    init = I if init is None else init
    scale = init.scale if scale is None else float(scale)
    pipeline = init.pipeline if pipeline is None else bool(pipeline)
    mode = init.mode if mode is None else str(mode)
    if mode not in ("paper", "zero"):
        raise ValueError(f'mode 只能是 "paper" 或 "zero"，当前 = {mode!r}')

    st = build_state(p)
    if mode == "zero":
        if verify:
            check(st, p, tag="初始状态（zero）")
        return st

    for o in range(p.n_ofc):
        vals = init.ofc_shelf[o] if o < len(init.ofc_shelf) else ()
        for i, v in enumerate(vals[:p.R - p.L_o[o]]):
            st.ofc[o, i + 1, 0] = v * scale
        qty = init.ofc_transit_base + init.ofc_transit_step * o
        for l in range(1, p.L_o[o] + 1):
            st.ofc[o, p.R - p.L_o[o] + l, l] = qty * scale

    for r, v in init.ret_shelf:
        if 1 <= r <= p.R:
            st.ret[0, r, 0] = v * scale
    for r, l, v in init.ret_transit:
        if 1 <= r <= p.R and 1 <= l <= p.L_s_max:
            st.ret[0, r, l] = v * scale

    if not pipeline:
        st.ofc[:, :, 1:] = 0.0
        st.ret[:, :, 1:] = 0.0

    if verify:
        check(st, p, tag=f"初始状态（{mode}）")
    return st


def print_state(st: State, p: Struct = None, title: str = "",
                indent: str = "  ") -> None:
    p = P if p is None else p
    if title:
        print(f"{indent}{title}")
    for o in range(p.n_ofc):
        _print_matrix(st.ofc[o], ofc_mask(p, o), f"OFC {o}", f"{indent}  ")
    for s in range(p.n_ret):
        _print_matrix(st.ret[s], ret_mask(p, s), f"零售商 {s}", f"{indent}  ")


def _print_matrix(mat: np.ndarray, mask: np.ndarray, name: str, indent: str) -> None:
    n_r, n_l = mat.shape[0] - 1, mat.shape[1] - 1
    print(f"{indent}{name}:")
    print(f"{indent}  {'r\\l':>4}" + "".join(f"{f'l={l}':>10}" for l in range(n_l + 1)))
    for r in range(n_r + 1):
        cells = ""
        for l in range(n_l + 1):
            cells += f"{'·':>10}" if not mask[r, l] else f"{mat[r, l]:>10.2f}"
        print(f"{indent}  {f'r={r}':>4}" + cells)


if __name__ == "__main__":
    print("=" * 78)
    print("初始状态与支撑集检查")
    print("=" * 78)
    p = P
    print(f"R={p.R}, r_th={p.r_th}, r_min={p.r_min}, Q_max={p.Q_max}")
    print(f"L_o={p.L_o}, L_os={p.L_os}, strategy={p.strategy} (0=FEFO, 1=LEFO)")
    print(f"R_min={[p.R_min(o) for o in range(p.n_ofc)]}, "
          f"到店鲜度上限={[p.arrival_freshness_max(o) for o in range(p.n_ofc)]}")
    print(f"每日校验 VALIDATE_EVERY_DAY = {VALIDATE_EVERY_DAY}")
    st = initial_state(verify=True)
    print(f"\n支撑集合法性检查通过 ✓  全链总量 = {st.total():.2f}")
    print_state(st, p, title="初始状态 X(1^(0))：")
    print("\n说明：'·' 表示该 (r,l) 组合在支撑集之外，必须恒为 0；")
    print("      在途货物的鲜度由 r = R - L^o + l 唯一确定，因此每列只有一个合法格。")