# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


PRICE_CEIL = 60.0
QUANTITY_CEIL = None
RET_ORDER_CEIL = None
RET_ORDER_CEIL_FACTOR = 4.0
SOFT_BOUND = 40.0
TOL = 1e-9
EPS = 1e-12

VALIDATE_EVERY_DAY = True


@dataclass(frozen=True)
class Struct:

    R: int = 10
    r_th: int = 3
    r_min: int = 0
    Q_max: float = 40.0

    L_o: Tuple[int, ...] = (2, 2)
    L_os: Tuple[int, ...] = (2, 3)
    strategy: Tuple[int, ...] = (0, 1)

    n_ofc: int = 2
    n_ret: int = 1

    def __post_init__(self) -> None:
        if any(L <= 0 for L in self.L_o):
            raise ValueError(f"L_o 必须严格为正（假设 1.1），当前 = {self.L_o}")
        if any(L <= 0 for L in self.L_os):
            raise ValueError(f"L_os 必须严格为正（假设 1.1），当前 = {self.L_os}")
        if not (1 <= self.r_th <= self.R):
            raise ValueError(f"需要 1 <= r_th <= R，当前 r_th={self.r_th}, R={self.R}")

    @property
    def L_o_max(self) -> int:
        return max(self.L_o)

    @property
    def L_s_max(self) -> int:
        return max(self.L_os)

    def R_min(self, o: int) -> int:
        return self.r_th + self.r_min + self.L_os[o]

    def arrival_freshness_max(self, o: int) -> int:
        return self.R - self.L_o[o] - self.L_os[o]


@dataclass(frozen=True)
class Econ:

    c_R: float = 4.0
    c_o: float = 1.5
    c_s: float = 0.6
    h: float = 0.05
    delta: float = 1.0

    c_T_o: float = 0.2
    c_T_s0: float = 0.6
    c_T_s_kappa: float = 0.2

    w_transfer: Tuple[float, ...] = ()

    @property
    def w_floor(self) -> float:
        return self.c_R + self.c_T_o

    @property
    def p_online_floor(self) -> float:
        return self.c_R + self.c_T_o + self.c_o

    @property
    def p_store_floor(self) -> float:
        return self.c_R + self.c_s


@dataclass(frozen=True)
class Market:

    D0: float = 100.0
    aF_o: Tuple[float, ...] = (2.0, 2.0)
    aN_o: Tuple[float, ...] = (0.5, 0.5)
    aF_s: float = 2.5
    aN_s: float = 1.0
    bF_o: float = 0.25
    bN_o: float = 0.45
    bF_s: float = 0.25
    bN_s: float = 0.45
    lam: float = 0.15


@dataclass(frozen=True)
class Init:
    mode: str = "paper"

    scale: float = 1.0
    pipeline: bool = True

    ofc_shelf: Tuple[Tuple[float, ...], ...] = (
        (5, 5, 10, 15, 15, 20, 20, 20),
        (5, 5, 10, 15, 20, 25, 25, 25),
    )
    ofc_transit_base: float = 20.0
    ofc_transit_step: float = 5.0

    ret_shelf: Tuple[Tuple[int, float], ...] = (
        (1, 4.0), (2, 6.0), (3, 10.0), (4, 12.0), (5, 15.0), (6, 15.0))
    ret_transit: Tuple[Tuple[int, int, float], ...] = (
        (4, 1, 8.0), (5, 1, 10.0),
        (5, 2, 8.0), (6, 2, 10.0),
        (6, 3, 10.0), (7, 3, 12.0),
    )

    def __post_init__(self) -> None:
        if self.mode not in ("paper", "zero"):
            raise ValueError(f'Init.mode 只能是 "paper" 或 "zero"，当前 = {self.mode!r}')
        if self.scale < 0:
            raise ValueError(f"Init.scale 不能为负，当前 = {self.scale}")


@dataclass(frozen=True)
class Sim:

    K: int = 30
    H: int = 8
    demand_shape: str = "base"
    slope: float = 0.60
    amp: float = 0.40
    period: float = 14.0

    burn_in: int = 0
    tail: int = 0

    @property
    def W(self) -> int:
        return self.H


P = Struct()
E = Econ()
M = Market()
I = Init()
S = Sim()


def c_T_s(o: int, p: Struct = None, e: Econ = None) -> float:
    p = P if p is None else p
    e = E if e is None else e
    return float(e.c_T_s0 + e.c_T_s_kappa * (p.L_s_max - p.L_os[int(o)]))


def c_T_s_all(p: Struct = None, e: Econ = None) -> np.ndarray:
    p = P if p is None else p
    return np.array([c_T_s(o, p, e) for o in range(p.n_ofc)], dtype=np.float64)


def w_transfer_all(p: Struct = None, e: Econ = None) -> np.ndarray:
    p = P if p is None else p
    e = E if e is None else e
    if not e.w_transfer:
        return np.full(p.n_ofc, float(e.w_floor))
    if len(e.w_transfer) != p.n_ofc:
        raise ValueError(f"Econ.w_transfer 长度必须 = n_ofc={p.n_ofc}，"
                         f"当前 = {e.w_transfer}")
    return np.asarray(e.w_transfer, dtype=np.float64)


def analysis_window(p: Struct = None, s: Sim = None) -> Tuple[int, int]:
    p = P if p is None else p
    s = S if s is None else s
    auto_burn = p.L_o_max + p.L_s_max
    auto_tail = auto_burn + 1
    burn = auto_burn if s.burn_in == 0 else int(s.burn_in)
    tail = auto_tail if s.tail == 0 else int(s.tail)
    lo = min(1 + burn, s.K)
    hi = max(s.K - tail, lo)
    return lo, hi


def quantity_ceiling() -> float:
    return float(P.Q_max if QUANTITY_CEIL is None else QUANTITY_CEIL)


def ret_order_ceiling() -> float:
    if RET_ORDER_CEIL is not None:
        return float(RET_ORDER_CEIL)
    return float(RET_ORDER_CEIL_FACTOR * P.Q_max)


def demand_series(sim: Sim = None, D0: float = None) -> np.ndarray:
    sim = S if sim is None else sim
    D0 = M.D0 if D0 is None else D0
    k = np.arange(1, sim.K + 1, dtype=np.float64)
    if sim.demand_shape == "base":
        return np.full(sim.K, D0)
    if sim.demand_shape == "growth":
        return D0 * (1.0 + sim.slope * (k - 1.0) / max(sim.K - 1.0, 1.0))
    if sim.demand_shape == "decline":
        return D0 * (1.0 - sim.slope * (k - 1.0) / max(sim.K - 1.0, 1.0))
    if sim.demand_shape == "sine":
        return D0 * (1.0 + sim.amp * np.sin(2.0 * np.pi * (k - 1.0) / sim.period))
    raise ValueError(f"未知需求轨迹：{sim.demand_shape!r}")