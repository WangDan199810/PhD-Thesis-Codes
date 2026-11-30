# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

import config as C
import initial_state as ist
from config import P, E, M, Struct, Econ, Market, VALIDATE_EVERY_DAY
from initial_state import State

FRESH, NEAR = 0, 1
FEFO, LEFO = 0, 1


@dataclass(frozen=True)
class Pack:
    R: int
    r_th: int
    L_o_max: int
    L_s_max: int
    n_ofc: int
    n_ret: int
    Q_max: float
    L_o: np.ndarray
    L_os: np.ndarray
    R_min: np.ndarray
    strategy: np.ndarray
    c_R: float
    c_o: float
    c_s: float
    h: float
    delta: float
    c_T_o: float
    c_T_s: np.ndarray
    aF_o: np.ndarray
    aN_o: np.ndarray
    bF_o: float
    bN_o: float
    aF_s: float
    aN_s: float
    bF_s: float
    bN_s: float
    lam: float

    @staticmethod
    def build(p: Struct = None, e: Econ = None, m: Market = None) -> "Pack":
        p = P if p is None else p
        e = E if e is None else e
        m = M if m is None else m
        return Pack(
            R=p.R, r_th=p.r_th, L_o_max=p.L_o_max, L_s_max=p.L_s_max,
            n_ofc=p.n_ofc, n_ret=p.n_ret, Q_max=float(p.Q_max),
            L_o=np.asarray(p.L_o, dtype=np.int64),
            L_os=np.asarray(p.L_os, dtype=np.int64),
            R_min=np.asarray([p.R_min(o) for o in range(p.n_ofc)], dtype=np.int64),
            strategy=np.asarray(p.strategy, dtype=np.int64),
            c_R=e.c_R, c_o=e.c_o, c_s=e.c_s, h=e.h, delta=e.delta,
            c_T_o=e.c_T_o, c_T_s=C.c_T_s_all(p, e),
            aF_o=np.asarray(m.aF_o), aN_o=np.asarray(m.aN_o),
            bF_o=m.bF_o, bN_o=m.bN_o,
            aF_s=m.aF_s, aN_s=m.aN_s, bF_s=m.bF_s, bN_s=m.bN_s, lam=m.lam,
        )

    def as_tuple(self) -> tuple:
        return (self.R, self.r_th, self.L_o_max, self.L_s_max, self.n_ofc,
                self.n_ret, self.Q_max, self.L_o, self.L_os, self.R_min,
                self.strategy, self.c_R, self.c_o, self.c_s, self.h, self.delta,
                self.c_T_o, self.c_T_s,
                self.aF_o, self.aN_o, self.bF_o, self.bN_o,
                self.aF_s, self.aN_s,
                self.bF_s, self.bN_s, self.lam)


@njit(cache=True)
def stage1_all(ofc, ret, R, L_o, L_s_max, ofc_out, ret_out):
    disc = 0.0
    for o in range(ofc.shape[0]):
        for l in range(L_o[o] + 1):
            disc += ofc[o, 1, l]
        for r in range(1, R):
            ofc_out[o, r, 0] = ofc[o, r + 1, 0] + ofc[o, r + 1, 1]
        for l in range(1, L_o[o]):
            for r in range(1, R):
                ofc_out[o, r, l] = ofc[o, r + 1, l + 1]
    for s in range(ret.shape[0]):
        for l in range(L_s_max + 1):
            disc += ret[s, 1, l]
        for r in range(1, R):
            ret_out[s, r, 0] = ret[s, r + 1, 0] + ret[s, r + 1, 1]
        for l in range(1, L_s_max):
            for r in range(1, R):
                ret_out[s, r, l] = ret[s, r + 1, l + 1]
    return disc


@njit(cache=True)
def stage2_all(ofc_out, ret_out, dec, R, n_ofc, n_ret, Q_max,
               L_o, L_os, R_min, strategy, shipped, batches):
    tot_hat = 0.0
    for o in range(n_ofc):
        tot_hat += dec[o]
    conf = np.zeros(n_ofc)
    if tot_hat > 0.0:
        if tot_hat <= Q_max:
            for o in range(n_ofc):
                conf[o] = dec[o]
        else:
            for o in range(n_ofc):
                conf[o] = dec[o] / tot_hat * Q_max

    for s in range(n_ret):
        for o in range(n_ofc):
            shipped[s, o] = 0.0
            for r in range(R + 1):
                batches[s, o, r] = 0.0

    for o in range(n_ofc):
        if conf[o] > 0.0:
            ofc_out[o, R, L_o[o]] += conf[o]
        for s in range(n_ret):
            need = dec[6 + o]
            if need <= 0.0:
                continue
            cap = 0.0
            for r in range(R_min[o], R + 1):
                cap += ofc_out[o, r, 0]
            remaining = need if need <= cap else cap
            ship = remaining
            if strategy[o] == 0:
                for r in range(R_min[o], R + 1):
                    if remaining <= 0.0:
                        break
                    take = (remaining if remaining < ofc_out[o, r, 0]
                            else ofc_out[o, r, 0])
                    ofc_out[o, r, 0] -= take
                    batches[s, o, r] = take
                    remaining -= take
            else:
                for r in range(R, R_min[o] - 1, -1):
                    if remaining <= 0.0:
                        break
                    take = (remaining if remaining < ofc_out[o, r, 0]
                            else ofc_out[o, r, 0])
                    ofc_out[o, r, 0] -= take
                    batches[s, o, r] = take
                    remaining -= take
            shipped[s, o] = ship
            for r in range(R + 1):
                if batches[s, o, r] > 0.0:
                    ret_out[s, r, L_os[o]] += batches[s, o, r]
    return conf


@njit(cache=True)
def shelf_freshness(on_hand, R, r_th):
    sf = 0.0
    wf = 0.0
    for r in range(r_th, R + 1):
        sf += on_hand[r]
        wf += r * on_hand[r]
    sn = 0.0
    wn = 0.0
    for r in range(1, r_th):
        sn += on_hand[r]
        wn += r * on_hand[r]
    rbf = wf / sf if sf > 1e-12 else float(r_th)
    rbn = wn / sn if sn > 1e-12 else 1.0
    return rbf, rbn


@njit(cache=True)
def demand_mnl(on_hand, pf_o, pn_o, pf_s, pn_s, D, R, r_th,
               aF_o, aN_o, bF_o, bN_o, aF_s, aN_s, bF_s, bN_s, lam):
    rbf, rbn = shelf_freshness(on_hand, R, r_th)
    n_o = pf_o.shape[0]
    U = np.empty(2 * n_o + 3)
    for o in range(n_o):
        U[o] = aF_o[o] - bF_o * pf_o[o]
        U[n_o + o] = aN_o[o] - bN_o * pn_o[o]
    U[2 * n_o] = aF_s + lam * rbf - bF_s * pf_s
    U[2 * n_o + 1] = aN_s + lam * rbn - bN_s * pn_s
    U[2 * n_o + 2] = 0.0
    gam = np.empty(n_o + 1)
    for o in range(n_o):
        x = U[n_o + o] - U[o]
        x = -700.0 if x < -700.0 else (700.0 if x > 700.0 else x)
        gam[o] = 1.0 / (1.0 + np.exp(x))
    x = U[2 * n_o + 1] - U[2 * n_o]
    x = -700.0 if x < -700.0 else (700.0 if x > 700.0 else x)
    gam[n_o] = 1.0 / (1.0 + np.exp(x))

    umax = U[0]
    for i in range(1, 2 * n_o + 3):
        if U[i] > umax:
            umax = U[i]
    tot = 0.0
    for i in range(2 * n_o + 3):
        U[i] = np.exp(U[i] - umax)
        tot += U[i]
    d = np.empty(2 * n_o + 2)
    for i in range(2 * n_o + 2):
        d[i] = D * U[i] / tot
    return d, gam


@njit(cache=True)
def stage3_all(ofc_out, ret_out, dem, R, r_th, n_ofc, n_ret, sold):
    for o in range(n_ofc):
        rem = dem[o, 0]
        for r in range(R, r_th - 1, -1):
            if rem <= 0.0:
                break
            take = rem if rem < ofc_out[o, r, 0] else ofc_out[o, r, 0]
            ofc_out[o, r, 0] -= take
            rem -= take
        sold[o, 0] = dem[o, 0] - rem
        rem = dem[o, 1]
        for r in range(r_th - 1, 0, -1):
            if rem <= 0.0:
                break
            take = rem if rem < ofc_out[o, r, 0] else ofc_out[o, r, 0]
            ofc_out[o, r, 0] -= take
            rem -= take
        sold[o, 1] = dem[o, 1] - rem
    for s in range(n_ret):
        i = n_ofc + s
        rem = dem[i, 0]
        for r in range(R, r_th - 1, -1):
            if rem <= 0.0:
                break
            take = rem if rem < ret_out[s, r, 0] else ret_out[s, r, 0]
            ret_out[s, r, 0] -= take
            rem -= take
        sold[i, 0] = dem[i, 0] - rem
        rem = dem[i, 1]
        for r in range(r_th - 1, 0, -1):
            if rem <= 0.0:
                break
            take = rem if rem < ret_out[s, r, 0] else ret_out[s, r, 0]
            ret_out[s, r, 0] -= take
            rem -= take
        sold[i, 1] = dem[i, 1] - rem


@njit(cache=True)
def settle_all(ofc_out, ret_out, dec, conf, sold, shipped, R, n_ofc, n_ret,
               c_R, c_o, c_s, h, c_T_o, c_T_s, pi_ofc, pi_ret):
    total = 0.0
    for o in range(n_ofc):
        hold = 0.0
        for r in range(1, R + 1):
            hold += ofc_out[o, r, 0]
        pi_ofc[o] = (dec[2 + 2 * o] * sold[o, 0] + dec[3 + 2 * o] * sold[o, 1]
                     - c_R * conf[o] - c_T_o * conf[o]
                     - c_o * (sold[o, 0] + sold[o, 1]) - h * hold)
        total += pi_ofc[o]
    for s in range(n_ret):
        i = n_ofc + s
        hold = 0.0
        for r in range(1, R + 1):
            hold += ret_out[s, r, 0]
        freight = 0.0
        for o in range(n_ofc):
            freight += c_T_s[o] * shipped[s, o]
        pi_ret[s] = (dec[8] * sold[i, 0] + dec[9] * sold[i, 1]
                     - freight
                     - c_s * (sold[i, 0] + sold[i, 1]) - h * hold)
        total += pi_ret[s]
    return total


@njit(cache=True)
def day_kernel(ofc, ret, pk, dec, D, ofc_out, ret_out,
               sold, shipped, batches, dem_out, pi_ofc_out, pi_ret_out):
    (R, r_th, L_o_max, L_s_max, n_ofc, n_ret, Q_max,
     L_o, L_os, R_min, strategy,
     c_R, c_o, c_s, h, delta, c_T_o, c_T_s,
     aF_o, aN_o, bF_o, bN_o, aF_s, aN_s, bF_s, bN_s, lam) = pk

    disc = stage1_all(ofc, ret, R, L_o, L_s_max, ofc_out, ret_out)

    shelf = np.zeros(n_ret * (R + 1))
    for s in range(n_ret):
        for r in range(R + 1):
            shelf[s * (R + 1) + r] = ret_out[s, r, 0]

    conf = stage2_all(ofc_out, ret_out, dec, R, n_ofc, n_ret, Q_max,
                      L_o, L_os, R_min, strategy, shipped, batches)

    pf_o = np.empty(n_ofc)
    pn_o = np.empty(n_ofc)
    for o in range(n_ofc):
        pf_o[o] = dec[2 + 2 * o]
        pn_o[o] = dec[3 + 2 * o]
    d, _gam = demand_mnl(shelf, pf_o, pn_o, dec[8], dec[9], D, R, r_th,
                         aF_o, aN_o, bF_o, bN_o, aF_s, aN_s, bF_s, bN_s, lam)
    for o in range(n_ofc):
        dem_out[o, 0] = d[o]
        dem_out[o, 1] = d[n_ofc + o]
    dem_out[n_ofc, 0] = d[2 * n_ofc]
    dem_out[n_ofc, 1] = d[2 * n_ofc + 1]

    stage3_all(ofc_out, ret_out, dem_out, R, r_th, n_ofc, n_ret, sold)

    return disc, settle_all(ofc_out, ret_out, dec, conf, sold, shipped, R,
                            n_ofc, n_ret, c_R, c_o, c_s, h, c_T_o, c_T_s,
                            pi_ofc_out, pi_ret_out)


class WS:
    __slots__ = ("ofc_a", "ofc_b", "ret_a", "ret_b",
                 "sold", "shipped", "batches", "dem", "pi_ofc", "pi_ret")

    def __init__(self, p: Struct = None):
        p = P if p is None else p
        self.ofc_a = np.zeros((p.n_ofc, p.R + 1, p.L_o_max + 1))
        self.ofc_b = np.zeros((p.n_ofc, p.R + 1, p.L_o_max + 1))
        self.ret_a = np.zeros((p.n_ret, p.R + 1, p.L_s_max + 1))
        self.ret_b = np.zeros((p.n_ret, p.R + 1, p.L_s_max + 1))
        self.sold = np.zeros((p.n_ofc + p.n_ret, 2))
        self.shipped = np.zeros((p.n_ret, p.n_ofc))
        self.batches = np.zeros((p.n_ret, p.n_ofc, p.R + 1))
        self.dem = np.zeros((p.n_ofc + p.n_ret, 2))
        self.pi_ofc = np.zeros(p.n_ofc)
        self.pi_ret = np.zeros(p.n_ret)

    def state(self) -> State:
        return State(self.ofc_a, self.ret_a)

    def load(self, st: State) -> None:
        self.ofc_a[:] = st.ofc
        self.ret_a[:] = st.ret
        self.ofc_b.fill(0.0)
        self.ret_b.fill(0.0)

    def step(self, pk: tuple, dec: np.ndarray, D: float):
        self.ofc_b.fill(0.0)
        self.ret_b.fill(0.0)
        disc, profit = day_kernel(self.ofc_a, self.ret_a, pk, dec, D,
                                  self.ofc_b, self.ret_b, self.sold,
                                  self.shipped, self.batches, self.dem,
                                  self.pi_ofc, self.pi_ret)
        self.ofc_a, self.ofc_b = self.ofc_b, self.ofc_a
        self.ret_a, self.ret_b = self.ret_b, self.ret_a
        return disc, profit


def run_day_compiled(ws: WS, pk: tuple, st: State, dec: np.ndarray, D: float,
                     validate: bool = None):
    ws.load(st)
    disc, profit = ws.step(pk, dec, D)
    nxt = ws.state().copy()
    do_check = VALIDATE_EVERY_DAY if validate is None else validate
    if do_check:
        ist.check(nxt, tag="日末状态")
    return nxt, disc, profit