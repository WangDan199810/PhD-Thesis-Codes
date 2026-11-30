# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np


def f(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.where(x > 50.0, x, np.log1p(np.exp(np.minimum(x, 50.0))))
    return out if out.ndim else float(out)


def inv(v):
    v = np.asarray(v, dtype=np.float64)
    out = np.where(v > 30.0, v, np.log(np.expm1(np.maximum(v, 1e-9))))
    return out if out.ndim else float(out)


def encode(dec, pf_floor: float, ps_floor: float) -> np.ndarray:
    d = np.asarray(dec, dtype=np.float64)
    th = np.empty_like(d)
    for i in range(d.size):
        m = i % 10
        v = d.ravel()[i]
        if m in (0, 1, 6, 7):
            th.ravel()[i] = inv(max(v, 1e-9))
        elif m in (2, 3, 4, 5):
            th.ravel()[i] = v - pf_floor
        else:
            th.ravel()[i] = v - ps_floor
    return th


def decode(th, pf_floor: float, ps_floor: float) -> np.ndarray:
    x = np.asarray(th, dtype=np.float64)
    out = np.empty_like(x)
    for i in range(x.size):
        m = i % 10
        v = x.ravel()[i]
        if m in (0, 1, 6, 7):
            out.ravel()[i] = f(v)
        elif m in (2, 3, 4, 5):
            out.ravel()[i] = pf_floor + max(v, 0.0)
        else:
            out.ravel()[i] = ps_floor + max(v, 0.0)
    return out