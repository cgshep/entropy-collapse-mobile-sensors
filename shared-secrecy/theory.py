"""Numerical forms of the bounds in the paper (all information in bits)."""
import numpy as np
from scipy.optimize import brentq


def h2(e):
    e = np.clip(np.asarray(e, float), 1e-300, 1 - 1e-16)
    return -(e * np.log2(e) + (1 - e) * np.log2(1 - e))


def d2(a, p):
    """Binary relative entropy d(a||p) in bits."""
    a, p = float(a), float(np.clip(p, 1e-300, 1 - 1e-15))
    t = 0.0
    if a > 0:
        t += a * np.log2(a / p)
    if a < 1:
        t += (1 - a) * np.log2((1 - a) / (1 - p))
    return t


def floor_exact(I, eps):
    """Smallest acceptance probability p of the resampling adversary allowed by
    d(1-eps || p) <= I."""
    a = 1 - eps
    if I <= 0:
        return a
    lo = -(I + 2) / a * np.log(2) - 5
    f = lambda lp: d2(a, np.exp(lp)) - I
    return float(np.exp(brentq(f, min(lo, -700 if I > 900 else lo), np.log(a) - 1e-12)))


def floor_closed(I, eps):
    return 2.0 ** (-(I + h2(eps)) / (1 - eps))


def key_cap(I, eps=0.0, delta=0.0):
    return (I + h2(eps) + delta) / (1 - eps) if eps > 0 else I + delta


def time_to_key(rate, k=128, eps=0.05, delta=0.0):
    """Shortest recording (s) that any protocol needs for a k-bit key."""
    return max(0.0, (k * (1 - eps) - float(h2(eps)) - delta)) / rate
