"""Windowed shared-information budgets for one car (or room) of co-located devices."""
import itertools

import numpy as np

import spectral as sp


def cond_budget(X, Zs, fs, L, W, nw=2.0, ntap=3, pairs=None):
    """X (T, n, p): n co-located devices with p channels each. Zs: name -> (T, m)
    eavesdropper channels. Returns name -> (window, frequency) information density in
    bits/s/Hz averaged over device pairs, for no eavesdropper ('none'), a third
    co-located device ('cabin', if n > 2) and every entry of Zs; plus the degrees of
    freedom of each spectral estimate."""
    T, n, p = len(X) // (W * fs), X.shape[1], X.shape[2]
    names = ["none"] + (["cabin"] if n > 2 else []) + list(Zs)
    out = {k: [] for k in names}
    pairs = pairs or list(itertools.combinations(range(n), 2))
    al = np.concatenate([X.reshape(len(X), -1)] + [Zs[k] for k in Zs], 1).astype(float)
    pos, zi = n * p, {}
    for k in Zs:
        zi[k] = list(range(pos, pos + Zs[k].shape[1]))
        pos += Zs[k].shape[1]
    for i in range(T):
        S, K = sp.csd(sp.tapered_fft(al[i * W * fs:(i + 1) * W * fs], L, nw, ntap))
        r = {k: [] for k in names}
        for a, b in pairs:
            ia, ib = range(a * p, a * p + p), range(b * p, b * p + p)
            r["none"].append(sp.mi_density(S, K, ia, ib))
            if n > 2:
                o = [x for x in range(n) if x not in (a, b)]
                c = o[(a + b) % len(o)]
                r["cabin"].append(sp.mi_density(S, K, ia, ib, range(c * p, c * p + p)))
            for k in Zs:
                r[k].append(sp.mi_density(S, K, ia, ib, zi[k]))
        for k in names:
            out[k].append(np.mean(r[k], 0))
    return {k: np.array(v) for k, v in out.items()}, K


def rates(d, fs, L, fmin=None, fmax=None):
    """Integrate each window's density: name -> (window,) bits/s."""
    return {k: np.array([sp.rate(x, fs, L, fmin, fmax) for x in v]) for k, v in d.items()}
