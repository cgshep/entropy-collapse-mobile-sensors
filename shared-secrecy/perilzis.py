"""Shared-information rates of the slow PerilZIS sensors (SensorTags at 10 Hz)."""
import glob
import itertools

import numpy as np

import spectral as sp

FS = 10.0
KINDS = ["lux", "hum", "tmp", "bar"]
OFFICE = [list(range(1, 9)), list(range(9, 17)), list(range(17, 25))]
CARS = [list(range(1, 7)), list(range(7, 13))]


def load_office(d, kinds=KINDS):
    """{(kind, tag): float32 array on a common 10 Hz grid}, start time (epoch s)."""
    raw = {}
    for k in kinds:
        for f in sorted(glob.glob(f"{d}/{k}_*.npz")):
            z = np.load(f)
            t, v = z["t"], z["v"]
            if k == "lux":                              # documented glitch value
                m = v != np.float32(13.6)
                t, v = t[m], v[m]
            raw[k, int(f[-6:-4])] = t, v
    t0 = max(t[0] for t, _ in raw.values())
    t1 = min(t[-1] for t, _ in raw.values())
    g = np.arange(t0, t1, 1 / FS)
    out = {}
    for key, (t, v) in raw.items():
        o = np.argsort(t, kind="stable")
        out[key] = np.interp(g, t[o], v[o]).astype(np.float32)
    return out, t0


def pair_rates(X, Z, L, W, pairs, fmin=0.0, fmax=None, nw=2.0, ntap=3, shift=0):
    """X (T, n) devices of one room; Z (T, m) eavesdropper channels or None.
    Returns (window, pair) bits/s and the same given Z. shift>0 delays the second
    device by that many windows, which gives the estimator's null."""
    n = X.shape[1]
    A = X if Z is None else np.hstack([X, Z])
    zi = range(n, A.shape[1])
    N = int(W * FS)
    T = len(A) // N
    R, C = [], []
    J = []
    for i in range(T):
        w = np.diff(A[i * N:(i + 1) * N].astype(float), axis=0)
        w /= w.std(0) + 1e-9
        w += 1e-3 * np.random.default_rng(i).standard_normal(w.shape)
        J.append(sp.tapered_fft(w, L, nw, ntap))
    for i in range(T):
        r, c = [], []
        for a, b in pairs:
            U = J[i].copy()
            if shift:
                U[:, :, b] = J[(i + shift) % T][:, :, b]
            S, K = sp.csd(U[:, :, [a, b] + list(zi)])
            r.append(sp.rate(sp.mi_density(S, K, [0], [1]), FS, L, fmin, fmax))
            if Z is not None:
                c.append(sp.rate(sp.mi_density(S, K, [0], [1], range(2, S.shape[1])), FS, L, fmin, fmax))
        R.append(r)
        C.append(c)
    return np.array(R), np.array(C)


def all_pairs(n):
    return list(itertools.combinations(range(n), 2))


PAIRS8 = [(0, 1), (4, 5), (6, 7), (0, 4), (1, 6), (2, 5)]        # device 3 plays the eavesdropper


def room_job(a):
    """One sensor in one room: no eavesdropper, four devices of another room, an app on a
    third device in the same room that reads the other sensors, and the shifted null."""
    grid, k, ids, other, kinds, L, W = a
    z = np.load(grid)
    get = lambda q, s: z[f"{q}_{s:02d}"].reshape(len(z[f"{q}_{s:02d}"]), -1)[:, 0]
    X = np.stack([get(k, s) for s in ids], 1)
    P = [p for p in PAIRS8 if max(p) < len(ids)]
    R, A = pair_rates(X, np.stack([get(k, s) for s in other], 1), L, W, P)
    _, C = pair_rates(X, np.stack([get(q, ids[3]) for q in kinds if q != k], 1), L, W, P)
    N, _ = pair_rates(X, None, L, W, P, shift=7)
    return k, ids[0], R.mean(1), A.mean(1), C.mean(1), N.mean(1)
