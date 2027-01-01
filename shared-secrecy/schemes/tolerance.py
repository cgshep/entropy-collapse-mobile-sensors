"""Genuine acceptance against best-guess acceptance as the error tolerance varies.

Usage: python tolerance.py CTX_DATA_DIR, after run_schemes.py. Writes ../results/tolerance.csv."""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import bandana
import guess as gs
import perils
from run_schemes import D, OUT, two_cars


def curve(name, X, K, folds, gen, n, extra=(), block=1500):
    """gen: error counts of genuine pairs. The guess is chosen again at every tolerance."""
    T = np.arange(0, n // 2 + 1)
    hit = np.zeros(len(T))
    for tr, te in folds:
        C = np.vstack([gs.periodic(X.shape[1]), *extra, np.unique(X[tr], axis=0)[:6000]])
        S = ((2.0 * X - 1) * K).astype(np.float32)
        best, pick = np.full(len(T), -1.0), np.zeros((len(T), X.shape[1]), np.uint8)
        for i in range(0, len(C), block):
            c = C[i:i + block]
            e = np.rint((n - (2 * c.astype(np.float32) - 1) @ S[tr].T) / 2).astype(int)
            h = np.stack([np.bincount(r, minlength=n + 1) for r in e]).cumsum(1)[:, T] / e.shape[1]
            j = h.argmax(0)
            up = h[j, T] > best
            best[up], pick[up] = h[j, T][up], c[j][up]
        e = (n - ((2 * pick.astype(np.float32) - 1) @ S[te].T)) / 2
        hit += (e <= T[:, None] + 1e-6).sum(1)
    return pd.DataFrame(dict(scheme=name, tolerance=T, bits=n, guess=hit / sum(te.sum() for _, te in folds), sessions=len(X),
                             genuine=[(np.asarray(gen) <= t).mean() for t in T], pairs=len(gen)))


def gait(n):
    F = pickle.load(open(f"{D}/gait/fp.pkl", "rb"))
    N, up = int(n), ("chest", "head", "upperarm", "waist")
    X, K, who, gen = [], [], [], []
    for p, o in F.items():
        w = o[n, "shared"]
        for (k, s), (b, r) in w.items():
            j = np.argsort(-r, kind="stable")[:N]
            X.append(b), who.append(p), K.append(np.isin(np.arange(len(b)), j))
            gen += [(b[j] != w[q, s][0][j]).sum() for q in up if k in up and q != k and (q, s) in w]
    return curve(f"Gait, {n} bits", np.array(X), np.array(K), gs.by_group(np.array(who)), gen, N, [gs.slipped(len(X[0]))])


def audio(T):
    Z = pickle.load(open(f"{D}/perils/audio_{T}.pkl", "rb"))
    m = len(Z[1][1])
    X = np.concatenate([Z[s][1] for s in range(1, 13)])
    sensor, half = np.repeat(np.arange(1, 13), m), np.tile((np.arange(m) >= m // 2).astype(int), 12)
    gen = np.concatenate([(Z[i][1] != Z[i + 1][1]).sum(1) for i in range(1, 12, 2)])
    return curve(f"Sound, {T}", X, np.ones_like(X, bool), two_cars(sensor, half), gen, 496)


def noise(T, n=60):
    own, pairs = perils.noise(D + "/perils/miet", T)
    W = {s: perils.windows(x, n) for s, x in own.items()}
    X = np.concatenate([W[s] for s in sorted(W)])
    sensor = np.concatenate([np.full(len(W[s]), s) for s in sorted(W)])
    half = np.concatenate([(np.arange(len(W[s])) >= len(W[s]) // 2).astype(int) for s in sorted(W)])
    gen = np.concatenate([(perils.windows(x, n) != perils.windows(y, n)).sum(1) for x, y in pairs.values()])
    return curve(f"Noise level, {T}", X, np.ones_like(X, bool), two_cars(sensor, half), gen, n)


if __name__ == "__main__":
    J = [(gait, "32"), (gait, "128"), (audio, "10sec"), (audio, "30sec"), (noise, "5sec")]
    with ProcessPoolExecutor(4) as ex:
        d = pd.concat([f.result() for f in [ex.submit(f, a) for f, a in J]])
    d.to_csv(OUT + "tolerance.csv", index=False)
    for s, g in d.groupby("scheme", sort=False):
        for u in (0.5, 0.8, 0.95):
            r = g[g.genuine >= u].iloc[0] if (g.genuine >= u).any() else None
            print(s, f"genuine>={u:.0%}:", "never" if r is None else f"tolerance {r.tolerance}/{r.bits}, guess {r.guess:.4f}")
