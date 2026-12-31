"""H2H heartbeat authentication (Rostami, Juels and Koushanfar, CCS 2013) from MIT-BIH and Fantasia.

Inter-pulse intervals are quantised to 8 bits and Gray-coded; the four low bits of 15 intervals
are compared with the paper's Neyman-Pearson test. The paper does not give the quantiser, so
`quantise` offers a fixed step and two that normalise by the wearer's own statistics."""
import glob
import os

import numpy as np
import wfdb
from scipy.stats import binom, norm

N = 15
ERR = np.array([0.009, 0.018, 0.039, 0.080])                       # Table 2, bits 4 to 1
TABLE2 = np.array([0.27, 0.80, 0.90, 0.98, 1, 1, 1, 1])            # per-bit entropies, bits 8 to 1
GRAY = np.arange(256) ^ (np.arange(256) >> 1)
BEATS = list("NLRBAaJSVrFejnE/fQ")


def low4(q):
    return ((GRAY[q][..., None] >> np.array([3, 2, 1, 0])) & 1).astype(np.uint8)


def test(n=N, fn=1e-4):
    """threshold, false positive rate for uniform bits, and score of each error count per bit"""
    k = np.arange(n + 1)
    P = np.tile(binom.logpmf(k, n, 0.5), (4, 1))
    Q = np.array([binom.logpmf(k, n, e) for e in ERR])
    grid = lambda L: sum(L[i].reshape([-1 if j == i else 1 for j in range(4)]) for i in range(4)).ravel()
    S, p, q = grid(Q - P), np.exp(grid(P)), np.exp(grid(Q))
    o = np.argsort(S)
    c = np.searchsorted(np.cumsum(q[o]), fn)
    return S[o][c], p[o][c:].sum(), Q - P


TH, CLAIM, SCORE = test()


def intervals(rec):
    ext = "atr" if os.path.exists(rec + ".atr") else "ecg"
    a, fs = wfdb.io.rdann(rec, ext), wfdb.io.rdheader(rec).fs
    x = np.diff(np.asarray(a.sample)[np.isin(a.symbol, BEATS)]) / fs * 1000
    return x[(x > 250) & (x < 2040)]


def quantise(x, how):
    if isinstance(how, (int, float)):
        return np.clip((x / how).astype(int), 0, 255)
    if how == "record":
        mu, sd = x.mean(), x.std()
    else:                                                          # the last `how[1]` beats
        w = how[1]
        c, c2 = np.cumsum(np.r_[0, x]), np.cumsum(np.r_[0, x ** 2])
        i = np.arange(w, len(x))
        mu = (c[i] - c[i - w]) / w
        sd = np.sqrt(np.maximum((c2[i] - c2[i - w]) / w - mu ** 2, 1e-6))
        x = x[w:]
    return np.clip((norm.cdf((x - mu) / np.maximum(sd, 4)) * 256).astype(int), 0, 255)


def sessions(q):
    m = len(q) // N
    return low4(q[:m * N].reshape(m, N))


def accept(G, S):
    X = S[0].reshape(-1, N, 4)
    out = np.zeros((len(G), len(X)), bool)
    for i, g in enumerate(G.reshape(-1, N, 4)):
        u = (X != g).sum(1)
        out[i] = SCORE[np.arange(4), u].sum(1) >= TH
    return out


def two_leads(rec):
    """R-peak times of the two leads, each located on its own signal near the annotated beat"""
    r, a = wfdb.io.rdrecord(rec), wfdb.io.rdann(rec, "atr")
    s = np.asarray(a.sample)[np.isin(a.symbol, BEATS)]
    s = s[(s > 40) & (s < len(r.p_signal) - 40)]
    out = []
    for lead in (0, 1):
        x = r.p_signal[:, lead] - np.median(r.p_signal[:, lead])
        w = np.stack([x[k - 18:k + 19] for k in s])
        m = np.median(w, 0)
        k0 = np.abs(m).argmax()
        lo = max(1, k0 - 7)
        w = w * np.sign(m[k0])
        k = w[:, lo:min(36, k0 + 8)].argmax(1) + lo
        i = np.arange(len(s))
        p, c, n = w[i, k - 1], w[i, k], w[i, np.minimum(k + 1, 36)]
        d = p - 2 * c + n
        d = np.where(np.abs(d) > 1e-9, d, -1)
        out.append((s - 18 + k + np.clip(0.5 * (p - n) / d, -0.5, 0.5)) / r.fs * 1000)
    a, b = (np.diff(t) for t in out)
    ok = (a > 250) & (a < 2040) & (b > 250) & (b < 2040)
    return a[ok], b[ok]


def records(d):
    return {os.path.basename(f)[:-4]: f[:-4] for f in sorted(glob.glob(d + "/mitdb/*.atr")) + sorted(glob.glob(d + "/f*.ecg")) if os.path.getsize(f)}
