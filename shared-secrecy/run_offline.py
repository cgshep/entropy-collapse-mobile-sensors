"""Offline guessing of FastZIP fuzzy commitments, and the gyroscope-only app.

Usage: python run_offline.py FP.pkl OFFLINE.pkl     writes results/offline_guessing.csv and, for the
figure, the number of guesses for every commitment"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import fastzip_data as fd
import fingerprint_attacks as fa
import pipeline as pl

RUNLEN = dict(acc_v=9, acc_h=8, gyr=10, bar=13, fused=3)          # chunks per commitment (paper sizes)
THR = dict(acc_v=.708, acc_h=.75, gyr=.937, bar=.917, fused=.802)
OTHER = {"exp-5_adv": ["exp-3_adv"], "exp-3_adv": ["exp-5_adv"], "exp-4_aligned": ["exp-3_adv", "exp-5_adv"]}


def paired_windows(F, m, c, stride):
    """(nrun, c, bits) for a phone and for the co-located phone in the same chunks."""
    b, a = F[m]
    X, Y = [], []
    for i, j in fa.PAIRS:
        run = []
        for x in np.flatnonzero(a[:, i] & a[:, j]):
            if not run or x - run[-1] >= stride:
                run.append(x)
            if len(run) == c:
                X.append(b[run, :, i]); Y.append(b[run, :, j]); run = []
    return np.array(X), np.array(Y)


def offline(FP, e, m, seed=0):
    rng = np.random.default_rng(seed)
    F = dict(FP[e])
    F["fused"] = fa.fused(FP[e])
    c, stride = RUNLEN[m], 4 if m in ("bar", "fused") else 2
    mods = pl.MODS if m == "fused" else [m]
    books = {k: fa.codebook(np.vstack([fa.pool(FP[o], k) for o in OTHER[e]]), k, rng) for k in mods}
    W = fa.windows_of(F, m, c, stride)
    n = c * W.shape[2]
    T = int(np.floor((1 - THR[m]) * n + 1e-9))
    blocks, s = [], 0
    for k in mods:
        w = pl.CFG[k]["bits"]
        blocks += [(*books[k], W[:, i, s:s + w]) for i in range(c)]
        s += w
    g = fa.offline_attack(blocks, T)
    X, Y = paired_windows(F, m, c, stride)
    legit = ((X != Y).sum((1, 2)) <= T).mean()
    return dict(exp=e, scheme=m, bits=n, errors=T, runs=len(W), guesses=g, legit=legit, nominal=-_ball(n, T),
                book={k: len(books[k][0]) for k in mods})


def _ball(n, t):
    """log2 of the share of n-bit strings within Hamming distance t of a given one."""
    from scipy.stats import binom
    return binom.logcdf(t, n, .5) / np.log(2)


def gyro_only(npz, FP, e, m, step=5, seed=0):
    """Fingerprints of modality m predicted from the gyroscope of the same phone: accuracy
    per bit, acceptance by the co-located phone, per phone pair."""
    def feats(x):
        G = fd.load(npz, x)[1]
        b, a = FP[x][m]
        st = np.arange(b.shape[0]) * step
        return [fa.gyro_features(G, st, m, j) for j in range(10)], b, a
    Xt, bt, at = feats(OTHER[e][0])
    rng = np.random.default_rng(seed)
    X = np.concatenate([Xt[j][at[:, j]] for j in range(10)])
    y = np.concatenate([bt[:, :, j][at[:, j]] for j in range(10)])
    i = rng.permutation(len(X))[:9000]
    Xe, be, ae = feats(e)
    P = np.stack([fa.cross_sensor((X[i], y[i]), Xe[j], m, seed) for j in range(10)], 2)
    own = np.mean([(P[:, :, j] == be[:, :, j])[ae[:, j]].mean() for j in range(10)])
    acc = np.mean([fa.match(P[ae[:, j], :, j], be[ae[:, j], :, j], m).mean() for j in range(10)])
    pr = np.mean([fa.match(P[ae[:, i] & ae[:, j], :, j], be[ae[:, i] & ae[:, j], :, i], m).mean() for i, j in fa.PAIRS])
    return dict(exp=e, mod=m, bit_accuracy=own, accept_same_phone=acc, accept_other_phone=pr)


def job(a):
    return offline(*a)


if __name__ == "__main__":
    FP = pickle.load(open(sys.argv[1], "rb"))
    J = [(FP, e, m) for m in ("fused", "gyr", "acc_h", "bar", "acc_v") for e in ("exp-5_adv", "exp-3_adv")]
    with ProcessPoolExecutor(4) as ex:
        O = list(ex.map(job, J))
    pickle.dump(O, open(sys.argv[2], "wb"))
    rows = []
    for r in O:
        g = r["guesses"]
        rows.append(dict(exp=r["exp"], mod=r["scheme"], commit_bits=r["bits"], errors=r["errors"], runs=r["runs"], legit=r["legit"], uniform=r["nominal"],
                         median=np.median(g), q10=np.quantile(g, .1), q90=np.quantile(g, .9), open40=(g <= 40).mean(),
                         open60=(g <= 60).mean(), open80=(g <= 80).mean(), never=np.isinf(g).mean()))
    D = pd.DataFrame(rows).replace(np.inf, np.nan)
    D.to_csv(pl.RESULTS + "offline_guessing.csv", index=False)
    print(D.round(3).to_string())
