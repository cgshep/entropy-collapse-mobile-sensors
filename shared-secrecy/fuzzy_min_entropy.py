"""Probability that one guess opens a fuzzy commitment built over FastZIP's fingerprints, and the
guessing cost when the commitment is lengthened to compensate for low min-entropy.

The guess is a fixed string chosen on the other experiment. -log2 of its success probability is
the fuzzy min-entropy that an attacker can realise. With a few hundred commitments the direct
count cannot resolve small probabilities, so the reported value convolves the per-chunk error
distribution on the attacked experiment, i.e. it treats the chunks of a commitment as independent.

Usage: python fuzzy_min_entropy.py FP.pkl"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import fingerprint_attacks as fa
import pipeline as pl
import run_offline as ro

EXPS = ["exp-5_adv", "exp-3_adv"]


def hist(C, T):
    """(candidates, bits+1) error distribution of each candidate over fingerprints T."""
    k = T.shape[1]
    d = ((k - (C.astype(np.float32) * 2 - 1) @ (T.astype(np.float32) * 2 - 1).T) / 2).round().astype(int)
    return np.stack([np.bincount(r, minlength=k + 1) for r in d]) / len(T)


def tail(hs, reps, t):
    """P(sum of errors <= t) for `reps` independent repeats of the blocks in hs."""
    p = np.ones(1)
    for h in hs:
        p = np.convolve(p, h)
    q = np.ones(1)
    for _ in range(reps):
        q = np.convolve(q, p)
    return q[:t + 1].sum()


def best_guess(FP, e, m, chunks=None, widen=1, seed=0, ncand=400):
    """One guess at a string of `chunks` chunks, right if it has at most widen*(1-thr) errors."""
    rng = np.random.default_rng(seed)
    mods = pl.MODS if m == "fused" else [m]
    F = dict(FP[e], fused=fa.fused(FP[e]))
    c = chunks or ro.RUNLEN[m]
    n = c * F[m][0].shape[1]
    T = int(np.floor(widen * (1 - ro.THR[m]) * n + 1e-9))
    cand, htr, hte, s = {}, {}, {}, 0
    test = fa.pool(F, m)
    for k in mods:
        w = pl.CFG[k]["bits"]
        tr = np.vstack([fa.pool(FP[o], k) for o in ro.OTHER[e]])
        U = np.unique(tr, axis=0)
        U = U[rng.permutation(len(U))[:4000]]
        H = hist(U, tr[rng.permutation(len(tr))[:6000]])
        o = np.argsort(H @ np.arange(w + 1))[:ncand]
        cand[k], htr[k], hte[k] = U[o], H[o], hist(U[o], test[:, s:s + w])
        s += w
    pick = {k: 0 for k in mods}                                  # coordinate ascent on the training set
    for _ in range(2):
        for k in mods:
            v = [tail([htr[x][pick[x] if x != k else i] for x in mods], c, T) for i in range(len(cand[k]))]
            pick[k] = int(np.argmax(v))
    g = np.concatenate([cand[k][pick[k]] for k in mods])
    p1 = tail([hte[k][pick[k]] for k in mods], c, T)
    W = fa.windows_of(F, m, c, 4 if m in ("bar", "fused") else 2)
    hits = ((W != g).sum((1, 2)) <= T).sum()
    chunk = ((test != g).sum(1) <= F[m][0].shape[1] - pl.CFG[m]["need"]).mean()
    return dict(exp=e, mod=m, chunks=c, widen=widen, bits=n, errors=T, chunk_first_guess=chunk, h_fuzz_chunk=-np.log2(chunk),
                h_fuzz_commit=-np.log2(p1), opened_directly=hits, errors_per_session=(W != g).sum((1, 2)), commitments=len(W), uniform=-ro._ball(n, T))


def scaled(FP, e, m, chunks):
    ro.RUNLEN[m] = chunks
    r = ro.offline(FP, e, m)
    g = r["guesses"]
    return dict(exp=e, mod=m, chunks=chunks, bits=r["bits"], errors=r["errors"], commitments=r["runs"], legit=r["legit"],
                uniform=r["nominal"], median=np.median(g), q10=np.quantile(g, .1), never=np.isinf(g).mean())


def call(a):
    return a[0](*a[1:])


if __name__ == "__main__":
    FP = pickle.load(open(sys.argv[1], "rb"))
    with ProcessPoolExecutor(4) as ex:
        A = pd.DataFrame(ex.map(call, [(best_guess, FP, e, m) for m in pl.MODS + ["fused"] for e in EXPS]))
    A = A.drop(columns='errors_per_session')
    print(A.round(4).to_string())
    A.to_csv(pl.RESULTS + "fuzzy_min_entropy.csv", index=False)
    # lengths that the FastZIP paper's min-entropy (0.43, 0.19 and 0.33 bits per bit, the last read off its Figure 10) calls for
    with ProcessPoolExecutor(4) as ex:
        S = pd.DataFrame(ex.map(call, [(scaled, FP, e, m, c) for m, c in (("acc_v", 20), ("acc_h", 43), ("fused", 8)) for e in EXPS]))
    print(S.round(3).to_string())
    S.to_csv(pl.RESULTS + "lengthened_commitments.csv", index=False)
