"""Recompute and save the FastZIP fingerprint statistics used in the paper:
co-located acceptance, nominal false accept, random replay from another trip, and
greedy master fingerprints trained on other trips.

Usage: python export_fastzip.py FP.pkl     writes results/fastzip_fingerprints.csv"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import binom

import fingerprint_attacks as fa
import pipeline as pl

OTHER = {"exp-5_adv": ["exp-3_adv"], "exp-3_adv": ["exp-5_adv"], "exp-4_aligned": ["exp-3_adv", "exp-5_adv"]}


def stats(FP, e, m, rng, K=64):
    F = dict(FP[e])
    if m == "fused":
        F["fused"] = fa.fused(FP[e])
    k, need = pl.CFG[m]["bits"], pl.CFG[m]["need"]
    t = fa.tar(F, m)
    target = fa.pool(F, m)
    if m == "fused":
        train = {x: np.vstack([fa.pool(FP[o], x) for o in OTHER[e]]) for x in pl.MODS}
        other = np.hstack([train[x][rng.integers(0, len(train[x]), 20000)] for x in pl.MODS])
        replay = fa.accept_rate(other, target, m).mean()
        M, _ = fa.fused_masters(train, K, rng)
    else:
        train = np.vstack([fa.pool(FP[o], m) for o in OTHER[e]])
        other = train[rng.permutation(len(train))[:20000]]
        replay = fa.accept_rate(other, target, m).mean()
        M, _ = fa.greedy_masters(train, m, K, rng)
    cov = fa.coverage(M, target, m)
    pad = lambda i: cov[min(i, len(cov)) - 1]
    return dict(exp=e, mod=m, bits=k, need=need, n_target=len(target), tar=t.mean(), tar_min=t.min(), tar_max=t.max(),
                nominal=binom.sf(need - 1, k, .5), replay=replay, g1=pad(1), g4=pad(4), g16=pad(16), g64=pad(64), masters=len(M))


def job(a):
    FP, e, m = a
    return stats(FP, e, m, np.random.default_rng(0))


if __name__ == "__main__":
    FP = pickle.load(open(sys.argv[1], "rb"))
    J = [(FP, e, m) for m in ["fused"] + pl.MODS for e in ("exp-5_adv", "exp-3_adv")]
    J += [(FP, "exp-4_aligned", m) for m in pl.MODS]
    with ProcessPoolExecutor(4) as ex:
        D = pd.DataFrame(ex.map(job, J))
    D.to_csv(pl.RESULTS + "fastzip_fingerprints.csv", index=False)
    print(D.round(4).to_string())
