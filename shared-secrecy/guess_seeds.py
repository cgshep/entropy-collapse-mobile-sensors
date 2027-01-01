"""How far the best guess depends on the random subsample from which it is chosen: success of the guess
per chunk, per session and per commitment (as -log2 of the estimated probability) over 20 seeds. Usage: python guess_seeds.py FP.pkl"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import fuzzy_min_entropy as fm
import pipeline as pl

SESSION = dict(acc_v=6, acc_h=5, gyr=4, bar=5, fused=2)


def one(FP, e, m, seeds=20):
    with np.errstate(divide="ignore"):
        chunk = [100 * fm.best_guess(FP, e, m, 1, seed=s)["chunk_first_guess"] for s in range(seeds)]
        S = {w: [fm.best_guess(FP, e, m, SESSION[m], w, seed=s) for s in range(seeds)] for w in (1, 2)}
        C = [fm.best_guess(FP, e, m, seed=s)["h_fuzz_commit"] for s in range(seeds)]
    out = dict(exp=e, mod=m)
    cols = dict(chunk=chunk, accepted=[100 * r["opened_directly"] / r["commitments"] for r in S[1]],
                accepted_model=[100 * 2 ** -r["h_fuzz_commit"] for r in S[1]],
                close=[100 * r["opened_directly"] / r["commitments"] for r in S[2]],
                close_model=[100 * 2 ** -r["h_fuzz_commit"] for r in S[2]], commitment=C)
    for k, v in cols.items():
        out |= {k: np.mean(v), k + "_min": np.min(v), k + "_max": np.max(v), k + "_seed0": v[0]}
    return out


if __name__ == "__main__":
    FP = pickle.load(open(sys.argv[1], "rb"))
    jobs = [(e, m) for m in pl.MODS + ["fused"] for e in fm.EXPS]
    with ProcessPoolExecutor(4) as ex:
        D = pd.DataFrame(ex.map(one, [FP] * len(jobs), *zip(*jobs)))
    D.to_csv(pl.RESULTS + "guess_seeds.csv", index=False)
    print(D.T.to_string(float_format=lambda x: f"{x:.4f}"))
