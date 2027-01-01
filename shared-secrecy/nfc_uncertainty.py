"""Uncertainty of the NFC results.

For each sensor, the cross-validated classifier of relay_budget.crossval_verifier is
retrained with SEEDS random fold assignments; rates are averaged over seeds and their 95%
intervals come from resampling taps. The standard error of the shared information is a
delete-block jackknife over 20 blocks of taps, for the feature set and estimator that give
the largest value in results/nfc_budgets.csv. Writes results/nfc_uncertainty.csv.

Usage: python nfc_uncertainty.py [RELAY_DIR] [SEEDS]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import relay_budget as rb
import run_nfc
import theory as th

HERE = Path(__file__).resolve().parent
RATES = ("tar", "far", "master", "remote")


def jackknife(FA, FB, est, rng, blocks=20):
    n = len(FA)
    b = rng.permutation(n) % blocks
    G = lambda F: rb.gauss_scores(F, rng)
    full = est(G(FA), G(FB))
    v = np.array([est(G(FA[b != k]), G(FB[b != k])) for k in range(blocks)])
    return full, np.sqrt((blocks - 1) / blocks * ((v - v.mean()) ** 2).sum())


def rates(FA, FB, FR, seeds, rng, nboot=2000):
    per = [rb.crossval_verifier(FA, FB, FR, np.random.default_rng(s), per_tap=True, with_eer=True) for s in range(seeds)]
    out = {}
    for r in RATES:
        x = np.array([p[r] for p in per])                      # seeds x taps
        t = x.mean(0)
        bs = t[rng.integers(0, len(t), (nboot, len(t)))].mean(1)
        out |= {r: t.mean(), r + "_lo": np.quantile(bs, .025), r + "_hi": np.quantile(bs, .975),
                r + "_sd_seed": x.mean(1).std(ddof=1)}
    for r in ("eer", "eer_remote"):
        x = np.array([p[r] for p in per])
        out |= {r: x.mean(), r + "_sd_seed": x.std(ddof=1)}
    return out


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent / "datasets" / "relay")
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    T, rng = rb.load(d), np.random.default_rng(1)
    N = pd.read_csv(HERE / "results" / "nfc_budgets.csv")
    best = N.loc[N.groupby("sensor").I.idxmax()].set_index("sensor")
    rows = []
    for s in rb.SENSORS:
        FA, FB, FR = (rb.feats(T[s][c], "all") for c in "ABR")
        w = best.loc[s]
        est = rb.gc_mi if w.gc >= w.ksg else rb.ksg_mi
        I, se = jackknife(*(rb.feats(T[s][c], w.level) for c in "AB"), est, rng)
        rows.append(dict(sensor=s, n=len(FA), I=I, I_se=se, bound_lo=th.floor_exact(I + 1.96 * se, .05),
                         bound_hi=th.floor_exact(max(I - 1.96 * se, 0), .05), **rates(FA, FB, FR, seeds, rng)))
        print(rows[-1], flush=True)
    for lev, name in (("ms", "all7_14"), ("all", "all7")):
        ids, F = run_nfc.joint(T, rng, lev)
        I, se = jackknife(F["A"], F["B"], rb.gc_mi, rng)
        r = rates(F["A"], F["B"], F["R"], seeds, rng) if lev == "all" else {}
        rows.append(dict(sensor=name, n=len(ids), I=I, I_se=se, bound_lo=th.floor_exact(I + 1.96 * se, .05),
                         bound_hi=th.floor_exact(max(I - 1.96 * se, 0), .05), **r))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(HERE / "results" / "nfc_uncertainty.csv", index=False)
