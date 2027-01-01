"""NFC tap budgets (Gurulian et al. relay data), the impersonation floor they imply, and
cross-validated verifiers (random replay, best single recorded context, remote relay)."""
import numpy as np
import pandas as pd

import relay_budget as rb
import theory as th

D = "/home/user/entropy-collapse-mobile-sensors/datasets/relay"


def budgets(T, rng, nnull=20):
    rows = []
    for s in rb.SENSORS:
        df = T[s]
        for lev in ("m", "ms", "all"):
            FA, FB, FR = (rb.feats(df[c], lev) for c in "ABR")
            GA, GB, GR = (rb.gauss_scores(F, rng) for F in (FA, FB, FR))
            gc, ks = rb.gc_mi(GA, GB), rb.ksg_mi(GA, GB)
            gr = rb.gc_mi(GA, GR)
            null = [rb.gc_mi(GA, GB[rng.permutation(len(GB))]) for _ in range(nnull)]
            rows.append(dict(sensor=s, level=lev, n=len(df), dims=FA.shape[1], gc=gc, ksg=ks, gc_remote=gr,
                             null_mean=np.mean(null), null_q95=np.quantile(null, .95)))
    R = pd.DataFrame(rows)
    R["I"] = R[["gc", "ksg"]].max(1).clip(lower=0)
    R["floor_far_at_95"] = [th.floor_exact(i, .05) for i in R.I]
    return R


def joint(T, rng, lev="ms"):
    ids = sorted(set.intersection(*[set(T[s].index) for s in rb.SENSORS]))
    F = {c: np.hstack([rb.gauss_scores(rb.feats(T[s].loc[ids, c], lev), rng) for s in rb.SENSORS]) for c in "ABR"}
    return ids, F


def verifiers(T, rng):
    rows = []
    for s in rb.SENSORS:
        FA, FB, FR = (rb.feats(T[s][c], "all") for c in "ABR")
        r = rb.crossval_verifier(FA, FB, FR, rng)
        rows.append(dict(sensor=s, n=len(FA), **r))
    ids, F = joint(T, rng, "all")
    rows.append(dict(sensor="all7", n=len(ids), **rb.crossval_verifier(F["A"], F["B"], F["R"], rng)))
    return pd.DataFrame(rows)
