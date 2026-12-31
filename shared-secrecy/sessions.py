"""Adversaries against whole FastZIP sessions, at the fingerprint lengths of the FastZIP paper
rounded up to whole chunks. A session is a run of consecutive active chunks of one phone.

An active adversary submits one string per session. It is accepted outright if it has at most
(1-thr)n errors. With up to 2(1-thr)n errors it is not accepted, but the FastZIP paper counts it
as a failure of offline protection, because the key can then be searched for by brute force.
Four strings are tested: the best fixed guess from the other experiment, a random fingerprint
string from the other experiment, and the string recorded at the same time by the following car
(oracle time shift) or by another phone in the cabin.

Usage: python sessions.py NPZ_DIR|FOLLOW.pkl FP.pkl     (FOLLOW.pkl: following-car fingerprints already
computed by authors_code/collect.py)     writes results/fastzip_sessions.csv and
results/following_car.csv (the following car's acceptance per chunk)"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import fastzip_data as fd
import fingerprint_attacks as fa
import fuzzy_min_entropy as fm
import pipeline as pl
import run_offline as ro

CHUNKS = dict(acc_v=6, acc_h=5, gyr=4, bar=5, fused=2)          # 140, 120, 50, 60 and 100 bits, rounded up
EXPS = fm.EXPS + ["exp-4_aligned"]
PAPER_BITS = dict(acc_v=140, acc_h=120, gyr=50, bar=60, fused=100)


def following(npz, e, starts):
    """{car: fingerprints of the other car's phones, re-aligned to this car by an oracle}."""
    A, G, B, _ = fd.load(npz, e)
    V, gz = fd.vertical(A), G[:, :, 2].astype(float)
    out = {}
    for c in (0, 1):
        L, q = fd.follow_lags(V, gz, fd.CAR[c][2], fd.CAR[1 - c][2])
        o = fd.CAR[1 - c]
        P = pl.preprocess(*(fd.realign(x[:, o], L, 20, fs) for x, fs in ((A, 100), (G, 100), (B, 10))))
        out[c] = pl.fingerprints(P, np.arange(starts) * 5)
        out[c]["fused"] = (np.concatenate([out[c][m][0] for m in pl.MODS], 1), None)
        out[c]["fit"] = q[np.minimum(np.arange(starts) * 5 // 20, len(q) - 1)]
    return out


def per_chunk(FP, FOL, e, qmin=1.5):
    """Share of active chunks in which the following car's fingerprint is accepted, overall and
    where the fit of the oracle alignment (summed Fisher z of two correlations) exceeds qmin."""
    F, rows = dict(FP[e], fused=fa.fused(FP[e])), []
    for m in pl.MODS + ["fused"]:
        hit = []
        for c in (0, 1):
            for i in fd.CAR[c]:
                ok = F[m][1][:, i]
                h = fa.match(F[m][0][ok][:, :, i][..., None].swapaxes(1, 2), FOL[e][c][m][0][ok].swapaxes(1, 2), m)
                hit += [np.column_stack([h.mean(1), FOL[e][c]["fit"][ok] > qmin])]
        hit = np.concatenate(hit)
        good = hit[:, 1] == 1
        rows.append(dict(exp=e, mod=m, chunks=len(hit), follow=hit[:, 0].mean() if len(hit) else np.nan,
                         follow_confident=hit[good, 0].mean() if good.any() else np.nan, confident_share=good.mean() if len(hit) else np.nan))
    return rows


def runs(active, c, stride):
    out, run = [], []
    for x in np.flatnonzero(active):
        if not run or x - run[-1] >= stride:
            run.append(x)
        if len(run) == c:
            out.append(run)
            run = []
    return np.array(out, int).reshape(-1, c)


def job(a):
    FP, FOL, e, m, mult = a
    rng = np.random.default_rng(0)
    F = dict(FP[e], fused=fa.fused(FP[e]))
    b, act = F[m]
    c, stride = CHUNKS[m] * mult, 4 if m in ("bar", "fused") else 2
    n = c * b.shape[1]
    lim = [int(np.floor(w * (1 - ro.THR[m]) * n + 1e-9)) for w in (1, 2)]
    if m == "fused":
        tr = np.hstack([(lambda T: T[rng.integers(0, len(T), 50000)])(fa.pool(FP[ro.OTHER[e][0]], k)) for k in pl.MODS])
    else:
        tr = fa.pool(FP[ro.OTHER[e][0]], m)
    err = {k: [] for k in ("replay", "follow", "cabin")}
    who = []
    for car in (0, 1):
        for i in fd.CAR[car]:
            R = runs(act[:, i], c, stride)
            own = b[R, :, i]                                       # sessions, chunks, bits
            who += [(car, i, r[0]) for r in R]
            err["replay"].append(np.stack([(own != tr[rng.integers(0, len(tr), own.shape[:2])]).sum((1, 2)) for _ in range(20)], 1))
            f = FOL[e][car][m][0]
            err["follow"].append(np.stack([(own != f[R, :, y]).sum((1, 2)) for y in range(5)], 1))
            err["cabin"].append(np.stack([(own != b[R, :, y]).sum((1, 2)) for y in fd.CAR[car] if y != i], 1))
    r = dict(exp=e, mod=m, chunks=c, bits=n, paper_bits=PAPER_BITS[m] * mult, sessions=len(who))
    who = np.array(who)
    cl = np.unique(np.column_stack([who[:, 0], who[:, 2] // 60]), axis=0, return_inverse=True)[1].ravel()   # car x 5 min
    for w, t in zip(("accept", "close"), lim):
        g = fm.best_guess(FP, e, m, c, 1 if w == "accept" else 2)
        ok = g["errors_per_session"] <= t
        k, s = np.bincount(cl), np.bincount(cl, ok)
        j = rng.integers(0, len(k), (4000, len(k)))
        r.update(dict(zip((f"{w}_guess_lo", f"{w}_guess_hi"), np.quantile(s[j].sum(1) / k[j].sum(1), (.025, .975)))))
        r.update({f"{w}_errors": t, f"{w}_uniform": -ro._ball(n, t), f"{w}_guess_n": g["opened_directly"],
                  f"{w}_guess": g["opened_directly"] / len(who), f"{w}_guess_model": 2 ** -g["h_fuzz_commit"]})
        r.update({f"{w}_{k}": np.mean(np.concatenate(v) <= t) for k, v in err.items()})
    return r


if __name__ == "__main__":
    npz, fp = sys.argv[1:]
    FP = pickle.load(open(fp, "rb"))
    if npz.endswith(".pkl"):
        FOL = pickle.load(open(npz, "rb"))
    else:
        with ProcessPoolExecutor(2) as ex:
            FOL = dict(zip(EXPS, ex.map(following, [npz] * 3, EXPS, [len(FP[e]["bar"][0]) for e in EXPS])))
    pd.DataFrame(sum((per_chunk(FP, FOL, e) for e in EXPS), [])).to_csv(pl.RESULTS + "following_car.csv", index=False)
    with ProcessPoolExecutor(4) as ex:
        D = pd.DataFrame(ex.map(job, [(FP, FOL, e, m, k) for k in (1, 3) for m in pl.MODS + ["fused"] for e in fm.EXPS]))
    D.to_csv(pl.RESULTS + "fastzip_sessions.csv", index=False)
    print(D.round(4).T.to_string())
