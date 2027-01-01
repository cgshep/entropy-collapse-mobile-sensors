"""How far our FastZIP re-implementation depends on three choices in which it differs from the
authors' evaluation code (github.com/seemoo-lab/fastzip, commit dd572a6). Everything below uses our own
pipeline; authors_code/ runs theirs.

1. Their evaluation aligns every pair of chunks by cross-correlation before comparing them.
2. Their fused chunk pairs a 10 s chunk with the 20 s of pressure that ends with it, ours with the
   20 s that starts with it.
3. Their similar-context attacker submits the other car's chunk that best matches ONE sensor, among
   those within 45 s, instead of one time shift for all sensors.

Usage: python reimplementation_checks.py NPZ_DIR FP.pkl     writes
results/reimplementation/reimplementation_checks.csv"""
import itertools
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import fastzip_data as fd
import fingerprint_attacks as fa
import fuzzy_min_entropy as fm
import pipeline as pl
import sessions as ss

EXTRA = dict(acc_v=2, acc_h=2, gyr=1, bar=4)            # largest lag removed from a pair of chunks (s)
NEED = {m: pl.CFG[m]["need"] for m in pl.MODS + ["fused"]}


def pair_rates(P, F, m):
    """(without, with) per-chunk alignment: genuine acceptance of every pair of phones in a car."""
    c, rows = pl.CFG[m], []
    fs, N, mx = c["fs"], c["chunk"] * c["fs"], EXTRA[m] * c["fs"]
    box = np.ones(9) / 9
    for i, j in ((i, j) for car in (0, 1) for i, j in itertools.combinations(fd.CAR[car], 2)):
        ok = F[m][1][:, i] & F[m][1][:, j]
        plain = ((F[m][0][ok][:, :, i] == F[m][0][ok][:, :, j]).sum(1) >= NEED[m]).mean()
        A, B = [], []
        for s in np.flatnonzero(ok) * 5 * fs:
            a, b = P[m][s:s + N + mx, i], P[m][s:s + N + mx, j]
            if min(len(a), len(b)) < N + mx:
                continue
            u, v = (np.abs(a), np.abs(b)) if c["alpha"] else (a - a.mean(), b - b.mean())
            k = fd.lag(np.convolve(u, box, "same"), np.convolve(v, box, "same"), mx)[0]
            A.append(a[max(k, 0):][:N])
            B.append(b[max(-k, 0):][:N])
        same = pl.bits(np.stack(A)[..., None], m) == pl.bits(np.stack(B)[..., None], m)
        rows.append((plain, (same.sum(1) >= NEED[m]).mean()))
    return np.array(rows)


def align_job(a):
    npz, e, n = a
    A, G, B, _ = fd.load(npz, e)
    P = pl.preprocess(A, G, B)
    F, out = pl.fingerprints(P, np.arange(n) * 5), []
    for m in pl.MODS:
        r = pair_rates(P, F, m)
        for k, name in enumerate(("not aligned", "aligned")):
            out.append(dict(exp=e, mod=m, check="genuine", variant=name, value=r[:, k].mean(), lo=r[:, k].min(), hi=r[:, k].max()))
    return out


def shift(F, k):
    """Fingerprints F with the pressure chunk that starts k steps earlier."""
    T = len(F["bar"][0]) - k
    return {m: tuple(None if x is None else x[:T] if m == "bar" else x[k:] for x in F[m]) for m in pl.MODS}


def similar_context(F, m, vic=9):
    """Their attacker, matched on sensor m: acceptance on m alone and on all four sensors."""
    act = np.all([F[x][1] for x in pl.MODS], 0)
    one = four = n = 0
    for c in (0, 1):
        o = fd.CAR[1 - c]
        for i in fd.CAR[c]:
            for t in np.flatnonzero(act[:, i]):
                lo = max(t - vic, 0)
                d = (F[m][0][lo:t + vic + 1][:, :, o] == F[m][0][t, :, i][None, :, None]).sum(1)
                q = lo + d.argmax(0)
                one += (d.max(0) >= NEED[m]).sum()
                four += (sum((F[x][0][q, :, o] == F[x][0][t, :, i]).sum(1) for x in pl.MODS) >= NEED["fused"]).sum()
                n += 5
    return one / n, four / n


if __name__ == "__main__":
    npz, fp = sys.argv[1:]
    FP = pickle.load(open(fp, "rb"))
    n = [len(FP[e]["bar"][0]) for e in fm.EXPS]
    with ProcessPoolExecutor(4) as ex:
        G = ex.map(align_job, [(npz, e, k) for e, k in zip(fm.EXPS, n)])
        FOL = dict(zip(fm.EXPS, ex.map(ss.following, [npz] * 2, fm.EXPS, n)))
        rows = sum(G, [])
        for k, name in ((0, "starts with the chunk"), (2, "ends with the chunk")):
            Q = {e: shift(FP[e], k) for e in fm.EXPS}
            H = {e: {c: {**shift(FOL[e][c], k), "fit": FOL[e][c]["fit"][k:]} for c in (0, 1)} for e in fm.EXPS}
            for e in fm.EXPS:
                for c in (0, 1):
                    H[e][c]["fused"] = (np.concatenate([H[e][c][m][0] for m in pl.MODS], 1), None)
            S = list(ex.map(ss.job, [(Q, H, e, "fused", 1) for e in fm.EXPS]))
            for e, s in zip(fm.EXPS, S):
                add = lambda check, m, v: rows.append(dict(exp=e, mod=m, check=check, variant=name, value=v))
                f = [r for r in ss.per_chunk(Q, H, e) if r["mod"] == "fused"][0]
                add("following car, per chunk", "fused", f["follow"])
                for q in ("accept_guess", "close_guess", "accept_follow", "close_follow", "accept_cabin"):
                    add("session " + q, "fused", s[q])
                for m in pl.MODS:
                    a, b = similar_context(Q[e], m)
                    add("similar context, this sensor", m, a)
                    add("similar context, all sensors", m, b)
    D = pd.DataFrame(rows)
    D.to_csv("results/reimplementation/reimplementation_checks.csv", index=False)
    print(D.round(4).to_string())
