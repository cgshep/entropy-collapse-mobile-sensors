"""Collects the output of run_all.sh, i.e. of the FastZIP authors' own code, for the scripts in shared-secrecy/.

FP.pkl holds {experiment: {sensor: (bits (chunk, bit, phone), active (chunk, phone))}} and FOLLOW.pkl the
fingerprints of the following car. As in the authors' code, the pressure in row t is that of the 20 s that end
with the 10 s chunk t, so the first two rows of pressure are empty and marked inactive.

Usage, from shared-secrecy/: python authors_code/collect.py FASTZIP_OUT NPZ_DIR FP.pkl FOLLOW.pkl
also writes results/genuine.csv (their evaluation of co-located phones, with every pair of chunks aligned),
results/similar_context.csv (their similar-context attacker) and results/authors_code_agreement.csv (their
fingerprints against ours for the phones to which their code applies no delay)"""
import glob
import gzip
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import fingerprint_attacks as fa  # noqa: E402
import pipeline as pl  # noqa: E402

NAME = {"exp-5_adv": "diff-adv", "exp-3_adv": "sim-adv", "exp-4_aligned": "diff-park"}
THEIRS = dict(acc_v="acc_v", acc_h="acc_h", gyr="gyrW", bar="bar")
NO_DELAY = {"exp-5_adv": (2, 3, 4, 5), "exp-3_adv": (2, 3, 4, 6, 7, 10)}


def log(f):
    return json.load(gzip.open(f, "rt"))["results"]


def second(k):
    return int(k.split(",")[1].split("->")[0])


def fingerprints(out, e):
    F = {}
    for m, y in THEIRS.items():
        P, K = ([log(f"{out}/logs/{d}/{NAME[e]}/{y}/{s:02d}.json.gz") for s in range(1, 11)] for d in ("powerful", "keys"))
        n = min(len(p) for p in P)
        assert all([second(k) for k in p][:n] == list(range(0, 5 * n, 5)) for p in P)
        b = np.stack([np.array([[int(c) for c in v["01"]["fp"]] for v in p.values()], np.uint8)[:n] for p in P], 2)
        a = np.zeros((n, 10), bool)
        for s, k in enumerate(K):
            i = np.array([second(t) // 5 for t in k])
            a[i[i < n], s] = True
        F[m] = b, a
    return F


def rows(b, m, n):
    """The first n rows of b, with pressure moved to the chunk that its 20 s end with."""
    return np.concatenate([np.zeros((2,) + b.shape[1:], b.dtype), b])[:n] if m == "bar" else b[:n]


def together(F, Z):
    n = min(len(b) + 2 * (m == "bar") for G in (F, *Z.values()) for m, b in ((m, G[m][0] if G is F else G[y]) for m, y in THEIRS.items()))
    H = {}
    for c, z in Z.items():
        H[c] = {m: (rows(z[y], m, n), None) for m, y in THEIRS.items()}
        H[c]["fused"] = np.concatenate([H[c][m][0] for m in pl.MODS], 1), None
        H[c]["fit"] = z["fit"][np.minimum(np.arange(n) // 4, len(z["fit"]) - 1)]
    return {m: (rows(b, m, n), rows(a, m, n)) for m, (b, a) in F.items()}, H


def genuine(out, e):
    J = {m: {f[-13:-8]: {second(t): round(v["sim"] / 100 * pl.CFG[m]["bits"]) for t, v in log(f).items()}
             for f in glob.glob(f"{out}/logs/benign/{NAME[e]}/{y}/car*/*.json.gz")} for m, y in THEIRS.items()}
    J["fused"] = {}
    for p in J["bar"]:
        D = {m: J[m][p] for m in pl.MODS}
        t = [t for t in D["acc_v"] if t in D["acc_h"] and t in D["gyr"] and t - 10 in D["bar"]]
        J["fused"][p] = {x: sum(D[m][x - 10 * (m == "bar")] for m in D) for x in t}
    out = []
    for m in J:
        r = np.array([np.mean([v >= pl.CFG[m]["need"] for v in d.values()]) for d in J[m].values()])
        assert len(r) == 20
        out.append(dict(exp=e, mod=m, genuine=r.mean(), lo=r.min(), hi=r.max()))
    return out


def similar(out, e):
    """Averages over the 25 pairs of phones of each car: acceptance on the matched sensor and on all four when
    all four are used, and the highest acceptance on the matched sensor over cars and combinations of sensors."""
    A, best = {}, {}
    for f in sorted(glob.glob(f"{out}/similar_{NAME[e]}_*.txt")):
        for line in open(f):
            if line.startswith("sensors"):
                k = f, tuple(line.split()[1:])
                A[k] = []
            elif line[2:3] == "_":
                A[k].append([float(x) for x in line.split(",")[2:]])
    A = {k: np.mean(v, 0) for k, v in A.items()}
    for (_, s), v in A.items():
        for i, y in enumerate(s):
            best[y] = max(best.get(y, 0), v[2 * i])
    B = np.mean([v for (_, s), v in A.items() if len(s) == 4], 0)
    return [dict(exp=e, mod=m, this_sensor=B[2 * i], all_sensors=B[2 * i + 1], this_sensor_highest=best[y]) for i, (m, y) in enumerate(THEIRS.items())]


def agreement(npz, e, F):
    out = []
    for s in NO_DELAY.get(e, ()):
        d = np.load(f"{npz}/{e}_{s:02d}.npz")
        P = pl.preprocess(d["acc"][:, None], d["gyr"][:, None], d["bar"][:, None])
        n = min(len(P["acc_v"]) // 500 - 3, len(F["bar"][0]))
        G = pl.fingerprints(P, np.arange(n) * 5)
        for m in pl.MODS:
            out.append(dict(exp=e, phone=s, mod=m, chunks=n, bits=G[m][0].size, bits_equal=(G[m][0][:, :, 0] == F[m][0][:n, :, s - 1]).sum(),
                            activity_equal=(G[m][1][:, 0] == F[m][1][:n, s - 1]).sum()))
    return out


if __name__ == "__main__":
    out, npz, fp, follow = sys.argv[1:]
    FP, FOL, G, S, A = {}, {}, [], [], []
    for e in NAME:
        F = fingerprints(out, e)
        A += agreement(npz, e, F)
        FP[e], FOL[e] = together(F, pickle.load(open(f"{out}/follow_{NAME[e]}.pkl", "rb")))
        if e in NO_DELAY:
            G += genuine(out, e)
            S += similar(out, e)
        print(e, {m: b.shape for m, (b, _) in FP[e].items()}, "active in all four: %d" % fa.fused(FP[e])[1].sum())
    pickle.dump(FP, open(fp, "wb"))
    pickle.dump(FOL, open(follow, "wb"))
    for name, r in (("genuine", G), ("similar_context", S), ("authors_code_agreement", A)):
        pd.DataFrame(r).to_csv(pl.RESULTS + name + ".csv", index=False)
    print(pd.DataFrame(G).round(4).to_string(), pd.DataFrame(S).round(4).to_string(), sep="\n")
    print(pd.DataFrame(A).groupby("mod")[["chunks", "bits", "bits_equal", "activity_equal"]].sum())
