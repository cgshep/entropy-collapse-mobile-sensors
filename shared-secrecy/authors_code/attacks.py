"""Repeats the paper's FastZIP measurements on fingerprints from the authors' own code (written by run_all.sh)
and sets them beside those from our re-implementation.

Usage, from shared-secrecy/: python authors_code/attacks.py FASTZIP_OUT NPZ_DIR FP.pkl NIST_TOOL
writes results/authors_code.csv (exp, mod, measure, ours, authors) and results/authors_code_agreement.csv"""
import glob
import gzip
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import fingerprint_attacks as fa  # noqa: E402
import fuzzy_min_entropy as fm  # noqa: E402
import min_entropy as me  # noqa: E402
import pipeline as pl  # noqa: E402
import reimplementation_checks as rc  # noqa: E402
import run_offline as ro  # noqa: E402
import sessions as ss  # noqa: E402

NAME = {"exp-5_adv": "diff-adv", "exp-3_adv": "sim-adv"}
THEIRS = dict(acc_v="acc_v", acc_h="acc_h", gyr="gyrW", bar="bar")
ALL = pl.MODS + ["fused"]


def log(f):
    return json.load(gzip.open(f, "rt"))["results"]


def second(k):
    return int(k.split(",")[1].split("->")[0])


def fingerprints(out, e):
    """{sensor: (bits (chunk, bit, phone), active (chunk, phone))} from the authors' logs."""
    F = {}
    for m, y in THEIRS.items():
        P, K = ([log(f"{out}/logs/{d}/{NAME[e]}/{y}/{s:02d}.json.gz") for s in range(1, 11)] for d in ("powerful", "keys"))
        n = len(P[0])
        assert all([second(k) for k in p] == list(range(0, 5 * n, 5)) for p in P)
        b = np.stack([np.array([[int(c) for c in v["01"]["fp"]] for v in p.values()], np.uint8) for p in P], 2)
        a = np.zeros((n, 10), bool)
        for s, k in enumerate(K):
            a[[second(t) // 5 for t in k], s] = True
        F[m] = b, a
    n = min(len(b) for b, _ in F.values())
    return {m: (b[:n], a[:n]) for m, (b, a) in F.items()}


def with_fused(H):
    """Following-car fingerprints {car: {sensor: ...}} with the four sensors joined."""
    return {c: dict(h, fused=(np.concatenate([h[m][0] for m in pl.MODS], 1), None)) for c, h in H.items()}


def follower(out, e, F):
    """Following-car fingerprints, and F cut to the same number of chunks."""
    Z = pickle.load(open(f"{out}/follow_{NAME[e]}.pkl", "rb"))
    n = min(len(F["bar"][0]), *(len(z["bar"]) for z in Z.values()))
    H = {c: dict({m: (z[y][:n], None) for m, y in THEIRS.items()}, fit=z["fit"][np.minimum(np.arange(n) // 4, len(z["fit"]) - 1)]) for c, z in Z.items()}
    return {m: (b[:n], a[:n]) for m, (b, a) in F.items()}, with_fused(H)


def their_window(F, H):
    """The same fingerprints with the fused chunk built from the 20 s of pressure that end with it."""
    return rc.shift(F, 2), with_fused({c: dict(rc.shift(h, 2), fit=h["fit"][2:]) for c, h in H.items()})


def genuine(out, e):
    """Acceptance of co-located phones in the authors' evaluation, averaged over the 20 pairs."""
    J = {m: {f[-13:-8]: {second(t): round(v["sim"] / 100 * pl.CFG[m]["bits"]) for t, v in log(f).items()}
             for f in glob.glob(f"{out}/logs/benign/{NAME[e]}/{y}/car*/*.json.gz")} for m, y in THEIRS.items()}
    r = {m: np.mean([np.mean([v >= pl.CFG[m]["need"] for v in d.values()]) for d in J[m].values()]) for m in J}
    f = []
    for p in J["bar"]:
        D = {m: J[m][p] for m in J}
        t = [t for t in D["acc_v"] if t in D["acc_h"] and t in D["gyr"] and t - 10 in D["bar"]]
        f.append(np.mean([sum(D[m][x - 10 * (m == "bar")] for m in D) >= pl.CFG["fused"]["need"] for x in t]))
    return dict(r, fused=np.mean(f))


def similar(out, e):
    """Their similar-context attacker, averaged over the 25 pairs of phones per car: acceptance on the matched
    sensor and on all four with the four sensors, and the highest rate on the matched sensor over the
    combinations of sensors and the two cars, which is what the FastZIP paper plots."""
    A, B, best = {}, [], {m: 0. for m in pl.MODS}
    for f in sorted(glob.glob(f"{out}/similar_{NAME[e]}_*.txt")):
        for l in open(f):
            if l.startswith("sensors"):
                k = f, tuple(l.split()[1:])
                A[k] = []
            elif l[2:3] == "_":
                A[k].append([float(x) for x in l.split(",")[2:]])
    back = {y: m for m, y in THEIRS.items()}
    for (_, s), v in A.items():
        v = np.mean(v, 0)
        for i, y in enumerate(s):
            best[back[y]] = max(best[back[y]], v[2 * i])
        if len(s) == 4:
            B.append(v)
    B = np.mean(B, 0)
    return {m: (B[2 * i], B[2 * i + 1], best[m]) for i, m in enumerate(pl.MODS)}


def commitment(a):
    F, e, m = a
    return np.median(ro.offline(F, e, m)["guesses"]), fm.best_guess(F, e, m)["h_fuzz_commit"]


def lengthened(a):
    """Commitments of the length that the published min-entropy calls for."""
    return fm.scaled(*a)["median"]


def attacks(F, FOL, nist_tool, ex):
    """{(exp, sensor, measure): value} for one set of fingerprints."""
    V = {}
    J = [(e, m) for m in ("fused", "gyr", "acc_h", "acc_v", "bar") for e in fm.EXPS]
    C = ex.map(commitment, [(F, e, m) for e, m in J])
    S, S3 = (ex.map(ss.job, [(F, FOL, e, m, k) for e, m in J]) for k in (1, 3))
    for (e, m), c, s, s3 in zip(J, C, S, S3):
        V[e, m, "commitment median (log2)"], V[e, m, "commitment best guess (-log2)"] = c
        for k in ("sessions", "accept_guess", "close_guess", "accept_follow", "close_follow"):
            V[e, m, "tripled session " + k] = s3[k]
        V[e, m, "sessions"] = s["sessions"]
        for k in ("accept_guess", "close_guess", "close_guess_lo", "close_guess_hi", "accept_follow", "close_follow", "accept_cabin"):
            V[e, m, "session " + k] = s[k]
    for e in fm.EXPS:
        for r in ss.per_chunk(F, FOL, e):
            V[e, r["mod"], "chunk follow"] = r["follow"]
        for m in ALL:
            V[e, m, "chunk genuine, not aligned"] = np.mean(fa.tar(dict(F[e], fused=fa.fused(F[e])), m))
    for m in ALL:
        x = np.concatenate([me.stream(dict(F[e], fused=fa.fused(F[e])), m, range(10), 1) for e in me.EXPS])
        V["both", m, "min-entropy per bit"] = me.nist(nist_tool, x)[0]
    return V


if __name__ == "__main__":
    out, npz, fp, tool = sys.argv[1:]
    ours = pickle.load(open(fp, "rb"))
    theirs, FOL = {}, {}
    for e in fm.EXPS:
        theirs[e], FOL[e] = follower(out, e, fingerprints(out, e))
    rows = []                                                    # same recordings, no clock correction on either side
    for e, phones in (("exp-5_adv", (2, 3, 4, 5)), ("exp-3_adv", (2, 3, 4, 6, 7, 10))):
        for s in phones:                                         # the phones for which their code applies no delay
            d = np.load(f"{npz}/{e}_{s:02d}.npz")
            P = pl.preprocess(d["acc"][:, None], d["gyr"][:, None], d["bar"][:, None])
            n = min(len(P["acc_v"]) // 500 - 3, len(theirs[e]["bar"][0]))
            G = pl.fingerprints(P, np.arange(n) * 5)
            for m in pl.MODS:
                rows.append(dict(exp=e, phone=s, mod=m, chunks=n, bits=G[m][0].size, bits_equal=(G[m][0][:, :, 0] == theirs[e][m][0][:n, :, s - 1]).sum(),
                                 activity_equal=(G[m][1][:, 0] == theirs[e][m][1][:n, s - 1]).sum()))
    A = pd.DataFrame(rows)
    A.to_csv("results/authors_code_agreement.csv", index=False)
    print(A.groupby("mod")[["chunks", "bits", "bits_equal", "activity_equal"]].sum())
    with ProcessPoolExecutor(4) as ex:
        H = dict(zip(fm.EXPS, ex.map(ss.following, [npz] * 2, fm.EXPS, [len(ours[e]["bar"][0]) for e in fm.EXPS])))
        T, O = attacks(theirs, FOL, tool, ex), attacks(ours, H, tool, ex)
        for V, F, L in ((T, theirs, FOL), (O, ours, H)):
            W = {e: their_window(F[e], L[e]) for e in fm.EXPS}
            Q, G = ({e: w[i] for e, w in W.items()} for i in (0, 1))
            for e in fm.EXPS:
                V[e, "fused", "chunk follow, their window"] = [r for r in ss.per_chunk(Q, G, e) if r["mod"] == "fused"][0]["follow"]
                s = ss.job((Q, G, e, "fused", 1))
                for x in ("accept_guess", "close_guess", "accept_follow", "close_follow", "accept_cabin"):
                    V[e, "fused", f"session {x}, their window"] = s[x]
    with ProcessPoolExecutor(4) as ex:                           # own pool: fm.scaled changes the commitment lengths
        J = [(e, m, c) for m, c in (("fused", 8), ("acc_h", 43), ("acc_v", 20)) for e in fm.EXPS]
        for V, F in ((T, theirs), (O, ours)):
            for (e, m, _), v in zip(J, ex.map(lengthened, [(F, *j) for j in J])):
                V[e, m, "lengthened commitment median (log2)"] = v
    for e in fm.EXPS:
        for m, v in genuine(out, e).items():
            T[e, m, "chunk genuine, their evaluation"] = v
        for m, v in similar(out, e).items():
            T.update({(e, m, "similar context, " + k): x for k, x in zip(("this sensor", "all sensors", "this sensor, highest"), v)})
    D = pd.DataFrame([dict(exp=k[0], mod=k[1], measure=k[2], ours=O.get(k, np.nan), authors=v) for k, v in T.items()]).sort_values(["measure", "mod", "exp"])
    D.to_csv("results/authors_code.csv", index=False)
    print(D.round(4).to_string())
