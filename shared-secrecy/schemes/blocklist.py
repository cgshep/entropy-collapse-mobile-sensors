"""A device refuses its own fingerprint when one of K common guesses would open it.

The list is built greedily on training sessions: guess k+1 is the string that opens most of the
sessions that the first k leave. The attacker knows the list, and plays the string that opens
most of the training sessions which the device would still use, i.e. guess K+1.

Usage: python blocklist.py CTX_DATA_DIR FASTZIP_FP.pkl     writes ../results/blocklist.csv"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import guess as gs
import h2h
import perils

D, FZ = sys.argv[1], sys.argv[2]
KS = [0, 1, 3, 10, 30, 100, 300]


def greedy(C, S, tr, te, accept, group, K=max(KS)):
    """per K: test sessions refused, still used, and opened by guess K+1"""
    A = np.concatenate([accept(C[i:i + 1000], tuple(x[tr] for x in S)) for i in range(0, len(C), 1000)])
    Ste = tuple(x[te] for x in S)
    left_tr, left_te = np.ones(A.shape[1], bool), np.ones(int(te.sum()), bool)
    n, out = A.sum(1).astype(int), {}
    for k in range(K + 1):
        j = int(n.argmax())
        h = accept(C[j:j + 1], Ste)[0]
        if k in KS:
            out[k] = (int((~left_te).sum()), int(left_te.sum()), int((h & left_te).sum()))
        new = A[j] & left_tr
        if not new.any():                                       # nothing left to learn from: later K are the same
            for q in KS:
                out.setdefault(q, out[max(x for x in out)])
            break
        n -= A[:, new].sum(1)
        left_tr &= ~new
        left_te &= ~h
    return out


def summarise(name, parts, genuine=None):
    rows = []
    for k in KS:
        r, u, h = np.sum([p[k] for p in parts], 0)
        rows.append(dict(scheme=name, K=k, refused=r / (r + u), used=u, opened=h, rate=h / max(u, 1)))
    return rows


def gait(n):
    F = pickle.load(open(f"{D}/gait/fp.pkl", "rb"))
    N, t = {"128": (128, 25), "32": (32, 8)}[n]
    X, K, who = [], [], []
    for p, o in F.items():
        for b, r in o[n, "shared"].values():
            X.append(b), who.append(p), K.append(np.isin(np.arange(len(b)), np.argsort(-r, kind="stable")[:N]))
    X, K, who = np.array(X), np.array(K), np.array(who)
    P = np.vstack([gs.periodic(X.shape[1]), gs.slipped(X.shape[1])])
    return summarise(f"Gait, {n} bits", [greedy(np.vstack([P, X[tr]]), (X, K), tr, te, gs.hamming(t), who) for tr, te in gs.by_group(who)])


def heart(step):
    X, who = [], []
    for i, f in enumerate(h2h.records(D + "/heart").values()):
        x = h2h.sessions(h2h.quantise(h2h.intervals(f), step))
        X.append(x), who.append(np.full(len(x), i))
    X, who = np.concatenate(X), np.concatenate(who)
    X = X.reshape(len(X), -1)
    const = np.stack([np.tile([(c >> j) & 1 for j in (3, 2, 1, 0)], h2h.N) for c in range(16)]).astype(np.uint8)
    rng, parts = np.random.default_rng(0), []
    for tr, te in gs.by_group(who):
        i = rng.permutation(np.flatnonzero(tr))[:3000]
        parts.append(greedy(np.vstack([const, X[i]]), (X,), tr, te, h2h.accept, who))
    return summarise("Heartbeats", parts)


def light(w, n=60):
    L = perils.office_light(D + "/office", w)
    W = {s: perils.windows(b, n) for s, (_, b) in L.items()}
    X = np.concatenate([W[s] for s in sorted(W)])
    tag = np.concatenate([np.full(len(W[s]), s) for s in sorted(W)])
    half = np.concatenate([(np.arange(len(W[s])) >= len(W[s]) // 2).astype(int) for s in sorted(W)])
    room, P, parts = (tag - 1) // 8, np.vstack([np.zeros((1, n)), gs.periodic(n)]).astype(np.uint8), []
    for r in np.unique(room):
        for h in (0, 1):
            tr, te = (room != r) & (half != h), (room == r) & (half == h)
            parts.append(greedy(np.vstack([P, np.unique(X[tr], axis=0)]), (X, np.ones_like(X, bool)), tr, te, gs.hamming(n // 10), tag))
    return summarise("Office light", parts)


def pressure(widen):
    sys.path.insert(0, "..")
    import fingerprint_attacks as fa
    import run_offline as ro
    FP = pickle.load(open(FZ, "rb"))
    E = ["exp-5_adv", "exp-3_adv"]
    W = [fa.windows_of(FP[e], "bar", 5, 4).reshape(-1, 60).astype(np.uint8) for e in E]
    X, exp = np.concatenate(W), np.repeat([0, 1], [len(w) for w in W])
    t = int(np.floor(widen * (1 - ro.THR["bar"]) * 60 + 1e-9))
    parts = []
    for e in (0, 1):
        tr = exp != e
        chunk, c = np.unique(X[tr].reshape(-1, 12), axis=0, return_counts=True)
        top = chunk[np.argsort(-c)[:12]]
        mix = np.array([[*a, *b] for a in top for b in top])
        rep = np.concatenate([np.tile(top, (1, 5))] + [np.hstack([np.tile(m[:12], k), np.tile(m[12:], 5 - k)])[None] for m in mix for k in range(1, 5)])
        parts.append(greedy(np.vstack([rep, np.unique(X[tr], axis=0)]), (X, np.ones_like(X, bool)), tr, ~tr, gs.hamming(t), exp))
    return summarise("Pressure" + (", close" if widen == 2 else ""), parts)


if __name__ == "__main__":
    J = [(gait, "32"), (gait, "128"), (heart, 9), (pressure, 1), (pressure, 2), (light, 120)]
    with ProcessPoolExecutor(4) as ex:
        d = pd.DataFrame(sum([f.result() for f in [ex.submit(f, a) for f, a in J]], []))
    if "dry" not in sys.argv:
        d.to_csv("../results/blocklist.csv", index=False)
    print(d.to_string(float_format=lambda v: f"{v:.4g}"))
