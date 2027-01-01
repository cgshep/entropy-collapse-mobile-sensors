"""Attacks on, and information carried by, FastZIP-style fingerprints.

Training material is always a different experiment (other cars, other roads) from
the one that is attacked."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

import pipeline as pl

CARS = (list(range(5)), list(range(5, 10)))
PAIRS = [(g[x], g[y]) for g in CARS for x in range(5) for y in range(5) if x != y]


def match(a, b, m):
    """Accept decision of the similarity test; a, b (..., bits)."""
    return (a == b).sum(-1) >= pl.CFG[m]["need"]


def tar(F, m):
    """Per ordered co-located pair acceptance over chunks where both phones are active."""
    b, a = F[m]
    r = []
    for i, j in PAIRS:
        ok = a[:, i] & a[:, j]
        r.append(match(b[ok][:, :, i], b[ok][:, :, j], m).mean())
    return np.array(r)


def pool(F, m):
    b, a = F[m]
    n, k, p = b.shape
    return b.transpose(0, 2, 1).reshape(-1, k)[a.reshape(-1)]


def accept_rate(cand, target, m, block=4000):
    """(len(cand),) fraction of target fingerprints each candidate opens."""
    c, t = cand.astype(np.float32) * 2 - 1, target.astype(np.float32) * 2 - 1
    k = t.shape[1]
    thr = 2 * pl.CFG[m]["need"] - k - .5
    return np.concatenate([(c[i:i + block] @ t.T > thr).mean(1) for i in range(0, len(c), block)])


def greedy_masters(train, m, K, rng, ncand=6000, ntrain=12000):
    """K fingerprints chosen to open as many training fingerprints as possible."""
    k = train.shape[1]
    T = train[rng.permutation(len(train))[:ntrain]]
    C = np.unique(np.vstack([T, rng.integers(0, 2, (ncand // 4, k), dtype=np.uint8)]), axis=0)
    if len(C) > ncand:
        w = accept_rate(C, T, m)
        C = C[np.argsort(-w)[:ncand]]
    M = (C.astype(np.float32) * 2 - 1) @ (T.astype(np.float32) * 2 - 1).T > 2 * pl.CFG[m]["need"] - k - .5
    left = np.ones(len(T), bool)
    out = []
    G = M.astype(np.float32)
    for _ in range(K):
        g = G @ left.astype(np.float32)
        i = int(g.argmax())
        if g[i] <= 0:
            break
        out.append(C[i])
        left &= ~M[i]
    return np.array(out), 1 - left.mean()


def coverage(masters, target, m):
    """Cumulative fraction of targets opened by the first k masters."""
    thr = 2 * pl.CFG[m]["need"] - target.shape[1] - .5
    t = target.astype(np.float32) * 2 - 1
    first = np.full(len(target), len(masters))
    for i in range(0, len(masters), 512):
        h = (masters[i:i + 512].astype(np.float32) * 2 - 1) @ t.T > thr
        hit = h.any(0)
        f = np.where(hit, i + h.argmax(0), len(masters))
        first = np.minimum(first, f)
    return np.array([(first < k + 1).mean() for k in range(len(masters))])


# --- information in the fingerprints -------------------------------------------------

def _design(F, side):
    """Autoregressive design: position, last 6 bits, ones so far, side bits around i."""
    n, k = F.shape
    pad = np.hstack([np.full((n, 6), 2), F]).astype(np.int16)
    X = []
    for i in range(k):
        c = [np.full((n, 1), i), pad[:, i:i + 6], F[:, :i].sum(1, keepdims=True)]
        for s in side:
            ks = s.shape[1]
            c0 = min(ks - 1, int(round(i * ks / k)))
            q = np.hstack([np.full((n, 2), 2), s, np.full((n, 2), 2)])
            c.append(q[:, c0:c0 + 5])
        X.append(np.hstack(c))
    return np.vstack(X).astype(np.float32), F.T.reshape(-1)


def code_length(train, test, seed=0, maxrows=400000):
    """Held-out code length (bits per fingerprint) of an autoregressive model.
    train/test: (F, [side arrays]). Its expectation is an upper bound on H(F|side)."""
    Xa, ya = _design(*train)
    if len(Xa) > maxrows:
        i = np.random.default_rng(seed).permutation(len(Xa))[:maxrows]
        Xa, ya = Xa[i], ya[i]
    m = HistGradientBoostingClassifier(max_iter=120, learning_rate=.1, max_leaf_nodes=31,
                                       min_samples_leaf=200, random_state=seed).fit(Xa, ya)
    Xb, yb = _design(*test)
    p = np.clip(m.predict_proba(Xb)[np.arange(len(yb)), yb], 1e-4, 1)
    return -np.log2(p).reshape(test[0].shape[1], -1).sum(0)


# --- offline attack on a multi-chunk fuzzy commitment --------------------------------

def codebook(train, m, rng, sizes=((0, 256), (2, 768)), ntrain=8000):
    """Guess list for one chunk: greedy masters at the scheme's tolerance, then at a tighter
    one, with the share of training fingerprints nearest to each guess as its prior."""
    need = pl.CFG[m]["need"]
    k = train.shape[1]
    out = []
    T = train[rng.permutation(len(train))[:ntrain]]
    C = np.unique(T, axis=0)
    D = ((k - (C.astype(np.float32) * 2 - 1) @ (T.astype(np.float32) * 2 - 1).T) / 2).round()
    for extra, K in sizes:
        M = (D <= min(k - need, max(k - need - extra, 0))).astype(np.float32)
        left = np.ones(len(T), np.float32)
        for _ in range(K):
            g = M @ left
            i = int(g.argmax())
            if g[i] < 1:
                break
            out.append(i)
            left *= 1 - M[i]
    out = list(dict.fromkeys(out))
    near = D[out].argmin(0)
    p = np.bincount(near, minlength=len(out)) + .25
    o = np.argsort(-p)
    return C[out][o], (p / p.sum())[o]


def offline_attack(blocks, total_errors, res=.02):
    """blocks: list of (guesses, prior, targets (nrun, bits)), one per chunk and sensor.
    A guess for the whole string opens the commitment if it is within `total_errors` of
    the committed string. Guesses are tried in order of decreasing prior probability.
    Returns log2 of the number of guesses needed for every run (inf: never opened).
    Costs (-log2 prior) are rounded to `res` bits, which makes the number of cheaper
    guesses a convolution of per-block histograms."""
    R = len(blocks[0][2])
    dp = np.full((R, total_errors + 1), np.inf)
    dp[:, 0] = 0
    count = np.ones(1)
    for G, p, T in blocks:
        cost = np.round(-np.log2(p) / res).astype(int)
        k = T.shape[1]
        d = ((k - (G.astype(np.float32) * 2 - 1) @ (T.astype(np.float32) * 2 - 1).T) / 2).round().astype(int)
        best = np.full((R, k + 1), np.inf)
        for e in range(k + 1):
            best[:, e] = np.where(d <= e, cost[:, None], np.inf).min(0)
        new = np.full_like(dp, np.inf)
        for e in range(min(k, total_errors) + 1):
            new[:, e:] = np.minimum(new[:, e:], dp[:, :total_errors + 1 - e] + best[:, e:e + 1])
        dp = new
        count = np.convolve(count, np.bincount(cost).astype(float))     # all terms positive
    c = dp.min(1)                                     # cheapest guess that opens each run
    rank = np.log2(np.cumsum(count).clip(1))
    ok = np.isfinite(c)
    return np.where(ok, rank[np.where(ok, c, 0).astype(int)], np.inf)


def windows_of(F, m, c, stride):
    """Runs of c consecutive non-overlapping active chunks per phone: (nrun, c, bits)."""
    b, a = F[m]
    out = []
    for j in range(b.shape[2]):
        i = np.flatnonzero(a[:, j])
        run = []
        for x in i:                       # the scheme collects active chunks until it has c
            if not run or x - run[-1] >= stride:
                run.append(x)
            if len(run) == c:
                out.append(b[run, :, j])
                run = []
    return np.array(out)


# --- fused fingerprint ----------------------------------------------------------------

def fused(F):
    """Concatenated 76-bit fingerprint and the chunks where all four sensors are active."""
    return (np.concatenate([F[m][0] for m in pl.MODS], 1), np.all([F[m][1] for m in pl.MODS], 0))


def fused_masters(train, K, rng, ntop=40, ncomb=20000, nsyn=40000):
    """Guesses for the fused scheme. Per-sensor candidates are recombined, and training
    targets are recombined across chunks, so that the greedy choice cannot fit the
    handful of chunks in which all sensors were active at once.
    train: {mod: fingerprints}."""
    parts, syn = [], []
    for m in pl.MODS:
        T = train[m]
        t = T[rng.integers(0, len(T), nsyn)]
        syn.append(t)
        C = np.unique(T[rng.permutation(len(T))[:4000]], axis=0)
        d = ((C.astype(np.float32) * 2 - 1) @ (t[:8000].astype(np.float32) * 2 - 1).T).mean(1)
        parts.append(C[np.argsort(-d)[:ntop]])
    syn = np.hstack(syn)
    C = np.hstack([p[rng.integers(0, len(p), ncomb)] for p in parts])
    w = accept_rate(C, syn[:8000], "fused")
    C = C[np.argsort(-w)[:6000]]
    M = np.vstack([(C[i:i + 1000].astype(np.float32) * 2 - 1) @ (syn.astype(np.float32) * 2 - 1).T
                   > 2 * pl.CFG["fused"]["need"] - syn.shape[1] - .5 for i in range(0, len(C), 1000)])
    left, out = np.ones(len(syn), bool), []
    G = M.astype(np.float32)
    for _ in range(K):
        i = int((G @ left.astype(np.float32)).argmax())
        out.append(C[i])
        left &= ~M[i]
    return np.array(out), 1 - left.mean()


# --- cross-sensor eavesdropper --------------------------------------------------------

def gyro_features(G, starts, m, phone):
    """What an app that may read only the gyroscope (rad/s, (T,n,3)) knows about each
    fingerprint bit of modality m: envelopes of the three rates around the sampling point."""
    c = pl.CFG[m]
    N = c["chunk"] * c["fs"]
    i = np.clip(np.asarray(starts)[:, None] * c["fs"] + np.arange(N), 0, len(G) - 1)
    W = np.abs(G[:, phone][i].astype(float))                               # chunk, N, 3
    E = np.moveaxis(pl._ewma(np.moveaxis(W, 1, 0), c["alpha"]), 0, 1)
    E = np.log(E + 1e-6)
    E = E - np.median(E, 1, keepdims=True)
    k = pl.GUARD + c["step"] * np.arange(c["bits"])
    F = [E[:, np.clip(k + d, 0, N - 1)] for d in (-20, -8, 0, 8, 20)]
    F = np.concatenate(F, -1)                                              # chunk, bits, 15
    pos = np.broadcast_to(np.arange(c["bits"])[None, :, None], F.shape[:2] + (1,))
    return np.concatenate([F, pos], -1).astype(np.float32)


def cross_sensor(tr, te, m, seed=0):
    """Train on (features, bits) of other recordings, return the predicted bits for te."""
    X, y = tr
    clf = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=31, min_samples_leaf=100,
                                         random_state=seed).fit(X.reshape(-1, X.shape[-1]), y.reshape(-1))
    return (clf.predict_proba(te.reshape(-1, te.shape[-1]))[:, 1] > .5).reshape(te.shape[:2]).astype(np.uint8)
