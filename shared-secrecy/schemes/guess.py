"""One fixed guess against sessions of a context-based scheme.

A session is the string the scheme derived from one device. The guess is picked on sessions of
other people (or another car) and is tried once per session, as an attacker who has never seen
the victim would. `accept(G, S)` returns a (guesses, sessions) boolean array."""
import os
import subprocess
import tempfile

import numpy as np
from scipy.stats import binom

NIST = os.environ.get("EA_NON_IID", "ea_non_iid")


def hamming(t):
    """Accept when at most t of the kept bits differ. Sessions are (bits, kept) pairs of arrays."""
    def f(G, S):
        X, K = S
        return (2.0 * G - 1) @ ((2.0 * X - 1) * K).T >= K.sum(1) - 2 * t
    return f


def periodic(L, lengths=(4, 8)):
    """All strings of length L that repeat a short pattern."""
    return np.array([np.resize([(v >> j) & 1 for j in range(p)], L) for p in lengths for v in range(2 ** p)], np.uint8)


def slipped(L, mapped=False):
    """0101... and 1010... of length L, as they are and with one slip by half a period at any position.

    For gait: each bit compares a cycle with the mean of the session's own cycles, so no bit position can
    have the same value in every cycle, and a plain repeat is never a session's own fingerprint."""
    n = 2 * L if mapped else L
    i = np.arange(n)
    G = np.array([(i + a + (i >= s)) % 2 for a in (0, 1) for s in range(n)], np.uint8)
    return np.unique(G[:, 1::2], axis=0) if mapped else G


def best(cand, S, folds, accept, block=2000):
    """hits (one per session, by the guess that did best on the training sessions), chosen guesses.
    folds: list of (training mask, test mask)."""
    n = len(S[0])
    hit, chosen = np.zeros(n, bool), []
    for tr, te in folds:
        if not tr.any() or not te.any():
            continue
        A = tuple(x[tr] for x in S)
        score = np.concatenate([accept(cand[i:i + block], A).mean(1) for i in range(0, len(cand), block)])
        k = int(score.argmax())
        hit[te] = accept(cand[k:k + 1], tuple(x[te] for x in S))[0]
        chosen.append(cand[k])
    return hit, chosen


def replay(S, folds, accept, k=500, seed=0):
    """mean acceptance of a random training session's own string"""
    rng, a, n = np.random.default_rng(seed), 0, 0
    for tr, te in folds:
        i = rng.permutation(np.flatnonzero(tr))[:k]
        if not len(i) or not te.any():
            continue
        A = accept(S[0][i].reshape(len(i), -1), tuple(x[te] for x in S))
        a, n = a + A.sum(), n + A.size
    return a / max(n, 1)


def by_group(group, k=5, seed=0):
    g = np.random.default_rng(seed).permutation(np.unique(group))
    return [(~np.isin(group, g[i::k]), np.isin(group, g[i::k])) for i in range(k)]


def interval(hit, group, reps=2000, seed=0):
    """95% interval of the rate, resampling whole groups."""
    u, inv = np.unique(group, return_inverse=True)
    a, n = np.bincount(inv, hit), np.bincount(inv)
    i = np.random.default_rng(seed).integers(0, len(u), (reps, len(u)))
    return np.percentile(a[i].sum(1) / n[i].sum(1), [2.5, 97.5])


def uniform_hamming(n, t):
    return float(np.exp(binom.logcdf(t, n, 0.5)))


def min_entropy(bits, limit=1_000_000):
    """NIST SP 800-90B non-IID estimate per bit (ea_non_iid)."""
    b = np.asarray(bits, np.uint8).ravel()[:limit]
    with tempfile.NamedTemporaryFile(suffix=".bin") as f:
        f.write(b.tobytes())
        f.flush()
        o = subprocess.run([NIST, f.name, "1"], capture_output=True, text=True).stdout
    return float(o.split("H_original:")[1].split()[0])
