"""
Core routines for the "master context" attacks on sensor-based security.

Two families of schemes are attacked, both using only public data:

1. Co-presence / proximity verification (ZIA, NFC relay detection): a verifier
   accepts if the context reported by the prover is "close enough" to its own.
   An attacker that controls the prover's reported readings (malicious prover,
   or the attacker's own device in a pairing protocol) submits *master contexts*:
   a small set of recorded traces chosen to be accepted against as many
   verifier contexts as possible.

2. Fuzzy-commitment key derivation (ZIP): a key is committed with a quantised
   sensor fingerprint w; anyone holding w' with HD(w, w') <= t decodes it.
   An offline attacker enumerates *master fingerprints* drawn from population
   data, ordered greedily by how many population fingerprints each covers.

In both cases, the guess list is learned on training folds (disjoint sessions or
disjoint subjects) and evaluated on held-out targets.
"""

from __future__ import annotations

import glob
import math
import os
import re

import numpy as np
import pandas as pd

RELAY_SENSORS = ["Accelerometer", "Gravity", "Gyroscope", "LinearAcceleration",
                 "Light", "MagneticField", "RotationVector"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _clean_trace(x: np.ndarray, sensor: str) -> np.ndarray:
    """Return the valid samples of a 50-sample, 10 ms-resolution trace.

    The dataset pads traces with trailing zeros. For Light, 0 lux is a legal
    reading, so only the trailing run of zeros is dropped; for the other
    (vector-magnitude) sensors an exact 0.0 marks a missing sample.
    """
    x = np.asarray(x, dtype=float)
    if sensor == "Light":
        nz = np.flatnonzero(x != 0)
        return x[: nz[-1] + 1] if len(nz) else x[:1]
    v = x[x != 0]
    return v if len(v) else np.array([np.nan])


def load_relay(relay_dir: str) -> dict:
    """Load the Gurulian et al. relay dataset.

    Returns {sensor: DataFrame indexed by shared_id with columns A, Bg, Br},
    where A is the reference device, Bg the co-located (genuine) device and
    Br the remote (relayed) device. Each cell is a 1-D array of valid samples.
    """
    out = {}
    for f in sorted(glob.glob(os.path.join(relay_dir, "*.csv"))):
        sensor = re.findall(r"([A-Za-z]+)\.csv$", f)[0]
        df = pd.read_csv(f)
        cols = [c for c in df.columns if c.endswith("ms")]
        rows = {}
        for sid, g in df.groupby("shared_id", sort=False):
            if len(g) != 4:
                continue
            gen = g[g.genuine_transaction == 1]
            rel = g[g.genuine_transaction == 0]
            if len(gen) != 2 or len(rel) != 2:
                continue
            a = gen.iloc[0][cols].values
            rows[sid] = dict(A=_clean_trace(a, sensor),
                             Bg=_clean_trace(gen.iloc[1][cols].values, sensor),
                             Br=_clean_trace(rel.iloc[1][cols].values, sensor))
        out[sensor] = pd.DataFrame.from_dict(rows, orient="index")
    return out


def load_ucihar_windows(ucihar_dir: str, split: str):
    """Load UCI-HAR raw inertial windows (n, 128, 9) plus subject ids."""
    sig = ["body_acc", "body_gyro", "total_acc"]
    chans = []
    for s in sig:
        for ax in "xyz":
            p = os.path.join(ucihar_dir, split, "Inertial Signals",
                             f"{s}_{ax}_{split}.txt")
            chans.append(np.loadtxt(p))
    X = np.stack(chans, axis=-1)
    subj = np.loadtxt(os.path.join(ucihar_dir, split, f"subject_{split}.txt"),
                      dtype=int)
    return X, subj


# ---------------------------------------------------------------------------
# Features, quantisation and bit operations
# ---------------------------------------------------------------------------

def trace_stats(x: np.ndarray, n_seg: int = 4) -> np.ndarray:
    """[mean, std, seg_1 mean, ..., seg_n mean] of a variable-length trace."""
    x = np.asarray(x, dtype=float)
    segs = np.array_split(x, n_seg) if len(x) >= n_seg else [x] * n_seg
    return np.array([np.nanmean(x), np.nanstd(x)] +
                    [np.nanmean(s) if len(s) else np.nanmean(x) for s in segs])


GRAY2 = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=np.uint8)


class EquiprobableQuantiser:
    """Per-feature equiprobable quantiser with 2-bit Gray coding.

    Bin edges are fitted on training data only; this mirrors the
    "multi-bit adaptive quantisation" used by many sensor key-generation
    schemes, which is designed to make each symbol uniform in isolation.
    """

    def __init__(self, levels: int = 4):
        assert levels == 4, "Gray table is defined for 4 levels"
        self.levels = levels

    def fit(self, F: np.ndarray):
        qs = np.linspace(0, 1, self.levels + 1)[1:-1]
        self.edges_ = np.nanquantile(F, qs, axis=0).T  # (d, levels-1)
        return self

    def symbols(self, F: np.ndarray) -> np.ndarray:
        S = np.zeros(F.shape, dtype=np.int64)
        for j in range(F.shape[1]):
            S[:, j] = np.searchsorted(self.edges_[j], F[:, j], side="right")
        return S

    def transform(self, F: np.ndarray) -> np.ndarray:
        S = self.symbols(F)
        return GRAY2[S].reshape(len(F), -1)


_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)


def hamming_matrix(X: np.ndarray, Y: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Pairwise Hamming distances between bit-matrices X (n,b) and Y (m,b)."""
    Xp = np.packbits(X.astype(np.uint8), axis=1)
    Yp = np.packbits(Y.astype(np.uint8), axis=1)
    D = np.empty((len(Xp), len(Yp)), dtype=np.uint16)
    for i in range(0, len(Xp), chunk):
        x = Xp[i:i + chunk, None, :] ^ Yp[None, :, :]
        D[i:i + chunk] = _POP8[x].sum(axis=2)
    return D


def log2_ball(n: int, t: int) -> float:
    """log2 of the Hamming-ball volume V(n, t)."""
    return math.log2(sum(math.comb(n, i) for i in range(t + 1)))


# ---------------------------------------------------------------------------
# Greedy master-context selection
# ---------------------------------------------------------------------------

def greedy_cover(acc: np.ndarray, k_max: int) -> list:
    """Greedy maximum coverage.

    acc[i, j] is True when candidate guess j is accepted for (training)
    target i. Returns up to k_max candidate indices; each successive index
    covers the most training targets not already covered. Once every
    training target is covered, the remaining guesses are filled by
    raw coverage so that the list keeps growing.
    """
    acc = np.asarray(acc, dtype=bool)
    counts = acc.sum(axis=0).astype(np.int64)
    raw = counts.copy()
    covered = np.zeros(acc.shape[0], dtype=bool)
    chosen, used = [], np.zeros(acc.shape[1], dtype=bool)
    for _ in range(min(k_max, acc.shape[1])):
        if counts.max() <= 0:
            masked = np.where(used, -1, raw)
            j = int(masked.argmax())
        else:
            j = int(np.where(used, -1, counts).argmax())
        chosen.append(j)
        used[j] = True
        new = acc[:, j] & ~covered
        if new.any():
            counts -= acc[new].sum(axis=0)
            covered |= new
    return chosen


def greedy_cover_synthetic(B: np.ndarray, t: int, k_max: int,
                           max_flips: int = 64) -> np.ndarray:
    """Greedy coverage with *synthetic* master fingerprints.

    At each step the best remaining training fingerprint seeds a candidate,
    which is then improved by steepest-ascent bit flips that maximise the
    number of not-yet-covered training fingerprints within radius t.
    Candidates need not be fingerprints anyone has produced, mirroring
    synthetic "master print" attacks on fingerprint matchers.
    Returns a (k, n) uint8 array of guesses in order.
    """
    B = np.asarray(B, dtype=np.int8)
    N, n = B.shape
    D = hamming_matrix(B, B).astype(np.int32)
    acc = D <= t
    counts = acc.sum(axis=0).astype(np.int64)
    uncovered = np.ones(N, dtype=bool)
    guesses = []
    for _ in range(k_max):
        if not uncovered.any():
            break
        j = int(counts.argmax())
        c = B[j].copy()
        U = B[uncovered]
        d = np.abs(U - c[None, :]).sum(axis=1)
        for _ in range(max_flips):
            differ = U != c[None, :]
            gain = ((d == t + 1)[:, None] & differ).sum(0) - \
                   ((d == t)[:, None] & ~differ).sum(0)
            b = int(gain.argmax())
            if gain[b] <= 0:
                break
            d = d + np.where(differ[:, b], -1, 1)
            c[b] ^= 1
        guesses.append(c.astype(np.uint8))
        dc = np.abs(B - c[None, :]).sum(axis=1)
        new = (dc <= t) & uncovered
        if new.any():
            counts -= acc[new].sum(axis=0)
            uncovered &= ~new
        else:
            counts[j] = -1  # avoid re-seeding from an exhausted point
    return np.array(guesses, dtype=np.uint8)


def success_curve(acc_test: np.ndarray, order: list, ks) -> dict:
    """Fraction of test targets accepted by at least one of the first k guesses."""
    acc_test = np.asarray(acc_test, dtype=bool)
    hit = np.zeros(acc_test.shape[0], dtype=bool)
    first = np.full(acc_test.shape[0], np.inf)
    for r, j in enumerate(order, start=1):
        newly = acc_test[:, j] & ~hit
        first[newly] = r
        hit |= newly
    return {k: float(np.mean(first <= k)) for k in ks}, first


def eer_threshold(dist_gen: np.ndarray, dist_imp: np.ndarray):
    """Distance threshold at which FRR (genuine > tau) ~= FAR (impostor <= tau)."""
    cand = np.unique(np.concatenate([dist_gen, dist_imp]))
    best, tau = 2.0, cand[0]
    for c in cand:
        frr = np.mean(dist_gen > c)
        far = np.mean(dist_imp <= c)
        if abs(frr - far) < best:
            best, tau = abs(frr - far), c
    return tau
