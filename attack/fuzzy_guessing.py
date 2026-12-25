"""
Experiment 3: offline guessing against fuzzy-commitment keys derived from
motion-sensor fingerprints (UCI-HAR, subject-disjoint train/test).

A fuzzy commitment C = (h(k), Enc_ECC(k) XOR w) opens for any w' within
Hamming distance t of w. The attacker builds a list of "master fingerprints"
from population (training-subject) windows by greedy maximum coverage and
tries them in order. We report the fraction of held-out subjects' keys opened
after k guesses and compare against the uniform-fingerprint assumption used
when such schemes are parameterised (success per guess = V(n,t) / 2^n).

Two fingerprint designs are evaluated:
  * fastzip : per-channel median threshold of the window, sampled at
              equidistant points (one bit per point), as in FastZIP.
  * multibit: 2-bit Gray-coded equiprobable quantisation of per-channel
              segment means and standard deviation (quantiser fitted on
              training subjects only).
"""

import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core  # noqa: E402

ACTIVITIES = {1: "WALKING", 2: "UPSTAIRS", 3: "DOWNSTAIRS",
              4: "SITTING", 5: "STANDING", 6: "LAYING"}
DYNAMIC = {1, 2, 3}


def fastzip_bits(X: np.ndarray, pts: int = 24) -> np.ndarray:
    """FastZIP-style quantisation on 4 channels -> 4*pts bits per window."""
    bacc = np.linalg.norm(X[:, :, 0:3], axis=2)
    bgyr = np.linalg.norm(X[:, :, 3:6], axis=2)
    chans = [bacc, bgyr, X[:, :, 6], X[:, :, 5]]  # |body acc|, |gyro|, total_acc_x, gyro_z
    idx = np.linspace(0, X.shape[1] - 1, pts).round().astype(int)
    out = []
    for c in chans:
        med = np.median(c, axis=1, keepdims=True)
        out.append((c[:, idx] > med).astype(np.uint8))
    return np.hstack(out)


def multibit_features(X: np.ndarray, n_seg: int = 4) -> np.ndarray:
    segs = np.array_split(np.arange(X.shape[1]), n_seg)
    F = [X[:, s, :].mean(axis=1) for s in segs] + [X.std(axis=1)]
    return np.concatenate(F, axis=1)


def run(ucihar_dir: str, out_dir: str, ks=(1, 10, 100, 1000, 7352)):
    Xtr, str_ = core.load_ucihar_windows(ucihar_dir, "train")
    Xte, ste = core.load_ucihar_windows(ucihar_dir, "test")
    ytr = np.loadtxt(os.path.join(ucihar_dir, "train", "y_train.txt"), dtype=int)
    yte = np.loadtxt(os.path.join(ucihar_dir, "test", "y_test.txt"), dtype=int)

    designs = {}
    designs["fastzip"] = (fastzip_bits(Xtr), fastzip_bits(Xte))
    q = core.EquiprobableQuantiser().fit(multibit_features(Xtr))
    designs["multibit"] = (q.transform(multibit_features(Xtr)),
                           q.transform(multibit_features(Xte)))

    rows, curves = [], {}
    for name, (Btr, Bte) in designs.items():
        n = Btr.shape[1]
        D_tr = core.hamming_matrix(Btr, Btr)
        D_te = core.hamming_matrix(Bte, Btr)
        for sim in (0.95, 0.90, 0.85, 0.80):
            t = int(math.floor((1 - sim) * n))
            order = core.greedy_cover(D_tr <= t, max(ks))
            acc_te = D_te <= t
            sc, first = core.success_curve(acc_te, order, ks)
            log2_uniform_per_guess = core.log2_ball(n, t) - n
            dyn = np.isin(yte, list(DYNAMIC))
            row = dict(design=name, n_bits=n, similarity=sim, t=t,
                       nominal_bits=round(-log2_uniform_per_guess, 1))
            for k in ks:
                row[f"succ_k{k}"] = sc[k]
                row[f"succ_dyn_k{k}"] = float(np.mean(first[dyn] <= k))
                row[f"succ_static_k{k}"] = float(np.mean(first[~dyn] <= k))
                row[f"uniform_k{k}"] = min(1.0, k * 2.0 ** log2_uniform_per_guess)
            # exact-match dictionary rate (t = 0 reference)
            rows.append(row)
            curves[f"{name}_{sim}"] = dict(
                n=n, t=t, first=np.where(np.isinf(first), -1, first).astype(int).tolist(),
                activity=yte.tolist())
    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "e3_fuzzy_guessing_ucihar.csv"), index=False)
    with open(os.path.join(out_dir, "e3_first_success.json"), "w") as f:
        json.dump(curves, f)
    return df


if __name__ == "__main__":
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print(run(os.path.join(repo, "datasets", "ucihar"),
              os.path.join(repo, "attack", "results")).to_string())
