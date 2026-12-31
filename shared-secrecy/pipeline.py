"""Vectorised re-implementation of the FastZIP fingerprint pipeline.

Written from the MobiSys 2021 description and the published constants; no code is
copied from the (GPL) reference implementation. One deviation: constant clock
offsets between phones are removed once per recording (fastzip_data.load) instead
of cross-correlating every chunk pair, because a real verifier never sees both
signals.
"""
import os

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, lfilter, savgol_filter

RESULTS = os.environ.get("RESULTS", "results") + "/"      # results/ holds the authors' fingerprints, results/reimplementation/ ours
MODS = ["acc_v", "acc_h", "gyr", "bar"]
CFG = {  # fs, chunk s, step s, bits, point spacing, similarity threshold (bits), bias
    "acc_v": dict(fs=100, chunk=10, bits=24, step=43, need=17, bias=1.5e-4, alpha=.16, p=-30.4, snr=1.08, npk=11),
    "acc_h": dict(fs=100, chunk=10, bits=24, step=43, need=18, bias=1e-4, alpha=.20, p=-28., snr=1.32, npk=14),
    "gyr":   dict(fs=100, chunk=10, bits=16, step=66, need=15, bias=0., alpha=None, p=-36., snr=.82, npk=0),
    "bar":   dict(fs=10, chunk=20, bits=12, step=17, need=11, bias=0., alpha=None, p=-12., snr=1.2, npk=0),
}
CFG["fused"] = dict(bits=76, need=61)  # FastZIP's 80.2% threshold on the concatenation
GUARD = 5


def preprocess(A, G, B):
    """Whole-recording processing. A (T,n,3) m/s^2, G (T,n,3) rad/s, B (T/10,n) hPa."""
    T, n = A.shape[:2]
    X = A[:T // 500 * 500].reshape(-1, 500, n, 3).astype(float)
    g = X.mean(1, keepdims=True) / 9.80665
    X = (X / 9.80665) - g
    v = (X * g).sum(-1)
    h = np.linalg.norm(X - v[..., None] * g, axis=-1)
    rn = lambda x: gaussian_filter1d(savgol_filter(x, 3, 2, axis=0), 1.4, axis=0)
    alt = (1 - (B.astype(float) / 1013.25) ** 0.190284) * 145336.45 * 0.3048
    return dict(acc_v=rn(v.reshape(-1, n)), acc_h=rn(h.reshape(-1, n)),
                gyr=rn(G[:, :, 2].astype(float)), bar=rn(alt))


def _ewma(x, a):
    return lfilter([a], [1, -(1 - a)], x, axis=0, zi=(1 - a) * x[:1])[0]


def chunks(sig, m, starts):
    """(nchunk, chunk length, n) windows of one processed modality; starts in s."""
    c = CFG[m]
    N = c["chunk"] * c["fs"]
    i = np.asarray(starts)[:, None] * c["fs"] + np.arange(N)
    return sig[np.clip(i, 0, len(sig) - 1)]


def activity(W, m):
    """FastZIP activity test on windows W (nchunk, N, n)."""
    c = CFG[m]
    x = W - W.mean(1, keepdims=True) if m == "bar" else W
    p = 10 * np.log10((x ** 2).mean(1) + 1e-30)
    y = np.abs(x)
    ok = np.ones(p.shape, bool)
    if c["alpha"]:
        y = np.moveaxis(_ewma(np.moveaxis(y, 1, 0), c["alpha"]), 0, 1)
        for i, j in np.ndindex(p.shape):
            s = y[i, :, j]
            k = find_peaks(s, height=np.sort(s)[-9:].mean() * .25, distance=c["fs"] * .25)[0]
            ok[i, j] = len(k) >= c["npk"]
    return ok & (p > c["p"]) & (y.mean(1) / (y.std(1) + 1e-30) > c["snr"])


def bits(W, m):
    """Fingerprints (nchunk, bits, n) as 0/1."""
    c = CFG[m]
    x = W - W.mean(1, keepdims=True) if m == "bar" else W
    x = gaussian_filter1d(savgol_filter(x, 5, 3, axis=1), 1.4, axis=1)
    if c["alpha"]:
        x = np.moveaxis(_ewma(np.moveaxis(np.abs(x), 1, 0), c["alpha"]), 0, 1)
    thr = np.median(x, axis=1, keepdims=True) + c["bias"]
    k = GUARD + c["step"] * np.arange(c["bits"])
    return (x[:, k] > thr).astype(np.uint8)


def fingerprints(P, starts):
    """{mod: (bits (nchunk, b, n), active (nchunk, n))} for processed signals P."""
    out = {}
    for m in MODS:
        W = chunks(P[m], m, starts)
        out[m] = bits(W, m), activity(W, m)
    return out
