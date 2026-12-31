"""BANDANA gait fingerprints (Schuermann et al., PerCom 2017; 32-bit version, PMC 2018) from the
RealWorld recordings (Sztyler and Stuckenschmidt, 2016): 15 people walking, phones at 7 positions.

The paper finds the vertical axis with Madgwick's filter. On these recordings the gyroscope lowers
the similarity between body positions, so the default takes gravity as the acceleration below 0.3 Hz;
pass "madgwick" as a third argument for the paper's filter.

"map" and "normalise" apply the two repairs that Bruesch et al. (TMC 2020, Section 6.3) propose
against the frequent patterns 0101 and 1010: map each pair of bits to its second bit, or scale the
mean and the current cycle to unit variance before they are compared.

Usage: python bandana.py DIR_WITH_probandN_{acc,gyr}_walking_csv.zip OUT.pkl [madgwick] [map|normalise]"""
import io
import pickle
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
from scipy.signal import butter, cheby2, correlate, sosfiltfilt

POS = ["chest", "forearm", "head", "shin", "thigh", "upperarm", "waist"]
FS, RHO, B = 50, 40, 4                     # sampling rate, samples and bits per gait cycle
CYCLES = {"128": 48, "32": 12}             # M = 192 and 48 bits before the least reliable are dropped
BAND = cheby2(4, 40, [0.5, 12], "band", fs=FS, output="sos")
if "map" in sys.argv[3:]:
    CYCLES = {k: 2 * v for k, v in CYCLES.items()}
GRAVITY = butter(2, 0.3, "low", fs=FS, output="sos")


def read(d, p, kind):
    out = {}
    z = zipfile.ZipFile(f"{d}/proband{p}_{kind}_walking_csv.zip")
    files = [(z, n) for n in z.namelist()]
    for q, n in list(files):
        if n.endswith(".zip"):
            y = zipfile.ZipFile(io.BytesIO(q.read(n)))
            files += [(y, m) for m in y.namelist()]
    for q, n in files:
        if n.endswith(".csv"):
            a = np.loadtxt(io.BytesIO(q.read(n)), delimiter=",", skiprows=1, usecols=(1, 2, 3, 4))
            k = next(x for x in POS if x in n.lower())
            if k not in out or len(a) > len(out[k]):
                out[k] = a
    return out


def madgwick_z(acc, gyr, beta=0.1):
    """Vertical acceleration of several devices at once; acc, gyr are (time, device, 3)."""
    n, m, _ = acc.shape
    a0 = acc[:FS].mean(0)
    a0 /= np.linalg.norm(a0, axis=1, keepdims=True)
    q = np.stack([1 + a0[:, 2], a0[:, 1], -a0[:, 0], 0 * a0[:, 0]], 1)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
    z = np.empty((n, m))
    for i in range(n):
        w, x, y, v = q.T
        ax, ay, az = (acc[i] / np.maximum(np.linalg.norm(acc[i], axis=1, keepdims=True), 1e-9)).T
        f1, f2, f3 = 2 * (x * v - w * y) - ax, 2 * (w * x + y * v) - ay, 2 * (0.5 - x * x - y * y) - az
        s = np.stack([-2 * y * f1 + 2 * x * f2, 2 * v * f1 + 2 * w * f2 - 4 * x * f3,
                      -2 * w * f1 + 2 * v * f2 - 4 * y * f3, 2 * x * f1 + 2 * y * f2], 1)
        s /= np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-9)
        gx, gy, gz = gyr[i].T
        dq = 0.5 * np.stack([-x * gx - y * gy - v * gz, w * gx + y * gz - v * gy,
                             w * gy - x * gz + v * gx, w * gz + x * gy - y * gx], 1)
        q = q + (dq - beta * s) / FS
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        w, x, y, v = q.T
        z[i] = 2 * (x * v - w * y) * acc[i, :, 0] + 2 * (w * x + y * v) * acc[i, :, 1] + (1 - 2 * (x * x + y * y)) * acc[i, :, 2]
    return z


def lowpass_z(acc, gyr=None):
    g = sosfiltfilt(GRAVITY, acc, axis=0)
    return (acc * g).sum(2) / np.linalg.norm(g, axis=2)


def cuts(v):
    """Minima one gait cycle apart; the cycle length comes from the autocorrelation."""
    w = v[:FS * 60]
    ac = np.correlate(w, w, "full")[len(w) - 1:]
    lo, hi = int(0.8 * FS), int(1.5 * FS)
    L = lo + ac[lo:hi].argmax()
    c = [int(v[:L].argmin())]
    while c[-1] + int(1.25 * L) < len(v):
        s, e = c[-1] + int(0.8 * L), c[-1] + int(1.2 * L) + 1
        c.append(s + int(v[s:e].argmin()))
    return np.array(c)


def fingerprint(v, c):
    """bits and reliabilities of the gait cycles between consecutive cuts"""
    x = np.arange(len(v))
    z = np.stack([np.interp(np.linspace(a, b, RHO, endpoint=False), x, v) for a, b in zip(c[:-1], c[1:])])
    m = z.mean(0)
    if "normalise" in sys.argv[3:]:
        m, z = (m - m.mean()) / m.std(), (z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True)
    d = (m[None] - z).reshape(len(z), B, RHO // B).sum(2).ravel()
    if "map" in sys.argv[3:]:
        d = d[1::2]
    return (d > 0).astype(np.uint8), np.abs(d)


def person(a):
    d, p, vertical = a
    A, G = read(d, p, "acc"), read(d, p, "gyr")
    pos = [k for k in POS if k in A and k in G]
    t = np.arange(max(x[k][0, 0] for x in (A, G) for k in pos) + 10000, min(x[k][-1, 0] for x in (A, G) for k in pos) - 10000, 1000 / FS)
    at = lambda x, u: np.stack([np.interp(u, x[:, 0], x[:, i]) for i in (1, 2, 3)], 1)
    mag = {k: sosfiltfilt(BAND, np.linalg.norm(at(A[k], t), axis=1)) for k in pos}
    ref, mid, w = mag["waist"], len(t) - 1, 500
    lag = {k: (correlate(mag[k], ref, "full", method="fft")[mid - w:mid + w + 1].argmax() - w) * 1000 / FS for k in pos}
    acc, gyr = (np.stack([at(x[k], t + lag[k]) for k in pos], 1) for x in (A, G))    # clocks differ by a constant
    z = sosfiltfilt(BAND, vertical(acc, gyr), axis=0)[5 * FS:]
    c0, out = cuts(z[:, pos.index("waist")]), {}
    for j, k in enumerate(pos):
        own = cuts(z[:, j])
        for n, q in CYCLES.items():
            for s in range(0, len(c0) - q, q):
                out.setdefault((n, "shared"), {})[k, s // q] = fingerprint(z[:, j], c0[s:s + q + 1])
            for s in range(0, len(own) - q, q):
                out.setdefault((n, "own"), {})[k, s // q] = fingerprint(z[:, j], own[s:s + q + 1])
    return p, out, lag


if __name__ == "__main__":
    vert = madgwick_z if "madgwick" in sys.argv[3:] else lowpass_z
    with Pool(4) as P:
        R = P.map(person, [(sys.argv[1], p, vert) for p in range(1, 16)], chunksize=1)
    pickle.dump({p: o for p, o, _ in R}, open(sys.argv[2], "wb"))
    print("largest clock offset (s)", max(abs(v) for _, _, g in R for v in g.values()) / 1000)
