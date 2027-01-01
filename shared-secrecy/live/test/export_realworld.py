"""The RealWorld recordings on one clock per person, for test/Check.java and test/Replay.java.

Usage: python test/export_realworld.py CTX_DATA_DIR/gait OUT_DIR     (after ../schemes/fetch.py CTX_DATA_DIR gait)
Writes per person and position: int32 n, n x 3 float32 acceleration at 50 Hz, int32 m, m cuts, 4 (m - 1) bits. The cuts
and bits are those of ../schemes/bandana.py, which finds the gait cycles over the whole recording."""
import os
import sys

import numpy as np
from scipy.signal import correlate, sosfiltfilt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../schemes"))
import bandana as b

src, out = sys.argv[1:3]
sys.argv = sys.argv[:1]
os.makedirs(out, exist_ok=True)
for p in range(1, 16):
    A = b.read(src, p, "acc")
    pos = [k for k in b.POS if k in A]
    t = np.arange(max(A[k][0, 0] for k in pos) + 10000, min(A[k][-1, 0] for k in pos) - 10000, 1000 / b.FS)
    at = lambda x, u: np.stack([np.interp(u, x[:, 0], x[:, i]) for i in (1, 2, 3)], 1)
    mag = {k: sosfiltfilt(b.BAND, np.linalg.norm(at(A[k], t), axis=1)) for k in pos}
    mid, w = len(t) - 1, 500
    for k in pos:
        lag = (correlate(mag[k], mag["waist"], "full", method="fft")[mid - w:mid + w + 1].argmax() - w) * 1000 / b.FS
        a = at(A[k], t + lag).astype(np.float32)
        v = sosfiltfilt(b.BAND, b.lowpass_z(a.astype(float)[:, None])[:, 0])
        c = b.cuts(v)
        bits, _ = b.fingerprint(v, c)
        with open(f"{out}/{p:02d}_{k}.bin", "wb") as f:
            for x in (np.int32(len(a)), a, np.int32(len(c)), c.astype(np.int32), bits):
                f.write(np.asarray(x).astype(np.asarray(x).dtype.newbyteorder(">")).tobytes())
    print(p, len(t) / b.FS, pos)
