"""Convert the public FastZIP (Zenodo 4906396) and PerilZIS car (Zenodo 2537699)
recordings into compact arrays. Usage: prep.convert(raw_dir, out_dir)."""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

EXPS = ["exp-3/adv", "exp-5/adv", "exp-4/aligned", "exp-3/non-adv", "exp-5/non-adv"]


def _rd(f, cols):
    d = pd.read_csv(f, sep=" ", usecols=cols + ["TS"],
                    dtype={c: np.float32 for c in cols})
    return d[cols].to_numpy(np.float32), d.TS.iloc[0], d.TS.iloc[-1]


def _one(a):
    raw, out, e, s = a
    dst = f"{out}/{e.replace('/', '_')}_{s:02d}.npz"
    if os.path.exists(dst):
        return dst
    p = f"{raw}/{e}/Sensor-{s:02d}/sensors/"
    A, a0, a1 = _rd(p + "accData.txt.gz", ["X", "Y", "Z"])
    G, g0, g1 = _rd(p + "gyrWData.txt.gz", ["X", "Y", "Z"])
    B, b0, b1 = _rd(p + "barData.txt.gz", ["V1"])
    np.savez(dst, acc=A, gyr=G, bar=B[:, 0],
             ts=np.array([a0, a1, g0, g1, b0, b1]))
    return dst, A.shape, G.shape, B.shape, a0, a1, g0, b0


def convert(raw, out, exps=EXPS):
    os.makedirs(out, exist_ok=True)
    jobs = [(raw, out, e, s) for e in exps for s in range(1, 11)]
    with ProcessPoolExecutor(4) as ex:
        return list(ex.map(_one, jobs))


def convert_perilzis_car(raw, out, fs=10.0):
    """Resample the 12 SensorTags to a common 10 Hz grid by linear interpolation."""
    ser = {}
    for s in range(1, 13):
        for k in ["acc", "bar", "gyr", "hum", "lux", "mag", "tmp"]:
            d = pd.read_csv(f"{raw}/Sensor-{s:02d}/sensors/{k}Data", sep=" ", header=None)
            t = pd.to_datetime(d.iloc[:, -1], format="ISO8601").to_numpy("datetime64[ms]").astype(np.int64) / 1e3
            ser[s, k] = (t, d.iloc[:, :-1].to_numpy(float))
    t0 = max(v[0][0] for v in ser.values())
    t1 = min(v[0][-1] for v in ser.values())
    g = np.arange(t0, t1, 1 / fs)
    res = {"t": g}
    for (s, k), (t, v) in ser.items():
        o = np.argsort(t, kind="stable")
        res[f"{k}_{s:02d}"] = np.stack([np.interp(g, t[o], v[o, j]) for j in range(v.shape[1])], 1).astype(np.float32)
    np.savez(f"{out}/perilzis_car.npz", **res)
    return len(g), pd.to_datetime(t0, unit="s"), pd.to_datetime(t1, unit="s")
