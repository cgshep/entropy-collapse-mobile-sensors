"""Full-week shared-secrecy budgets of the PerilZIS office sensor tags.

Fetches the light, humidity, temperature and pressure files of the office scenario
(Zenodo record 2537701, ODC-BY) with HTTP range requests on the zip, so the other
sensors are never downloaded; puts every tag on a common 10 Hz grid over the span in
which all 24 tags were recording; computes hourly budgets with perilzis.room_job; and
writes results/office_rates.csv (one row per room, sensor and hour),
results/office_summary.csv (medians per sensor and period) and results/office_tests.csv
(paired tests against the time-shifted null and the adjacent room).

Usage: python run_office.py DATA_DIR [RESULTS_DIR]
"""
import glob
import io
import os
import re
import struct
import sys
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import perilzis as pz

URL = "https://zenodo.org/api/records/2537701/files/Office%20Dataset.zip/content"
UA = {"User-Agent": "research-client"}
KIND_FILES = ("luxData", "humData", "tmpData", "barData")
W = 3600          # window length (s)
L = 2048          # multitaper segment length (samples)


class _Remote(io.RawIOBase):
    """Seekable read-only view of the remote zip through range requests."""

    def __init__(self):
        r = urllib.request.urlopen(urllib.request.Request(URL, headers={**UA, "Range": "bytes=0-0"}), timeout=60)
        self.n, self.p = int(r.headers["Content-Range"].split("/")[1]), 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.p

    def seek(self, o, w=0):
        self.p = {0: o, 1: self.p + o, 2: self.n + o}[w]
        return self.p

    def readinto(self, b):
        if self.p >= self.n:
            return 0
        d = _get(self.p, min(self.p + len(b), self.n) - 1)
        b[:len(d)] = d
        self.p += len(d)
        return len(d)


def _get(a, b):
    err = None
    for k in range(8):
        try:
            r = urllib.request.urlopen(urllib.request.Request(URL, headers={**UA, "Range": f"bytes={a}-{b}"}), timeout=600)
            d = r.read()
            if len(d) == b - a + 1:
                return d
            err = f"short read {len(d)} of {b - a + 1}"
        except Exception as e:      # retried below
            err = e
        time.sleep(6 * (k + 1))
    raise RuntimeError(err)


def members(data):
    """(compressed size, header offset, name) of the slow-sensor files, cached in DATA/office_list.txt."""
    f = f"{data}/office_list.txt"
    if not os.path.exists(f):
        z = zipfile.ZipFile(io.BufferedReader(_Remote(), 1 << 20))
        with open(f, "w") as fh:
            for i in z.infolist():
                fh.write(f"{i.compress_size} {i.header_offset} {i.filename}\n")
    out = []
    for line in open(f):
        c, o, n = line.rstrip("\n").split(" ", 2)
        if n.endswith(KIND_FILES):
            out.append((int(c), int(o), n))
    return out


def fetch(item, out):
    """Download and parse one member; returns (path, rows, complete)."""
    c, o, n = item
    s, k = int(n.split("/")[0][-2:]), n.split("/")[-1][:3]
    dst = f"{out}/{k}_{s:02d}.npz"
    if os.path.exists(dst):
        return dst, len(np.load(dst)["t"]), True
    d = _get(o, o + c + 400)
    a, b = struct.unpack("<HH", d[26:30])
    dec = zlib.decompressobj(-15)
    txt = dec.decompress(d[30 + a + b:][:c])
    txt = txt[:txt.rfind(b"\n") + 1]                 # drop any incomplete last line
    x = pd.read_csv(io.BytesIO(txt), sep=" ", header=None)
    ts = pd.to_datetime(x.iloc[:, -1] if x.shape[1] == 2 else x.iloc[:, -2] + " " + x.iloc[:, -1],
                        format="ISO8601").to_numpy("datetime64[ms]").astype(np.int64) / 1e3
    np.savez(dst + ".tmp.npz", t=ts, v=x.iloc[:, 0].to_numpy(np.float32))
    os.replace(dst + ".tmp.npz", dst)
    return dst, len(ts), bool(dec.eof)


def _load(f):
    """As perilzis.load_office: drop the documented lux glitch value; also drop unparsed times."""
    k = os.path.basename(f)[:3]
    z = np.load(f)
    t, v = z["t"], z["v"]
    ok = np.isfinite(t) & (t > 1.4e9) & (t < 1.6e9)
    if k == "lux":
        ok &= v != np.float32(13.6)
    return k, int(f[-6:-4]), t[ok], v[ok]


def grid(raw, path):
    """Stream every tag onto a common 10 Hz grid in one npz (same rule as perilzis.load_office)."""
    files = sorted(f for f in glob.glob(f"{raw}/*.npz") if re.fullmatch(r"(lux|hum|tmp|bar)_\d\d\.npz", os.path.basename(f)))
    assert len(files) == 96, len(files)
    first, last = {}, {}
    for f in files:
        k, s, t, _ = _load(f)
        first[k, s], last[k, s] = t[0], t[-1]
    t0, t1 = max(first.values()), min(last.values())
    g = np.arange(t0, t1, 1 / pz.FS)
    with zipfile.ZipFile(path + ".tmp", "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for f in files:
            k, s, t, v = _load(f)
            o = np.argsort(t, kind="stable")
            with zf.open(f"{k}_{s:02d}.npy", "w", force_zip64=True) as fh:
                np.lib.format.write_array(fh, np.interp(g, t[o], v[o]).astype(np.float32), allow_pickle=False)
        with zf.open("t0.npy", "w", force_zip64=True) as fh:
            np.lib.format.write_array(fh, np.array(t0), allow_pickle=False)
    os.replace(path + ".tmp", path)
    return t0, t1


def summarise(T):
    """Working hours (Mon-Fri 08:00-19:00 local), weekend days, nights, and nights plus weekend.
    The tags log local time: weekend daylight in the rooms is centred near solar noon."""
    loc = pd.to_datetime(T.tmid, unit="s")
    T = T.assign(hour=(loc.dt.hour + loc.dt.minute / 60).round(2))
    day = (T.hour >= 8) & (T.hour < 19)
    T["period"] = np.where(day & (loc.dt.dayofweek < 5), "work", np.where(day, "weekend", "night"))

    def one(g):
        v = g["none"].dropna()
        return pd.Series(dict(windows=len(v), median=v.median(), mean=v.mean(), q25=v.quantile(.25), q75=v.quantile(.75),
                              q90=v.quantile(.9), max=v.max(), frac_nan=g["none"].isna().mean(),
                              adjacent_median=g.adjacent.median(), crossmod_median=g.crossmod.median(),
                              null_median=g.null.median()))
    S = T.groupby(["sensor", "period"]).apply(one).reset_index()
    off = T[T.period != "work"].groupby("sensor").apply(one).reset_index()
    off["period"] = "off"
    return T, pd.concat([S, off], ignore_index=True).sort_values(["sensor", "period"])


def tests(T, big=0.005):
    """Paired Wilcoxon signed-rank tests over working-hour windows: the same-room budget against
    its time-shifted null, and against the budget given a tag in the adjacent room. The fraction
    removed is taken over windows whose budget exceeds `big` bits/s, where the ratio is stable."""
    from scipy.stats import wilcoxon
    rows = []
    for s, g in T[T.period == "work"].groupby("sensor"):
        for other in ("null", "adjacent"):
            d = (g["none"] - g[other]).dropna()
            b = g[g["none"] > big]
            rows.append(dict(sensor=s, against=other, windows=len(d), median_difference=d.median(),
                             frac_budget_greater=(d > 0).mean(), wilcoxon_p=wilcoxon(d).pvalue,
                             median_fraction_removed=((b["none"] - b[other]) / b["none"]).median()))
    return pd.DataFrame(rows)


def main(data, results):
    raw = f"{data}/office_full"
    os.makedirs(raw, exist_ok=True)
    items = members(data)
    with ProcessPoolExecutor(3) as ex:
        got = list(ex.map(fetch, items, [raw] * len(items)))
    assert len(got) == 96 and all(c for _, _, c in got)
    G = f"{data}/office_full_grid.npz"
    t0, t1 = grid(raw, G)
    print(f"grid {pd.to_datetime(t0, unit='s')} to {pd.to_datetime(t1, unit='s')}, {(t1 - t0) / 3600:.1f} h", flush=True)
    jobs = [(G, k, pz.OFFICE[r], pz.OFFICE[(r + 1) % 3][:4], pz.KINDS, L, W) for k in pz.KINDS for r in range(3)]
    with ProcessPoolExecutor(3) as ex:
        J = list(ex.map(pz.room_job, jobs))
    rows = [dict(sensor=k, room=(f - 1) // 8 + 1, win=w, tmid=t0 + W * (w + .5), none=R[w], adjacent=A[w], crossmod=X[w], null=N[w])
            for k, f, R, A, X, N in J for w in range(len(R))]
    T, S = summarise(pd.DataFrame(rows))
    T.to_csv(f"{results}/office_rates.csv", index=False)
    S.to_csv(f"{results}/office_summary.csv", index=False)
    tests(T).to_csv(f"{results}/office_tests.csv", index=False)
    print(S[S.period == "work"][["sensor", "windows", "median", "adjacent_median", "null_median"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
