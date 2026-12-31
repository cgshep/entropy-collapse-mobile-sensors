"""Download only the parts of the public datasets that the experiments read (about 200 MB of 10+ GB).

Usage: python fetch.py CTX_DATA_DIR [gait] [heart] [cars] [office]      everything if no name follows
Then:  python bandana.py CTX_DATA_DIR/gait CTX_DATA_DIR/gait/fp.pkl
       (fp_madgwick.pkl, fp_map.pkl, fp_normalise.pkl likewise, with madgwick, map or normalise as a third argument)

gait    RealWorld (HAR), University of Mannheim: acceleration and angular velocity while walking
heart   PhysioNet: MIT-BIH arrhythmia (mitdb) and Fantasia, beat annotations, and
        the signals of the first 24 MIT-BIH recordings for the comparison of two leads
cars    "Perils of Zero-Interaction Security", processed car data (Zenodo 2537705, ODC-BY)
office  the same study, raw office data (Zenodo 2537701, ODC-BY): light only, as 10 s means"""
import gzip
import io
import json
import pickle
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

GAIT = "http://wifo5-14.informatik.uni-mannheim.de/sensor/dataset/realworld2016/realworld2016_dataset.zip"
CARS = "https://zenodo.org/api/records/2537705/files/Processed%20Car%20data.zip/content"
OFFICE = "https://zenodo.org/api/records/2537701/files/Office%20Dataset.zip/content"
HEART = "https://physionet.org/files/{}/1.0.0/{}"


def get(url, span=None):
    head = {"User-Agent": "research-client", **({"Range": "bytes=%d-%d" % span} if span else {})}
    for k in range(6):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=90)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503) or k == 5:
                raise
        except (urllib.error.URLError, TimeoutError):
            if k == 5:
                raise
        time.sleep(10 * (k + 1))


class Remote(io.RawIOBase):
    """A remote file that zipfile can seek in, through range requests"""
    def __init__(self, url):
        self.url, self.at = url, 0
        self.size = int(get(url, (0, 0)).headers["Content-Range"].split("/")[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, o, whence=0):
        self.at = {0: 0, 1: self.at, 2: self.size}[whence] + o
        return self.at

    def readinto(self, b):
        end = min(self.at + len(b), self.size) - 1
        if end < self.at:
            return 0
        d = get(self.url, (self.at, end)).read()
        b[:len(d)] = d
        self.at += len(d)
        return len(d)


def remote_zip(url, buffer=1 << 21):
    return zipfile.ZipFile(io.BufferedReader(Remote(url), buffer))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def gait(d):
    z = remote_zip(GAIT)
    for n in z.namelist():
        out = d / "gait" / Path(n.replace("/data/", "_")).name
        if n.endswith(("acc_walking_csv.zip", "gyr_walking_csv.zip")) and not out.exists():
            save(out, z.read(n))


def heart(d):
    for db, sub, ext in (("mitdb", "mitdb/", ("atr", "hea")), ("fantasia", "", ("ecg", "hea"))):
        names = get(HEART.format(db, "RECORDS")).read().decode().split()
        for j, r in enumerate(names):
            for e in ext + (("dat",) if db == "mitdb" and j < 24 else ()):
                out = d / "heart" / f"{sub}{r}.{e}"
                if not out.exists():
                    save(out, get(HEART.format(db, f"{r}.{e}")).read())


def cars(d):
    z = remote_zip(CARS)
    files = sorted(z.infolist(), key=lambda i: i.header_offset)
    for i in files:                                                   # noise-level and light fingerprints
        n = i.filename
        if n.endswith(".gz") and ("noiseFingerprint" in n or "lux_miettinen" in n) and ".." not in n and not n.startswith("/"):
            if not (d / "perils/miet" / n).exists():
                save(d / "perils/miet" / n, z.read(i))
    for T in ("10sec", "30sec"):                                      # sound: each sensor's bits, and every pair's similarity
        own, pairs = {}, {}
        for i in files:
            if f"/audio/audioFingerprint/{T}/Sensor-" not in i.filename:
                continue
            a, b = int(i.filename.split("/")[0][-2:]), int(i.filename[-10:-8])
            if a >= b or (T == "30sec" and (a < 7) != (b < 7)):
                continue
            r = json.loads(gzip.decompress(z.read(i)))["results"]
            pairs[a, b] = {k: v["fingerprints_similarity_percent"] for k, v in r.items()}
            if a % 2 and b == a + 1:
                for j, s in enumerate((a, b), 1):
                    bits = [list(map(int, v[f"fingerprint_chunk{j}"])) if isinstance(v, dict) and v.get(f"fingerprint_chunk{j}") else [2] * 496 for v in r.values()]
                    own[s] = list(r), np.array(bits, np.uint8)
        save(d / f"perils/audio_{T}.pkl", pickle.dumps(own))
        save(d / f"perils/pairs_{T}.pkl", pickle.dumps(pairs))


def office(d, sensors=range(1, 25)):
    for s in sensors:
        out = d / f"office/lux10_{s:02d}.npz"
        if out.exists():
            continue
        b = remote_zip(OFFICE, 1 << 23).read(f"Sensor-{s:02d}/sensors/luxData")
        x = pd.read_csv(io.BytesIO(b), sep=" ", header=None, dtype={0: np.float32, 1: "S26"})
        t = x[1].to_numpy("S26").astype("datetime64[ms]").astype("int64") / 1e3
        v = x[0].to_numpy(float)
        ok = np.abs(v - 13.6) > 1e-6                                  # 13.6 marks a failed reading
        g = pd.Series(v[ok]).groupby((t[ok] // 10).astype("int64")).mean()
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, k=g.index.to_numpy(), v=g.to_numpy(np.float32))


if __name__ == "__main__":
    for f in (gait, heart, cars, office):
        if len(sys.argv) < 3 or f.__name__ in sys.argv[2:]:
            f(Path(sys.argv[1]))
