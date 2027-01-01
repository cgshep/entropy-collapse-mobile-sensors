"""Fingerprints released with "Perils of Zero-Interaction Security" (Fomichev et al., IMWUT 2019;
Zenodo 2537705): 12 sensors in two cars. Schuermann and Sigg's audio fingerprints (496 bits) and the
noise-level and light fingerprints of Miettinen et al. (CCS 2014)."""
import glob
import gzip
import json
import re

import numpy as np


def _bits(x):
    return "".join(v for _, v in sorted(x.items())) if isinstance(x, dict) else x


def _num(f):
    return int(re.findall(r"Sensor-(\d+)", f)[-1])


def noise(d, T):
    """{sensor: bit series}, {(a, b): (series, series)} for the pairs of sensors in one car"""
    own, pairs = {}, {}
    for f in sorted(glob.glob(f"{d}/Sensor-*/audio/noiseFingerprint/{T}/Sensor-*.json.gz")):
        a, b = int(re.findall(r"Sensor-(\d+)/", f)[0]), _num(f)
        for v in json.load(gzip.open(f))["results"].values():
            x, y = (np.frombuffer(_bits(v[f"fingerprint_noise_lev{i}"]).encode(), np.uint8) - 48 for i in (1, 2))
            own.setdefault(a, x)
            own.setdefault(b, y)
            if (a < 7) == (b < 7) and a < b:
                pairs[a, b] = x, y
    return own, pairs


def light(d, T, n=128):
    """{sensor: bit series}; the release stores the 128-bit window that starts at each snapshot"""
    out = {}
    for f in sorted(glob.glob(f"{d}/Sensor-*/lux/lux_miettinen/{T}/*/*/fp_len-{n}/result.json.gz")):
        v = list(json.load(gzip.open(f))["results"].values())[::n]
        out[int(re.findall(r"Sensor-(\d+)/", f)[0])] = np.frombuffer("".join(str(x).zfill(n) for x in v).encode(), np.uint8) - 48
    return out


def windows(series, n):
    m = len(series) // n
    return series[:m * n].reshape(m, n)


def office_light(d, w=120, rel=0.1, abs_=10.0):
    """Miettinen's fingerprint of a week of office light: {tag: (start hour of each bit, bits)}.

    d holds lux10_NN.npz, the mean of each 10 s of tag NN (Zenodo 2537701). A bit is 1 if the mean of a
    w-second snapshot differs from the previous one by more than `rel` of it and more than `abs_` lux."""
    out = {}
    for f in sorted(glob.glob(f"{d}/lux10_*.npz")):
        z = np.load(f)
        k0, k1 = z["k"][0], z["k"][-1]
        v = np.interp(np.arange(k0, k1 + 1), z["k"], z["v"])
        m = w // 10
        n = len(v) // m
        s = v[:n * m].reshape(n, m).mean(1)
        b = (np.abs(np.diff(s)) > abs_) & (np.abs(np.diff(s)) > rel * np.maximum(s[:-1], 1e-6))
        out[int(f[-6:-4])] = (k0 * 10 + w * np.arange(1, n)) / 3600.0, b.astype(np.uint8)
    return out
