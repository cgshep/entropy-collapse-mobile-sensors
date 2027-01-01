"""Results of the live test from the zip files that the app saves.

Usage: python analyse.py RECORDING.zip [...]      folders and unpacked recordings work too; writes live_sessions.csv
It reports how often the fixed guess and the other phone were accepted, checks every decision of the phones against the
acceptance rule, and recomputes the gait bits from the raw acceleration with ../schemes/bandana.py."""
import io
import json
import os
import sys
import zipfile
import zlib

import numpy as np
import pandas as pd
from scipy.signal import sosfiltfilt
from scipy.stats import beta, binom

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "../schemes"))
paths, sys.argv = sys.argv[1:], sys.argv[:1]
import bandana

RULE = {"GAIT": (32, 8), "LIGHT_120S": (60, 6), "LIGHT_5S": (60, 6)}
S = 1_000_000_000


def recordings(paths):
    """name, {file name: bytes}"""
    for p in paths:
        if zipfile.is_zipfile(p):
            z = zipfile.ZipFile(p)
            dirs = {os.path.dirname(n) for n in z.namelist() if n.endswith("events.jsonl")}
            for d in sorted(dirs):
                yield d, {os.path.basename(n): z.read(n) for n in z.namelist() if os.path.dirname(n) == d}
        else:
            for d, _, files in sorted(os.walk(p)):
                if "events.jsonl" in files:
                    yield os.path.basename(d), {f: open(os.path.join(d, f), "rb").read() for f in files}
                for f in files:
                    if f.endswith(".zip"):
                        yield from recordings([os.path.join(d, f)])


def table(files, name):
    """a sensor's rows; a recording that was cut short is read as far as it goes"""
    b = files.get(name + ".csv.gz")
    if b is None:
        return None
    out = zlib.decompressobj(31).decompress(b)                     # no error if the end is missing
    out = out[:out.rfind(b"\n") + 1]
    return pd.read_csv(io.BytesIO(out), header=None).to_numpy() if out else None


def bits(s):
    return np.frombuffer(s.encode(), np.uint8) - 48


def recompute(acc, times):
    """the phone's gait fingerprint, from its raw acceleration"""
    t = acc[:, 0].astype(np.int64)
    step, start = S // bandana.FS, times[0] - 5 * S + S // bandana.FS
    g = start + step * np.arange((times[-1] + 5 * S - 2 * step - start) // step)
    i, j = np.searchsorted(t, [g[0] - S, g[-1] + S])
    t, a = t[i:j], acc[i:j, 1:]
    if len(t) < 100 or t[0] > g[0] or t[-1] < g[-1]:
        return None
    if np.median(np.diff(t)) < 0.75 * step:
        a = np.vstack([a[:1], (a[:-2] + 2 * a[1:-1] + a[2:]) / 4, a[-1:]])
    x = np.stack([np.interp(g - start, t - start, a[:, k]) for k in range(3)], 1)
    v = sosfiltfilt(bandana.BAND, bandana.lowpass_z(x[:, None])[:, 0])
    return bandana.fingerprint(v, (np.array(times) - start) / step)[0]


def interval(hit, block):
    """95%: a bootstrap over blocks of neighbouring sessions if there are ten or more, else Clopper-Pearson"""
    hit, (_, inv) = np.asarray(hit, float), np.unique(block, return_inverse=True)
    n, k = np.bincount(inv), np.bincount(inv, hit)
    if len(n) >= 10 and 0 < k.sum() < n.sum():
        i = np.random.default_rng(0).integers(0, len(n), (4000, len(n)))
        return (*np.percentile(k[i].sum(1) / n[i].sum(1), [2.5, 97.5]), f"{len(n)} blocks")
    k, n = int(k.sum()), int(n.sum())
    return (beta.ppf(0.025, k, n - k + 1) if k else 0.0, beta.ppf(0.975, k + 1, n - k) if k < n else 1.0, "exact")


def noise(level, w=120, n=60):
    """exploratory: Miettinen's fingerprint of the noise level, with a relative threshold of 10% only"""
    k = ((level[:, 0] - level[0, 0]) // (w * S)).astype(int)
    m = pd.Series(level[:, 1]).groupby(k).mean().reindex(range(k[-1])).to_numpy()       # the last snapshot is incomplete
    b = np.abs(np.diff(m)) > 0.1 * m[:-1]
    return [b[i:i + n] for i in range(0, len(b) - n + 1, n) if np.isfinite(m[i:i + n + 1]).all()]


rows, answers, attackers, redo = [], {}, {}, [0, 0, 0]
loud = {}
for name, files in recordings(paths):
    E = []
    for line in files["events.jsonl"].decode("utf-8", "replace").splitlines():
        try:
            E.append(json.loads(line))
        except ValueError:
            print(f"{name}: unreadable line skipped")
    head = E[0]
    at = lambda t: pd.Timestamp(head["wall_ms"] + (t - head["t"]) / 1e6, unit="ms", tz="Europe/London") if "wall_ms" in head else None
    acc, level = table(files, "acc"), table(files, "noise")
    note = [f"{sum(e['event'] == k for e in E)} {k}" for k in ("session", "still", "restart", "error")]
    if acc is not None and len(acc) > 2:
        d = np.diff(acc[:, 0]) / S
        note.append(f"acceleration {1 / np.median(d):.0f} Hz over {d.sum() / 60:.1f} min, longest gap {d.max():.2f} s")
    print(f"{name}: " + ", ".join(note))
    tries = {(e["session"], e["against"]): e for e in E if e["event"] == "attempt" and e["answered"]}
    for e in E:
        if e["event"] == "responder":
            answers[e["session"]] = e
        elif e["event"] == "attacker":
            attackers[e["session"]] = e
    if level is not None:
        loud[name] = level
    for e in E:
        if e["event"] != "session":
            continue
        own = bits(e["bits"])
        if e["scheme"] == "GAIT" and acc is not None:
            b = recompute(acc, e["times"])
            if b is not None:
                redo = [redo[0] + 1, redo[1] + len(b), redo[2] + int((b != own).sum())]
        g, p = tries.get((e["session"], "guess")), tries.get((e["session"], "peer"))
        rows.append(dict(session=e["session"], scheme=e["scheme"], phone=head["phone"], person=head["person"], placement=head["placement"], recording=name,
                         start=at(e["times"][0]), block=f"{name}/{(e['times'][0] - head['t']) // ((300 if e['scheme'] == 'GAIT' else 86400 if e['scheme'] == 'LIGHT_120S' else 3600) * S)}",
                         string="".join(map(str, own[e["kept"]])), guess=g and g["accepted"], guess_host=g and g["host"], guess_key=g and g["key"],
                         peer=p and p["accepted"], peer_key=p and p["key"]))
if not rows:
    sys.exit("no sessions in these recordings")
d = pd.DataFrame(rows).drop_duplicates("session")
dist = lambda r, a: np.nan if a is None else int((bits(r["string"]) != bits(a["submitted"])).sum())
d["guess_errors"] = [dist(r, attackers.get(r["session"])) for _, r in d.iterrows()]
d["peer_errors"] = [dist(r, answers.get(r["session"])) for _, r in d.iterrows()]
d.drop(columns="block").to_csv("live_sessions.csv", index=False)

print("\nRate at which the phone under attack ended with a shared key, with 95% intervals")
for s, x in d.groupby("scheme", sort=False):
    n, t = RULE[s]
    print(f"\n{s} (uniform bits: {binom.cdf(t, n, 0.5):.2g})")
    groups = [("all", x)] + [(f"{a} {b} {c}", y) for (a, b, c), y in x.groupby(["person", "phone", "placement"])]
    for label, y in groups:
        out = []
        for k, what in (("guess", "fixed guess"), ("peer", "other phone")):
            h = y[y[k].notna()]
            if len(h):
                block = h["person"] if h["person"].nunique() >= 10 else h["block"]
                lo, hi, how = interval(h[k].astype(bool), block)
                out.append(f"{what} {int(h[k].astype(bool).sum())}/{len(h)} = {h[k].astype(bool).mean():.1%} ({lo:.1%} to {hi:.1%}, {how})")
        print(f"  {label}: " + "; ".join(out))

print("\nChecks")
for k in ("guess", "peer"):
    x = d[d[k].notna() & d[f"{k}_errors"].notna()]
    bad = sum(bool(r[k]) != (r[f"{k}_errors"] <= RULE[r["scheme"]][1]) for _, r in x.iterrows())
    other = attackers if k == "guess" else answers
    won = x[x[k].astype(bool)]
    same = sum(r[f"{k}_key"] == other[r["session"]]["key"] for _, r in won.iterrows())
    print(f"  {k}: {bad} of {len(x)} decisions differ from the acceptance rule; both sides held the same key in {same} of {len(won)} accepted sessions")
if redo[0]:
    print(f"  gait bits recomputed from the raw recording: {redo[2]} of {redo[1]} differ, in {redo[0]} sessions")

if loud:
    print("\nNoise level (exploratory: the paper fixes no guess for it, and this threshold is ours)")
    for k, v in loud.items():
        W = noise(v)
        print(f"  {k}: a guess of no change for 2 h is accepted in {sum(w.sum() <= 6 for w in W)} of {len(W)} sessions")
