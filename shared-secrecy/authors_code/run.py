"""Runs the FastZIP authors' unmodified code (github.com/seemoo-lab/fastzip, GPL-3.0, commit dd572a6) on their
recordings. Nothing is copied from it: its modules are imported from a clone and only its path constants
are redirected. Needs Python 3.8 and requirements.txt.

  FASTZIP_SCHEME=.../fastzip/Scheme  FASTZIP_RAW=.../fastzip-data  FASTZIP_OUT=output folder
  python run.py keys EXP            load the recordings; one fingerprint per chunk, then those that pass the activity test
  python run.py follow EXP          following car: our time shift every 20 s on the raw recording, then their processing
  python run.py pair EXP SENSOR     their evaluation of co-located phones (every pair of chunks aligned)
  python run.py similar EXP CAR     their similar-context attacker for every combination of sensors; prints one row per pair
EXP is sim-adv (experiment 3), diff-adv (experiment 5) or diff-park (experiment 4); keys comes first."""
import gzip
import itertools
import json
import os
import pickle
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import pandas as pd

RAW, OUT = os.environ["FASTZIP_RAW"], os.environ["FASTZIP_OUT"]
sys.path.insert(0, os.environ["FASTZIP_SCHEME"])
import const.globconst as gc  # noqa: E402

step, e = sys.argv[1:3]
gc.SIM_ADV_PATH, gc.DIFF_ADV_PATH, gc.DIFF_PARK_PATH = (f"{RAW}/{x}" for x in ("exp-3/adv", "exp-5/adv", "exp-4/aligned"))
gc.RESULTS_PATH = f"{OUT}/follow" if step == "follow" else f"{OUT}/logs"          # before the imports below copy it
gc.CACHE_PATH = f"{OUT}/cache"
from align.aligndata import align_adv_data  # noqa: E402
from common.loaddata import read_data_files  # noqa: E402
from common.util import get_sensor_data, powerful_adv  # noqa: E402
from process.evaldata import eval_per_sensor, eval_per_sensor_pair  # noqa: E402
from process.procdata import process_data  # noqa: E402

CARS, TF = (gc.CAR1, gc.CAR2), (0, 11540) if e == gc.SIM_ADV else (0, -1)
MODS = dict(acc_v="acc", acc_h="acc", gyrW="gyrW", bar="bar")


def signals():
    acc, gyr, bar = pickle.load(open(f"{OUT}/{e}.pkl", "rb"))
    return dict(acc_v=acc, acc_h=acc, gyrW=gyr, bar=bar)


def keys():
    os.makedirs(OUT, exist_ok=True)
    pickle.dump(get_sensor_data(e), open(f"{OUT}/{e}.pkl", "wb"), 4)
    for every in (True, False):
        for m, d in signals().items():
            for car in CARS:
                eval_per_sensor(d, m, car, TF, gc.KEYS, e, rnoise="chunk", powerful=every)
        if every:                                                # their notebook renames this folder by hand
            os.makedirs(f"{gc.RESULTS_PATH}/powerful", exist_ok=True)
            os.rename(f"{gc.RESULTS_PATH}/{gc.KEYS}/{e}", f"{gc.RESULTS_PATH}/powerful/{e}")


def delayed(x, m):
    """Raw samples x of every phone after the authors' own delay for this phone and sensor, read off by passing
    sample numbers through their alignment function."""
    out = {}
    for k, v in x.items():
        i = np.arange(1, len(v) + 1.)
        if m == "bar":
            out[k] = v
            continue
        j = align_adv_data({k: np.stack([i, i], 1) if m != "gyrW" else i}, e)[k]
        j = j if m == "gyrW" else j[:, int(m == "acc_h")]
        out[k] = v[np.clip(j.astype(int) - 1, 0, len(v) - 1)]
    return out


def follow():
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import fastzip_data as fd
    S = signals()
    path = {gc.SIM_ADV: gc.SIM_ADV_PATH, gc.DIFF_ADV: gc.DIFF_ADV_PATH, gc.DIFF_PARK: gc.DIFF_PARK_PATH}[e]
    raw = {s: {k: v.iloc[:, :-1].values for k, v in read_data_files(path, s).items()} for s in ("acc", "gyrW", "bar")}
    out = {}
    for c in (0, 1):
        a, adv = CARS[c][2], CARS[1 - c]
        n = min(len(S[m][k]) for m in ("acc_v", "gyrW") for k in S[m]) // 2000 * 2000
        V = np.stack([S["acc_v"][k][:n, 0] for k in (a, adv[2])], 1)
        z = np.stack([S["gyrW"][k][:n] for k in (a, adv[2])], 1)
        L, q = fd.follow_lags(V, z, 0, 1)
        out[c] = dict(fit=q)
        for m, s in MODS.items():
            fs, D = 10 if m == "bar" else 100, {}
            for k, x in delayed({k: raw[s][k] for k in adv}, m).items():
                x = fd.realign(x[:len(L) * 20 * fs], L, 20, fs)
                D[k] = pd.DataFrame(np.column_stack([x, np.zeros(len(x))]), columns=["X", "Y", "Z", "TS"] if s != "bar" else ["V1", "TS"])
            P = {k: v if s == "acc" else np.ravel(v) for k, v in process_data(D, s, fs).items()}
            eval_per_sensor(P, m, list(adv), (0, -1), gc.KEYS, e, rnoise="chunk", powerful=True)
            R = [json.load(gzip.open(f"{gc.RESULTS_PATH}/{gc.KEYS}/{e}/{m}/{k}.json.gz", "rt"))["results"] for k in adv]
            out[c][m] = np.stack([np.array([[int(b) for b in v["01"]["fp"]] for v in r.values()], np.uint8) for r in R], 2)
    pickle.dump(out, open(f"{OUT}/follow_{e}.pkl", "wb"))


def pair():
    m = sys.argv[3]
    for car in CARS:
        P = list(itertools.combinations(car, 2))
        eval_per_sensor_pair(signals()[m], m, P, [(TF, TF)] * len(P), gc.EVAL_SCENARIOS[0], e, rnoise="chunk")


def similar():
    for f in gc.FUSION_CONFIG:
        print("sensors", *f, flush=True)
        powerful_adv(f"{gc.RESULTS_PATH}/{gc.KEYS}/{e}", f, car=int(sys.argv[3]))


if __name__ == "__main__":
    dict(keys=keys, follow=follow, pair=pair, similar=similar)[step]()
