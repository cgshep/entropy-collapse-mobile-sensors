"""Fingerprints of every phone in every 10 s chunk (20 s for pressure), one start each 5 s.
Usage: python build_fingerprints.py RAW_DIR NPZ_DIR OUT.pkl   (RAW_DIR holds exp-3/, exp-4/, exp-5/)"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import fastzip_data as fd
import pipeline as pl
import prep

EXPS = ["exp-3/adv", "exp-5/adv", "exp-4/aligned"]
STEP = 5


def one(a):
    npz, e = a
    A, G, B, _ = fd.load(npz, e)
    P = pl.preprocess(A, G, B)
    return e, pl.fingerprints(P, np.arange(0, len(A) // 100 - 34, STEP))


if __name__ == "__main__":
    raw, npz, out = sys.argv[1:]
    prep.convert(raw, npz, EXPS)
    with ProcessPoolExecutor(2) as ex:
        FP = dict(ex.map(one, [(npz, e.replace("/", "_")) for e in EXPS]))
    pickle.dump(FP, open(out, "wb"))
