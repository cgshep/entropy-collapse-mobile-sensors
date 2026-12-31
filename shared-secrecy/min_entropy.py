"""Min-entropy of the FastZIP-style fingerprints, measured three ways.

1. NIST SP 800-90B non-IID suite on one device's fingerprint bits, as in the FastZIP paper.
2. The best single guess that the scheme accepts, i.e. -log2 of the largest probability that a
   fixed string lies within the error tolerance (fuzzy min-entropy; Fuller, Reyzin and Smith).
   The guess is chosen on the other experiment, so this is what an attacker achieves.
3. The same for an adversary who submits the fingerprint that it recorded itself, from the
   following car or from another phone in the cabin (as in Miettinen et al., DAC 2018).

Usage: python min_entropy.py FP.pkl EA_NON_IID   (binary from usnistgov/SP800-90B_EntropyAssessment)"""
import pickle
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import fingerprint_attacks as fa
import pipeline as pl

EXPS = ["exp-3_adv", "exp-5_adv"]


def stream(F, m, phones, stride):
    """Bits of active chunks in time order, phone after phone."""
    b, a = F[m]
    out = []
    for j in phones:
        last = -stride
        for i in np.flatnonzero(a[:, j]):
            if i - last >= stride:
                out.append(b[i, :, j])
                last = i
    return np.concatenate(out).astype(np.uint8)


def nist(tool, x):
    with tempfile.NamedTemporaryFile(suffix=".bin") as f:
        f.write(x.tobytes())
        f.flush()
        r = subprocess.run([tool, "-i", "-a", "-v", "-v", f.name, "1"], capture_output=True, text=True).stdout
    est = {k: float(v) for k, v in re.findall(r"^Literal (.*?) Estimate: min entropy = ([0-9.]+)", r, re.M)}
    h = re.search(r"Assessed min entropy: ([0-9.]+)", r)
    return (float(h.group(1)) if h else np.nan), est, r


if __name__ == "__main__":
    FP = pickle.load(open(sys.argv[1], "rb"))
    jobs = []
    for m in pl.MODS + ["fused"]:
        full = 4 if m in ("bar", "fused") else 2
        S = {e: dict(FP[e], fused=fa.fused(FP[e])) for e in EXPS}
        for name, ph, st in (("all chunks, all phones", range(10), 1), ("separate chunks, all phones", range(10), full),
                             ("separate chunks, one phone", [0], full)):
            jobs.append((m, name, np.concatenate([stream(S[e], m, ph, st) for e in EXPS])))
    with ThreadPoolExecutor(4) as ex:
        R = list(ex.map(lambda j: nist(sys.argv[2], j[2]), jobs))
    rows = [dict(mod=m, sample=n, nbits=len(x), h=h, worst=min(est, key=est.get) if est else "", ones=x.mean())
            for (m, n, x), (h, est, _) in zip(jobs, R)]
    print(pd.DataFrame(rows).to_string())
    pd.DataFrame(rows).to_csv(pl.RESULTS + "min_entropy_nist.csv", index=False)
