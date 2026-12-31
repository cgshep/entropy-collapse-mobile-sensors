"""One row per scheme variant for the comparison in the paper: FastZIP sessions from
results/fastzip_sessions.csv (experiments pooled) and the other schemes from results/schemes.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent / "results"
FASTZIP = dict(bar="Pressure", gyr="Yaw rate", acc_h="Horizontal accel.", acc_v="Vertical accel.", fused="Four signals fused")
CHUNKS = dict(acc_v=6, acc_h=5, gyr=4, bar=5, fused=2)
OTHER = [("Gait~\\cite{bandana}", "32-bit version", "32 bits, shared cuts, fp"), ("Gait", "32 bits, repaired", "32 bits, shared cuts, fp_map"),
         ("Gait", "128-bit version", "128 bits, shared cuts, fp"),
         ("Heartbeats~\\cite{h2h}", "15 intervals", "9"),
         ("Sound~\\cite{schurmann13}", "70\\% equal, 10\\,s", "10sec, 70% equal"), ("Sound", "60\\% equal, 10\\,s", "10sec, 60% equal"),
         ("Noise level~\\cite{miettinen14}", "5\\,s steps, car", "noise, 5sec, 60 bits, no filter"),
         ("Light level~\\cite{miettinen14}", "2\\,min steps, office", "office light, 120s, 60 bits, no filter"),
         ("Light level", "weekdays, 8 to 18\\,h", "office light, 120s, 60 bits, weekdays 8-18"),
         ("Light level", "surprisal over $t$", "office light, 120s, 60 bits, surprisal over t+0"),
         ("Light level", "surprisal over $t+20$", "office light, 120s, 60 bits, surprisal over t+20")]


def rows():
    S, M = pd.read_csv(R / "fastzip_sessions.csv"), pd.read_csv(R / "min_entropy_nist.csv")
    out = []
    for m, lab in FASTZIP.items():
        s = S[(S["mod"] == m) & (S.chunks == CHUNKS[m]) & S.exp.isin(["exp-5_adv", "exp-3_adv"])]
        w = s.sessions / s.sessions.sum()
        p = (w * s.accept_guess).sum()
        half = np.sqrt(((w.to_numpy() * np.c_[s.accept_guess - s.accept_guess_lo, s.accept_guess_hi - s.accept_guess].T) ** 2).sum(1))
        h = nist(M, m)
        n = int(s.bits.iloc[0])
        out.append(dict(scheme="Car motion~\\cite{fastzip}" if m == "bar" else "Car motion", variant=lab, bits=n, tolerance=int(s.accept_errors.iloc[0]),
                        log2_uniform=-s.accept_uniform.iloc[0], h=h, sessions=int(s.sessions.sum()), accepted=int(s.accept_guess_n.sum()), rate=p,
                        lo=max(p - half[0], 0), hi=p + half[1], replay=(w * s.accept_replay).sum(), genuine=(w * s.accept_cabin).sum()))
    D = pd.read_csv(R / "schemes.csv", dtype={"variant": str}).set_index("variant")
    for lab, var, k in OTHER:
        d = D.loc[k]
        out.append(dict(scheme=lab, variant=var, bits=int(d.bits), tolerance=d.tolerance, log2_uniform=np.log2(d.published), h=d.h_per_bit,
                        sessions=int(d.sessions), accepted=int(d.accepted), rate=d.rate, lo=d.lo, hi=d.hi, replay=d.replay, genuine=d.genuine))
    d = pd.DataFrame(out)
    d["h_bits"] = d.h * d.bits
    return d


def nist(M, m):
    return float(M[(M["mod"] == m) & (M["sample"] == "all chunks, all phones")].h.iloc[0])


if __name__ == "__main__":
    print(rows().to_string(float_format=lambda v: f"{v:.4g}"))
