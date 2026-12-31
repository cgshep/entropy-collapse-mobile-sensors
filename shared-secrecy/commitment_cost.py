"""Compare the offline guessing cost of each fuzzy commitment with the entropy and the shared
information of the fingerprints in it. Both are sums of the per-chunk estimates over the chunks
(and sensors) of a commitment. Reads results/offline_guessing.csv and
results/fingerprint_information.csv; writes results/commitment_cost.csv."""
import pandas as pd

from run_offline import RUNLEN

R = "results/"
MODS = ["acc_v", "acc_h", "gyr", "bar"]

if __name__ == "__main__":
    I = pd.read_csv(R + "fingerprint_information.csv").set_index(["exp", "mod"])
    O = pd.read_csv(R + "offline_guessing.csv")
    rows = []
    for _, o in O.iterrows():
        ms = MODS if o["mod"] == "fused" else [o["mod"]]
        H, S = (RUNLEN[o["mod"]] * sum(I.loc[(o.exp, m), c] for m in ms) for c in ("H", "I"))
        rows.append(dict(exp=o.exp, mod=o["mod"], commitments=o.runs, entropy=H, shared=S, median=o["median"],
                         q10=o.q10, q90=o.q90, uniform=o.uniform, entropy_minus_median=H - o["median"],
                         median_minus_shared=o["median"] - S))
    C = pd.DataFrame(rows)
    C.to_csv(R + "commitment_cost.csv", index=False)
    print(C.round(1).to_string())
