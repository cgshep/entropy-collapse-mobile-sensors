"""Cost of opening each fuzzy commitment beside the min-entropy that NIST SP 800-90B assigns to it.
Reads results/{min_entropy_nist,fuzzy_min_entropy,offline_guessing}.csv; writes results/commitment_cost.csv."""
import pandas as pd

from pipeline import RESULTS as R
PUBLISHED = dict(acc_v=.43, acc_h=.19, gyr=.05, bar=.05, fused=.33)   # FastZIP paper, Section 6.5 and Figure 10; gyr and bar are upper limits

if __name__ == "__main__":
    N = pd.read_csv(R + "min_entropy_nist.csv")
    h = N[N["sample"] == "all chunks, all phones"].set_index("mod").h
    G = pd.read_csv(R + "fuzzy_min_entropy.csv").set_index(["exp", "mod"])
    O = pd.read_csv(R + "offline_guessing.csv")
    rows = []
    for _, o in O.iterrows():
        n = o.commit_bits
        rows.append(dict(exp=o.exp, mod=o["mod"], bits=n, commitments=o.runs, h_published=PUBLISHED[o["mod"]], h_ours=h[o["mod"]],
                         min_entropy_published=PUBLISHED[o["mod"]] * n, min_entropy=h[o["mod"]] * n, uniform=o.uniform,
                         one_guess=G.h_fuzz_commit[o.exp, o["mod"]], q10=o.q10, median=o["median"], q90=o.q90))
    C = pd.DataFrame(rows)
    C.to_csv(R + "commitment_cost.csv", index=False)
    print(C.round(2).to_string())
