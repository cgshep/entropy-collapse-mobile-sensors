"""Draw the two attack figures from the CSV/JSON results in attack/results."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
REPO = os.path.dirname(HERE)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})


def fig_guesswork():
    cur = json.load(open(os.path.join(RES, "e3_first_success.json")))
    e3 = pd.read_csv(os.path.join(RES, "e3_fuzzy_guessing_ucihar.csv"))
    ks = np.unique(np.round(np.logspace(0, np.log10(7352), 60)).astype(int))
    sims = [0.95, 0.90, 0.85, 0.80]
    cols = ["#9ecae1", "#4292c6", "#2171b5", "#08306b"]
    ls = [":", "-.", "--", "-"]
    nb = lambda nm, s: e3[(e3.design == nm) & np.isclose(e3.similarity, s)].nominal_bits.iloc[0]  # noqa: E731
    fig, axs = plt.subplots(1, 2, figsize=(7.08, 3.0), sharey=True, layout="constrained")
    for ax, nm, title in zip(axs, ["multibit", "fastzip"],
                             ["Multi-bit equiprobable quantiser (90 bits)",
                              "FastZIP-style median quantiser (96 bits)"]):
        for s, c, l in zip(sims, cols, ls):
            f = np.array(cur[f"{nm}_{s}"]["first"], float)
            f[f < 0] = np.inf
            lab = (f"{int(s*100)}% similarity: {nb('multibit', s):.0f} b (a), "
                   f"{nb('fastzip', s):.0f} b (b)") if nm == "multibit" else None
            ax.plot(ks, [np.mean(f <= k) * 100 for k in ks], color=c, ls=l, lw=1.6, label=lab)
        ax.set_xscale("log")
        ax.set_xlabel("Attacker guesses (offline)")
        ax.set_title(title)
        ax.set_xticks([1, 10, 100, 1000])
        ax.set_xticklabels(["1", "10", "100", "1k"])
        ax.margins(0.04)
        ax.grid(alpha=0.25, lw=0.5)
    axs[0].set_ylabel("Held-out keys opened (%)")
    fig.legend(loc="outside lower center", ncols=2,
               title="Decoder threshold, with nominal security under uniform fingerprints")
    fig.savefig(os.path.join(RES, "fig_fuzzy_guesswork.png"))
    plt.close(fig)


def fig_master_vs_minentropy():
    hinf = {}
    for line in open(os.path.join(REPO, "output", "relay_single_sensor_entropies.txt")):
        p = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(p) == 5 and p[0] != "Modality":
            hinf[p[0]] = float(p[4])
    e = pd.read_csv(os.path.join(RES, "e12_relay_master_contexts.csv"))
    s = e[(e.operating_point == "far5") & e.verifier.isin(hinf)].copy()
    s["hinf"] = s.verifier.map(hinf)
    fig, ax = plt.subplots(figsize=(3.4, 2.9), layout="constrained")
    ax.scatter(s.hinf, s.master_k1 * 100, s=28, color="#08306b", zorder=3, label="One master context")
    ax.scatter(s.hinf, s.FAR_relay * 100, s=22, marker="s", facecolor="white",
               edgecolor="#6B6B6B", zorder=3, label="Random relay (verifier tuned to 5%)")
    short = {"Accelerometer": "Acc.", "Gravity": "Grav.", "Gyroscope": "Gyro.",
             "LinearAcceleration": "Lin. acc.", "Light": "Light", "MagneticField": "Mag.",
             "RotationVector": "Rot. vec."}
    off = {"Accelerometer": (4, 5), "Gravity": (5, -5), "LinearAcceleration": (-34, 3),
           "MagneticField": (-28, 4), "Light": (5, -2), "Gyroscope": (5, -2), "RotationVector": (5, -9)}
    for _, r in s.iterrows():
        ax.annotate(short[r.verifier], (r.hinf, r.master_k1 * 100), xytext=off[r.verifier],
                    textcoords="offset points", fontsize=7)
    ax.set_xlabel("Single-sensor min-entropy (bits)")
    ax.set_ylabel("Held-out verifications passed (%)")
    ax.set_ylim(-5, 108)
    ax.set_xlim(0.6, 5.0)
    ax.grid(alpha=0.25, lw=0.5)
    fig.legend(loc="outside lower center", ncols=1)
    fig.savefig(os.path.join(RES, "fig_master_vs_minentropy.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig_guesswork()
    fig_master_vs_minentropy()
