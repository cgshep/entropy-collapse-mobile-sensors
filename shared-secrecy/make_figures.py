"""Draw the paper's three figures (pipeline budgets, offline guessing, NFC bounds) from results/*.csv
and the offline-attack pickle.  Usage: python make_figures.py [OFFLINE_PKL]"""
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import theory as th

HERE = Path(__file__).resolve().parent
R, FIG = HERE / "results", HERE / "paper" / "figures"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})
COL = dict(acc_v="#D55E00", acc_h="#0072B2", gyr="#009E73", bar="#882255", fused="#000000")
MK = dict(acc_v="o", acc_h="s", gyr="^", bar="D", fused="P")
NAME = dict(acc_v="Vertical accel.", acc_h="Horizontal accel.", gyr="Yaw rate", bar="Pressure", fused="Fused")


def waterfall():
    W = pd.read_csv(R / "waterfall_exp5.csv")
    stages = [("hdr", "Raw signal"), ("raw", "Shared"), ("raw_follow", "Given following car"), ("raw_cabin", "Given cabin phone"),
              ("hdr", "FastZIP fingerprint"), ("fp_H", "Entropy"), ("fp_I", "Shared"), ("fp_I_follow", "Given following car"),
              ("fp_I_cabin", "Given cabin phone")]
    ypos = {k: i for i, (k, _) in enumerate(stages) if k != "hdr"}
    fig, ax = plt.subplots(figsize=(3.5, 2.9), layout="constrained")
    for j, r in W.iterrows():
        m = r["mod"]; dy = (j - 1.5) * 0.1
        for grp in (["raw", "raw_follow", "raw_cabin"], ["fp_H", "fp_I", "fp_I_follow", "fp_I_cabin"]):
            ks = [k for k in grp if np.isfinite(r[k])]
            ax.plot([r[k] for k in ks], [ypos[k] + dy for k in ks], color=COL[m], lw=0.8, alpha=0.6, zorder=1)
            for k in ks:
                hollow = m == "acc_h" and k.startswith("raw")
                ax.plot(r[k], ypos[k] + dy, MK[m], ms=4.2, color=COL[m], mfc="white" if hollow else COL[m], mew=0.9, zorder=2)
    ax.set_xscale("log"); ax.set_xlim(0.2, 3000)
    ax.set_yticks(range(len(stages)), [("" if k == "hdr" else lab) for k, lab in stages])
    for i, (k, lab) in enumerate(stages):
        if k == "hdr":
            ax.text(-0.02, i, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontweight="bold")
    ax.tick_params(axis="y", length=0); ax.set_ylim(len(stages) - 0.4, -0.6)
    ax.set_xlabel("Bits per chunk (10 s; pressure 20 s)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(axis="x", color="0.9", lw=0.5, zorder=0); ax.set_axisbelow(True)
    h = [Line2D([], [], color=COL[m], marker=MK[m], ms=4.2, lw=0.8, label=NAME[m]) for m in ["acc_v", "acc_h", "gyr", "bar"]]
    h.append(Line2D([], [], color="0.3", marker="s", mfc="white", ms=4.2, lw=0, label="3-axis bound"))
    fig.legend(handles=h, loc="outside lower center", ncols=3, handlelength=1.6, columnspacing=0.9)
    fig.savefig(FIG / "waterfall.pdf"); plt.close(fig)


def offline(pkl):
    off = pickle.load(open(pkl, "rb"))
    order = ["bar", "acc_h", "acc_v", "fused", "gyr"]
    fig, ax = plt.subplots(figsize=(3.5, 2.6), layout="constrained")
    x = np.linspace(0, 120, 1201)
    for r in off:
        m, g = r["scheme"], np.asarray(r["guesses"])
        y = (g[None, :] <= x[:, None]).mean(1)
        solid = r["exp"] == "exp-5_adv"
        ax.plot(x, y, "-" if solid else "--", color=COL[m], lw=1.1 if solid else 0.9, marker=MK[m] if solid else None,
                markevery=[int(np.argmin(np.abs(y - .5)))], ms=4.2)
    nom = {r["scheme"]: r["nominal"] for r in off}
    for m in order:
        ax.plot(nom[m], 1.045, marker=MK[m], color=COL[m], ms=4.2, clip_on=False, transform=ax.get_xaxis_transform(), mfc="white", mew=0.9, lw=0)
    ax.axvline(80, color="0.6", lw=0.6, ls=":", zorder=0); ax.text(81, 0.03, "$2^{80}$", fontsize=7, color="0.35")
    ax.set_xlim(0, 120); ax.set_ylim(0, 1.0)
    ax.set_xlabel("Guesses ($\\log_2$)"); ax.set_ylabel("Commitments opened")
    h = [Line2D([], [], color=COL[m], marker=MK[m], ms=4.2, lw=1.1, label=NAME[m]) for m in order]
    h += [Line2D([], [], color="0.3", lw=1.1, label="Exp. 5"), Line2D([], [], color="0.3", lw=0.9, ls="--", label="Exp. 3")]
    fig.legend(handles=h, loc="outside lower center", ncols=4, handlelength=1.8, columnspacing=0.8)
    fig.savefig(FIG / "offline.pdf"); plt.close(fig)


def nfc():
    N = pd.read_csv(R / "nfc_budgets.csv"); J = pd.read_csv(R / "nfc_joint.csv"); V = pd.read_csv(R / "nfc_verifiers.csv").set_index("sensor")
    best = N.groupby("sensor").I.max()
    Iall = float(J[J.level == "all"].gc.iloc[0])
    show = [("Gravity", best["Gravity"], "Gravity", "#888888"), ("Accelerometer", best["Accelerometer"], "Accel.", "#0072B2"),
            ("MagneticField", best["MagneticField"], "Magnet.", "#D55E00"), ("all7", Iall, "All seven", "#000000")]
    tar = np.linspace(0.5, 0.999, 300)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.5, 4.9), layout="constrained", gridspec_kw=dict(height_ratios=[1, 1.15]))
    for _, I, lab, c in show:
        far = np.array([th.floor_exact(I, 1 - t) for t in tar])
        ax.plot(far, tar, color=c, lw=1.1, label=f"{lab}  {I:.2f}")
        ax.fill_betweenx(tar, 0, far, color=c, alpha=0.06, lw=0)
    ax.set_xlim(0, 1); ax.set_ylim(0.5, 1)
    ax.set_xlabel("False-accept rate"); ax.set_ylabel("True-accept rate")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), handlelength=1.2, title="Budget (bits)", title_fontsize=7, borderaxespad=0)
    ax.text(-0.3, 1.04, "a", transform=ax.transAxes, fontweight="bold", fontsize=9)
    names = dict(MagneticField="Magnetometer", Light="Light", LinearAcceleration="Linear accel.", RotationVector="Rotation vector",
                 Accelerometer="Accelerometer", Gyroscope="Gyroscope", Gravity="Gravity", all7="All seven")
    order = ["all7"] + list(best.sort_values(ascending=False).index)
    fl = {s: th.floor_exact(best[s], 0.05) for s in best.index}; fl["all7"] = th.floor_exact(Iall, 0.05)
    for y, s in enumerate(order):
        v = V.loc[s]
        bx.plot([fl[s], max(v.far, v.master, v.remote)], [y, y], color="0.85", lw=0.8, zorder=0)
        bx.plot(fl[s], y, "|", color="black", ms=8, mew=1.4)
        bx.plot(v.far, y, "o", color="#0072B2", ms=4.5)
        bx.plot(v.remote, y, "x", color="#D55E00", ms=4.5, mew=1.1)
        bx.plot(v.master, y, "o", color="#0072B2", mfc="white", ms=4.5, mew=0.9)
    bx.set_yticks(range(len(order)), [names[s] for s in order]); bx.invert_yaxis(); bx.tick_params(axis="y", length=0)
    bx.set_xlim(0, 1.02); bx.set_xlabel("False-accept rate at 95% true-accept rate")
    bx.grid(axis="x", color="0.92", lw=0.5); bx.set_axisbelow(True)
    bx.text(-0.42, 1.02, "b", transform=bx.transAxes, fontweight="bold", fontsize=9)
    h = [Line2D([], [], color="black", marker="|", lw=0, ms=8, mew=1.4, label="Lower bound (Thm. 1)"),
         Line2D([], [], color="#0072B2", marker="o", lw=0, ms=4.5, label="Random recorded tap"),
         Line2D([], [], color="#0072B2", marker="o", mfc="white", lw=0, ms=4.5, label="Best recorded tap"),
         Line2D([], [], color="#D55E00", marker="x", lw=0, ms=4.5, mew=1.1, label="Remote relay device")]
    fig.legend(handles=h, loc="outside lower center", ncols=2, columnspacing=1.0)
    fig.savefig(FIG / "roc.pdf"); plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    waterfall()
    offline(sys.argv[1] if len(sys.argv) > 1 else "/home/user/data/offline.pkl")
    nfc()
