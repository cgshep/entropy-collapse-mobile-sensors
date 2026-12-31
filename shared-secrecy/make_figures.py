"""Draw the paper's figures from results/*.csv and the offline-attack pickle.  Usage: python make_figures.py [OFFLINE_PKL]"""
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
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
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


def cost():
    """Attack cost of each commitment beside its fingerprint entropy and shared information."""
    C = pd.read_csv(R / "commitment_cost.csv")
    order = ["gyr", "fused", "acc_v", "acc_h", "bar"]
    fig, ax = plt.subplots(figsize=(3.5, 2.75), layout="constrained")
    y, ticks = 0, []
    for m in order:
        for e, lab in (("exp-5_adv", "5"), ("exp-3_adv", "3")):
            r = C[(C["mod"] == m) & (C.exp == e)].iloc[0]
            hi = r.q90 if np.isfinite(r.q90) else 120
            ax.plot([r.shared, r.entropy], [y, y], color="0.85", lw=0.8, zorder=0)
            ax.plot([r.q10, hi], [y, y], color="#D55E00", lw=1.2, zorder=1)
            if not np.isfinite(r.q90):
                ax.plot(hi, y, ">", color="#D55E00", ms=3.5, zorder=1)
            ax.plot(r.entropy, y, "D", color="0.35", mfc="white", ms=4, mew=0.9, zorder=3)
            ax.plot(r.shared, y, "s", color="#0072B2", ms=4, zorder=3)
            ax.plot(r["median"], y, "o", color="#D55E00", ms=4.4, zorder=4)
            ticks.append((y, f"{NAME[m]}, exp. {lab}")); y += 1
        y += 0.45
    ax.axvline(128, color="0.25", lw=0.9, ls="--", zorder=1)
    ax.set_yticks([a for a, _ in ticks], [b for _, b in ticks]); ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 0.6, -0.7); ax.set_xlim(0, 222); ax.set_xticks([0, 32, 64, 96, 128, 160, 192])
    ax.set_xlabel("Bits per commitment, or $\\log_2$ of guesses")
    ax.grid(axis="x", color="0.93", lw=0.5); ax.set_axisbelow(True)
    h = [Line2D([], [], color="#D55E00", marker="o", ms=4.4, lw=1.2, label="Guesses (median, 10\u201390%)"),
         Line2D([], [], color="0.35", marker="D", mfc="white", ms=4, lw=0, label="Fingerprint entropy"),
         Line2D([], [], color="#0072B2", marker="s", ms=4, lw=0, label="Shared information"),
         Line2D([], [], color="0.25", ls="--", lw=0.9, label="128-bit target")]
    fig.legend(handles=h, loc="outside lower center", ncols=2, columnspacing=1.0, handlelength=1.8)
    fig.savefig(FIG / "cost.pdf"); plt.close(fig)


def office():
    """Hourly shared information of light and pressure over the recorded week."""
    O = pd.read_csv(R / "office_rates.csv")
    t0 = O.tmid.min(); h0 = O.loc[O.tmid.idxmin(), "hour"]
    O["h"] = (O.tmid - t0) / 3600 + h0                                    # hours since Tuesday 00:00
    fig, axs = plt.subplots(2, 1, figsize=(3.5, 2.7), layout="constrained", sharex=True)
    for ax, s, lab in ((axs[0], "lux", "Light"), (axs[1], "bar", "Pressure")):
        for d in range(7):
            if d not in (4, 5):
                ax.axvspan(24 * d + 8, 24 * d + 19, color="0.94", lw=0, zorder=0)
        for room, c, mk in ((1, "#0072B2", "o"), (2, "#D55E00", "^"), (3, "#009E73", "s")):
            g = O[(O.sensor == s) & (O.room == room)].sort_values("h")
            v = g.none.clip(lower=1e-3) if s == "lux" else 1e3 * g.none
            ax.plot(g.h, v, mk, color=c, ms=1.8, mew=0, alpha=0.85)
        ax.set_title(lab, loc="left", fontsize=8, pad=3)
    axs[0].set_yscale("log"); axs[0].set_ylim(6e-4, 200)
    axs[0].set_yticks([1e-3, 1e-1, 1e1], ["\u22640.001", "0.1", "10"]); axs[0].minorticks_off()
    axs[0].set_ylabel("bits/s"); axs[1].set_ylabel("$10^{-3}$ bits/s")
    axs[1].set_ylim(-20, 105)
    axs[1].set_xticks([24 * d for d in range(8)], [""] * 8)
    axs[1].set_xlim(4, 170)
    for d, n in enumerate(["Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "Mon"]):
        axs[1].text(24 * d + 12, -0.06, n, transform=axs[1].get_xaxis_transform(), ha="center", va="top", fontsize=7)
    h = [Line2D([], [], color=c, marker=mk, ms=3.5, lw=0, label=f"Room {r}") for r, c, mk in ((1, "#0072B2", "o"), (2, "#D55E00", "^"), (3, "#009E73", "s"))]
    fig.legend(handles=h, loc="outside lower center", ncols=3, columnspacing=1.2, handletextpad=0.2)
    fig.savefig(FIG / "office.pdf"); plt.close(fig)
    over = O[(O.sensor == "bar") & (1e3 * O.none > 105)]
    print("pressure hours above the axis:", len(over), over.none.max())


def nfc():
    N = pd.read_csv(R / "nfc_budgets.csv"); J = pd.read_csv(R / "nfc_joint.csv")
    U = pd.read_csv(R / "nfc_uncertainty.csv").set_index("sensor")
    best = N.groupby("sensor").I.max()
    Iall = float(J[J.level == "all"].gc.iloc[0])
    names = dict(MagneticField="Magnetometer", Light="Light", LinearAcceleration="Linear accel.", RotationVector="Rotation vector",
                 Accelerometer="Accelerometer", Gyroscope="Gyroscope", Gravity="Gravity", all7="All seven")
    order = ["all7"] + list(best.sort_values(ascending=False).index)
    fl = {s: th.floor_exact(best[s], 0.05) for s in best.index}; fl["all7"] = th.floor_exact(Iall, 0.05)
    fig, bx = plt.subplots(figsize=(3.5, 2.7), layout="constrained")
    for y, s in enumerate(order):
        v = U.loc[s]
        bx.fill_betweenx([y - 0.3, y + 0.3], v.bound_lo, v.bound_hi, color="0.87", lw=0, zorder=0)
        bx.plot(fl[s], y, "|", color="black", ms=9, mew=1.4)
        for k, dy, mk, c, mfc in (("far", 0, "o", "#0072B2", "#0072B2"), ("remote", 0.2, "x", "#D55E00", None), ("master", -0.2, "o", "#0072B2", "white")):
            bx.plot([v[k + "_lo"], v[k + "_hi"]], [y + dy] * 2, color=c, lw=0.9, zorder=2)
            bx.plot(v[k], y + dy, mk, color=c, mfc=mfc or c, ms=4.0, mew=0.9, zorder=3)
    bx.set_yticks(range(len(order)), [names[s] for s in order]); bx.invert_yaxis(); bx.tick_params(axis="y", length=0)
    bx.set_xlim(0, 1.02); bx.set_xticks([0, .2, .4, .6, .8, 1], ["0", "20", "40", "60", "80", "100"])
    bx.set_xlabel("False-accept rate at 95% true-accept rate (%)")
    bx.grid(axis="x", color="0.93", lw=0.5); bx.set_axisbelow(True)
    h = [Line2D([], [], color="black", marker="|", lw=0, ms=9, mew=1.4, label="Lowest rate possible"),
         Line2D([], [], color="#0072B2", marker="o", lw=0.9, ms=4, label="Random recorded tap"),
         Line2D([], [], color="#0072B2", marker="o", mfc="white", lw=0.9, ms=4, label="Best recorded tap"),
         Line2D([], [], color="#D55E00", marker="x", lw=0.9, ms=4, mew=0.9, label="Remote relay device")]
    fig.legend(handles=h, loc="outside lower center", ncols=2, columnspacing=0.8, handlelength=1.6)
    fig.savefig(FIG / "nfc.pdf"); plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    pkl = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/user/data/offline.pkl")
    waterfall()
    cost()
    office()
    nfc()
    if pkl.exists():
        offline(pkl)
    else:
        print("no offline-attack pickle: figures/offline.pdf left as it is")
