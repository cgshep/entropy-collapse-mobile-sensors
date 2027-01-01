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

import cross_scheme as cs
import theory as th

HERE = Path(__file__).resolve().parent
R, FIG = HERE / "results", HERE / "paper" / "figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})
COL = dict(acc_v="#D55E00", acc_h="#0072B2", gyr="#009E73", bar="#882255", fused="#000000")
MK = dict(acc_v="o", acc_h="s", gyr="^", bar="D", fused="P")
NAME = dict(acc_v="Vertical accel.", acc_h="Horizontal accel.", gyr="Yaw rate", bar="Pressure", fused="Fused")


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
    """Guesses needed to open each commitment beside the min-entropy of its fingerprint string."""
    C = pd.read_csv(R / "commitment_cost.csv")
    fig, ax = plt.subplots(figsize=(3.5, 2.75), layout="constrained")
    y, ticks = 0, []
    for m in ["acc_v", "fused", "acc_h", "gyr", "bar"]:
        for e, lab in (("exp-5_adv", "5"), ("exp-3_adv", "3")):
            r = C[(C["mod"] == m) & (C.exp == e)].iloc[0]
            hi = r.q90 if np.isfinite(r.q90) else 120
            ax.plot([r.q10, hi], [y, y], color="#D55E00", lw=1.2, zorder=1)
            if not np.isfinite(r.q90):
                ax.plot(hi, y, ">", color="#D55E00", ms=3.5, zorder=1)
            ax.plot(r.min_entropy, y, "D", color="0.25", mfc="white", ms=4.2, mew=0.9, zorder=3)
            ax.plot(r.one_guess, y, "s", color="#0072B2", ms=4, zorder=3)
            ax.plot(r["median"], y, "o", color="#D55E00", ms=4.4, zorder=4)
            ticks.append((y, f"{NAME[m]}, exp. {lab}")); y += 1
        y += 0.45
    ax.axvline(128, color="0.25", lw=0.9, ls="--", zorder=1)
    ax.set_yticks([a for a, _ in ticks], [b for _, b in ticks]); ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 0.6, -0.7); ax.set_xlim(0, 134); ax.set_xticks([0, 32, 64, 96, 128])
    ax.set_xlabel("Bits per commitment, or $\\log_2$ of guesses")
    ax.grid(axis="x", color="0.93", lw=0.5); ax.set_axisbelow(True)
    h = [Line2D([], [], color="0.25", marker="D", mfc="white", ms=4.2, lw=0, label="Min-entropy (SP 800-90B)"),
         Line2D([], [], color="#0072B2", marker="s", ms=4, lw=0, label="Best single guess"),
         Line2D([], [], color="#D55E00", marker="o", ms=4.4, lw=1.2, label="Guesses (median, 10\u201390%)"),
         Line2D([], [], color="0.25", ls="--", lw=0.9, label="128-bit target")]
    fig.legend(handles=h, loc="outside lower center", ncols=2, columnspacing=1.0, handlelength=1.8)
    fig.savefig(FIG / "cost.pdf"); plt.close(fig)


def sessions():
    """Share of FastZIP sessions in which one submitted string is accepted, both experiments pooled."""
    S = pd.read_csv(R / "fastzip_sessions.csv")
    S = S[S.chunks == S["mod"].map(dict(acc_v=6, acc_h=5, gyr=4, bar=5, fused=2))]
    fig, ax = plt.subplots(figsize=(3.5, 2.5), layout="constrained")
    order = ["acc_v", "acc_h", "gyr", "bar", "fused"]
    for y, m in enumerate(order):
        g = S[S["mod"] == m]
        p = lambda k: np.average(g[k], weights=g.sessions)
        ax.plot([2 ** -g.accept_uniform.iloc[0], p("accept_cabin")], [y, y], color="0.88", lw=0.8, zorder=0)
        ax.plot(2 ** -g.accept_uniform.iloc[0], y, "|", color="black", ms=9, mew=1.4)
        ax.plot(p("accept_guess_model"), y, "s", color="#0072B2", mfc="white", ms=4.2, mew=0.9)
        if g.accept_guess_n.sum():
            ax.plot(p("accept_guess"), y, "s", color="#0072B2", ms=4.2)
        ax.plot(p("accept_follow"), y, "o", color="#D55E00", ms=4.4)
        ax.plot(p("accept_cabin"), y, "D", color="0.35", mfc="white", ms=4, mew=0.9)
        print(m, 2 ** -g.accept_uniform.iloc[0], p("accept_guess_model"), p("accept_guess"), p("accept_follow"), p("accept_cabin"), g.sessions.sum())
    ax.axvline(2 ** -20, color="0.25", lw=0.9, ls="--", zorder=1)
    ax.set_xscale("log"); ax.set_xlim(3e-15, 3); ax.set_xticks([1e-14, 1e-11, 1e-8, 1e-5, 1e-2, 1]); ax.minorticks_off()
    ax.set_yticks(range(5), [NAME[m] for m in order]); ax.tick_params(axis="y", length=0); ax.set_ylim(4.5, -0.5)
    ax.set_xlabel("Probability that a session accepts the string")
    ax.grid(axis="x", color="0.93", lw=0.5); ax.set_axisbelow(True)
    h = [Line2D([], [], color="black", marker="|", lw=0, ms=9, mew=1.4, label="Guess, uniform bits"),
         Line2D([], [], color="#0072B2", marker="s", lw=0, ms=4.2, label="Best guess (counted)"),
         Line2D([], [], color="#0072B2", marker="s", mfc="white", lw=0, ms=4.2, label="Best guess (estimated)"),
         Line2D([], [], color="#D55E00", marker="o", lw=0, ms=4.4, label="Following car"),
         Line2D([], [], color="0.35", marker="D", mfc="white", lw=0, ms=4, label="Phone in the cabin"),
         Line2D([], [], color="0.25", ls="--", lw=0.9, label="$2^{-20}$")]
    fig.legend(handles=h, loc="outside lower center", ncols=2, columnspacing=1.0, handlelength=1.6)
    fig.savefig(FIG / "sessions.pdf"); plt.close(fig)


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


def guesses():
    """The fixed guess and genuine devices for each scheme, beside the chance that random bits would give."""
    D = cs.rows().set_index("variant")
    use = [("32-bit version", "Gait, shorter version (32 bits, 8 forgiven)"), ("128-bit version", "Gait, longer version (128 bits, 25 forgiven)"), ("15 intervals", "Heartbeats (60 bits, weighted test)"), None,
           ("2\\,min steps, office", "Office light, all week (60 bits, 6 forgiven)"), ("surprisal over $t$", "Office light, after the scheme's check"),
           ("surprisal over $t+20$", "Office light, after a stricter check"), None,
           ("Pressure", "Car, air pressure only (60 bits, 4 forgiven)"), ("Four signals fused", "Car, four signals combined (152 bits, 30 forgiven)"), None,
           ("70\\% equal, 10\\,s", "Sound in a car (496 bits, 148 forgiven)"), ("5\\,s steps, car", "Noise level in a car (60 bits, 6 forgiven)")]
    fig, ax = plt.subplots(figsize=(7.16, 2.85))
    fig.subplots_adjust(left=0.385, right=0.725, top=0.90, bottom=0.215)
    y, ticks = 0.0, []
    one_in = lambda p: f"1 in {1 / p:,.0f}" if p > 1e-5 else "1 in $%s10^{%d}$" % ((lambda e, m: ("" if round(m) == 1 else f"{m:.0f}\\times") if m < 9.5 else "")(int(np.floor(-np.log10(p))), 10 ** (-np.log10(p) % 1)), int(np.floor(-np.log10(p))) + (10 ** (-np.log10(p) % 1) >= 9.5))
    for u in use:
        if u is None:
            y += 0.45
            continue
        r = D.loc[u[0]]
        r = r.iloc[0] if isinstance(r, pd.DataFrame) else r
        p = 100 * 2.0 ** r.log2_uniform
        ax.plot([0.0125, 100], [y, y], color="0.93", lw=0.8, zorder=0)
        if r.accepted:
            ax.plot([100 * r.lo, 100 * r.hi], [y, y], color="#D55E00", lw=2.0, zorder=2, solid_capstyle="butt")
            ax.plot(100 * r.rate, y, "s", color="#D55E00", ms=5.2, zorder=4)
        else:
            v = 300 / r.sessions
            ax.annotate("", (v * .38, y), (v, y), arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.2, shrinkA=0, shrinkB=0))
            ax.plot(v, y, "|", color="#D55E00", ms=7, mew=1.5, zorder=4)
        ax.plot(100 * r.genuine, y, "o", color="#0072B2", mfc="none", ms=8, mew=1.2, zorder=5)
        if p > 0.01:
            ax.plot(p, y, "x", color="0.35", ms=4.5, mew=1.2, zorder=3)
        ax.text(1.30, y, one_in(p / 100), transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7, color="0.3")
        ax.text(1.71, y, f"{int(r.accepted):,} of {int(r.sessions):,}", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7, color="#A84300")
        ticks.append((y, u[1])); y += 1
    ax.text(1.30, -1.05, "If bits were\nrandom", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7, color="0.3", linespacing=1.0)
    ax.text(1.71, -1.05, "Sessions that\naccepted the guess", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7, color="#A84300", linespacing=1.0)
    ax.set_yticks([a for a, _ in ticks], [b for _, b in ticks]); ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 0.4, -0.8); ax.set_xscale("log"); ax.set_xlim(0.0078, 130)
    ax.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01%", "0.1%", "1%", "10%", "100%"]); ax.minorticks_off()
    ax.set_xlabel("Share of sessions")
    ax.grid(axis="x", color="0.90", lw=0.5); ax.set_axisbelow(True); ax.spines["left"].set_visible(False)
    h = [Line2D([], [], color="#D55E00", marker="s", ms=5.2, lw=2.0, label="One fixed guess (95% interval)"),
         Line2D([], [], color="#D55E00", marker="|", ms=7, lw=0, mew=1.5, label="No session accepted it: upper limit"),
         Line2D([], [], color="0.35", marker="x", ms=4.5, lw=0, mew=1.2, label="If bits were random"),
         Line2D([], [], color="#0072B2", marker="o", mfc="none", ms=8, lw=0, mew=1.2, label="Genuine devices")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncols=4, columnspacing=1.4, handlelength=1.5)
    fig.savefig(FIG / "guesses.pdf"); plt.close(fig)


def tolerance():
    """The fixed guess against genuine pairs as more errors are forgiven."""
    T = pd.read_csv(R / "tolerance.csv")
    use = {"Gait, 32 bits": ("#D55E00", "o", 8, "Gait, 32 bits", (34, 0.017), "-"), "Gait, 128 bits": ("#D55E00", "s", 25, "Gait, 128 bits", (88, 1.5), "--"),
           "Sound, 10sec": ("#0072B2", "^", 148, "Sound, 10 s", (13, 0.9), "-"), "Sound, 30sec": ("#0072B2", "v", 148, "Sound, 30 s", (63, 0.07), "--"),
           "Noise level, 5sec": ("#009E73", "D", 6, "Noise level", (44, 11), "-")}
    fig, ax = plt.subplots(figsize=(3.5, 2.45), layout="constrained")
    ax.axvline(80, color="0.55", lw=0.8, ls=":", zorder=0)
    for s, (c, m, t, lab, at, ls) in use.items():
        g = T[T.scheme == s]
        g = g[g.guess > 0]
        ax.plot(100 * g.genuine, 100 * g.guess, ls, color=c, lw=1.2)
        p = T[(T.scheme == s) & (T.tolerance == t)].iloc[0]
        ax.plot(100 * p.genuine, max(100 * p.guess, 0.0105), m, color=c, mfc=c if p.guess else "white", ms=5, clip_on=False, zorder=4)
        ax.text(*at, lab, color=c, fontsize=7, ha="center", va="center", linespacing=0.95)
    ax.set_yscale("log"); ax.set_ylim(0.01, 100); ax.set_xlim(0, 101); ax.minorticks_off()
    ax.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01%", "0.1%", "1%", "10%", "100%"]); ax.set_xticks([0, 20, 40, 60, 80, 100], ["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.set_xlabel("Genuine pairs accepted"); ax.set_ylabel("Sessions that accept the fixed guess")
    ax.grid(color="0.93", lw=0.5); ax.set_axisbelow(True)
    fig.savefig(FIG / "tolerance.pdf"); plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    pkl = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/user/data/offline.pkl")
    guesses()
    tolerance()
    cost()
    sessions()
    nfc()
    if pkl.exists():
        offline(pkl)
    else:
        print("no offline-attack pickle: figures/offline.pdf left as it is")
