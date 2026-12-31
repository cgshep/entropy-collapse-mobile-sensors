"""Write the paper's LaTeX tables from results/*.csv and the attack files (tab_datasets.tex is written by hand)."""
import pickle

import numpy as np
import pandas as pd

import theory as th

R = "/home/user/entropy-collapse-mobile-sensors/shared-secrecy/results/"
P = "/home/user/entropy-collapse-mobile-sensors/shared-secrecy/paper/"


def rng_(v, fmt="{:.0f}"):
    lo, hi = np.min(v), np.max(v)
    a, b = fmt.format(lo), fmt.format(hi)
    return a if a == b else f"{a}--{b}"


m4 = lambda x: f"{0.0 if abs(x) < 5e-5 else x:.4f}".replace("-", "$-$")


def budgets():
    C = pd.read_csv(R + "car_budgets.csv")
    N = pd.read_csv(R + "nfc_budgets.csv")
    J = pd.read_csv(R + "nfc_joint.csv")
    O = pd.read_csv(R + "office_summary.csv")
    Bb = pd.read_csv(R + "bar_budget.csv")
    U = pd.read_csv(R + "nfc_uncertainty.csv").set_index("sensor")
    L = [r"\begin{table*}[t]", r"\centering", r"\caption{Information shared by co-located devices. Cars: mean over 60\,s windows, given as the range over six recordings (three experiments, two cars each); each adversary column reports what \emph{remains} given that adversary. NFC: bits per 500\,ms tap for the best of three feature sets, $\pm$ one standard error, with the lowest false-accept rate (FAR) that \eqref{eq:far} permits for a check that accepts 95\% of genuine taps, and its 95\% interval. Offices: median over hourly windows in working hours (Monday to Friday, 08:00--19:00); the last column pools nights and the weekend.}",
         r"\label{tab:shared}", r"\footnotesize", r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule"]
    L.append(r"\multicolumn{6}{@{}l}{\textbf{Cars} (bits/s)} \\")
    L.append(r"Signal & & No adversary & Following car (5 phones) & Third cabin phone & Cross-sensor app \\ \midrule")
    names = dict(acc3="Acceleration, 3 axes", acc_v="Vertical acceleration", gyr3="Rotation rate, 3 axes", gyr_z="Yaw rate")
    for s in ["acc3", "acc_v", "gyr3", "gyr_z"]:
        g = C[C.signal == s].pivot_table(index=["exp", "car"], columns="eve", values="mean")
        L.append(f"{names[s]} & & {rng_(g['none'], '{:.1f}')} & {rng_(g['follow5'], '{:.1f}')} & {rng_(g['cabin'], '{:.1f}')} & {rng_(g['crossmod'], '{:.1f}')} \\\\")
    L.append(f"Barometric altitude$^\\ast$ & & {rng_(Bb['none'], '{:.2f}')} & -- & {rng_(Bb['cabin'], '{:.2f}')} & -- \\\\")
    L.append(r"\midrule")
    L.append(r"\multicolumn{6}{@{}l}{\textbf{NFC taps} (bits per tap)} \\")
    L.append(r"Sensor & $n$ & Terminal--card & Terminal--remote & Lowest FAR at 95\% TAR & 95\% interval \\ \midrule")
    nm = dict(MagneticField="Magnetometer", Light="Light", LinearAcceleration="Linear acceleration", RotationVector="Rotation vector",
              Accelerometer="Accelerometer", Gyroscope="Gyroscope", Gravity="Gravity")
    best = N.loc[N.groupby("sensor").I.idxmax()].sort_values("I", ascending=False)
    for _, r in best.iterrows():
        rem = N[N.sensor == r.sensor].gc_remote.max()
        L.append(f"{nm[r.sensor]} & {r.n} & {r.I:.2f} $\\pm$ {U.I_se[r.sensor]:.2f} & {rem:.2f} & {r.floor_far_at_95:.2f} & {U.bound_lo[r.sensor]:.2f}--{U.bound_hi[r.sensor]:.2f} \\\\")
    for _, r in J.iterrows():
        I = max(r.gc, 0)
        rem = f"{r.gc_remote:.2f}" if not np.isnan(r.gc_remote) else "--"
        k = 14 if r.level == "ms" else 35
        u = U.loc["all7_14" if k == 14 else "all7"]
        L.append(f"All seven ({k} features) & {r.n} & {I:.2f} $\\pm$ {u.I_se:.2f} & {rem} & {th.floor_exact(I, .05):.2f} & {u.bound_lo:.2f}--{u.bound_hi:.2f} \\\\")
    L.append(r"\midrule")
    L.append(r"\multicolumn{6}{@{}l}{\textbf{Offices} (bits/s, working hours)} \\")
    L.append(r"Sensor & & Same room & Given adjacent room & Interquartile range & Off-hours median \\ \midrule")
    on = dict(lux="Light", bar="Pressure", hum="Humidity", tmp="Temperature")
    for s in ["lux", "bar", "hum", "tmp"]:
        d = O[(O.sensor == s) & (O.period == "work")].iloc[0]
        n = O[(O.sensor == s) & (O.period == "off")].iloc[0]
        L.append(f"{on[s]} & & {m4(d['median'])} & {m4(d.adjacent_median)} & {m4(d.q25)}--{m4(d.q75)} & {m4(n['median'])} \\\\")
    nul = O[O.period == "work"].null_median.median()
    L.append(f"Time-shifted pairs (null) & & {m4(nul)} & & & \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\\[2pt]{\scriptsize $^\ast$Two phones per car, 300\,s windows, experiments 3 and 5 only.}", r"\end{table*}"]
    open(P + "tab_shared.tex", "w").write("\n".join(L) + "\n")
    d = O[(O.sensor == "bar") & (O.period == "work")].iloc[0]["median"], O[(O.sensor == "lux") & (O.period == "work")].iloc[0]["median"]
    return dict(ttkbar=th.time_to_key(d[0]) / 3600, ttklux=th.time_to_key(d[1]) / 60)


def fastzip():
    S = pd.read_csv(R + "fastzip_fingerprints.csv")
    I = pd.read_csv(R + "fingerprint_information.csv")
    F = pd.read_csv(R + "following_car.csv")
    off = pickle.load(open("/home/user/data/offline.pkl", "rb"))
    M = pd.read_csv(R + "fused_masters_1024.csv")
    rows = []
    for r in off:
        g = r["guesses"]
        rows.append(dict(exp=r["exp"], mod=r["scheme"], commit_bits=r["bits"], errors=r["errors"], runs=r["runs"], legit=r["legit"],
                         uniform=r["nominal"], median=np.median(g), q10=np.quantile(g, .1), q90=np.quantile(g, .9),
                         open40=(g <= 40).mean(), open60=(g <= 60).mean(), open80=(g <= 80).mean(), never=np.isinf(g).mean()))
    Off = pd.DataFrame(rows)
    Off.to_csv(R + "offline_guessing.csv", index=False)
    names = dict(acc_v="Vert.\\ accel.", acc_h="Horiz.\\ accel.", gyr="Yaw rate", bar="Pressure", fused="Fused")
    pct = lambda x: f"{100 * x:.1f}" if x >= .001 else f"{100 * x:.3f}"
    L = [r"\begin{table*}[t]", r"\centering",
         r"\caption{Attacks on FastZIP's fingerprints as re-implemented here, tested on experiments 5 and 3 after training on the other. Acceptance is per 10\,s chunk (20\,s for pressure), over 2{,}159--11{,}505 fingerprints per row. \emph{Replay}: a fingerprint from the other trip; \emph{1 guess}: the best master fingerprint (the first of 1{,}024 for the fused one); \emph{Follow}: the following car with an oracle time shift. Information is in bits per chunk, from held-out code lengths: $H$ of one phone's fingerprint, $I$ shared with a co-located phone, and $I$ given the following car ($|$F) or a third cabin phone ($|$C). Fuzzy commitment: string length in bits, $\log_2$ of the expected number of uniformly random guesses, and, for our attack, the median $\log_2$ of guesses and the share opened within $2^{60}$. FastZIP itself uses a fuzzy PAKE, to which the last four columns do not apply.}",
         r"\label{tab:fastzip}", r"\footnotesize\setlength{\tabcolsep}{3.6pt}", r"\begin{tabular}{@{}llrrrrrrrrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{4}{c}{Acceptance (\%)} & \multicolumn{4}{c}{Information (bits)} & \multicolumn{4}{c}{Fuzzy commitment} \\ \cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(l){11-14}",
         r"Fingerprint & Exp. & Genuine & Replay & 1 guess & Follow & $H$ & $I$ & $I|$F & $I|$C & Bits & Uniform & Median & $\le2^{60}$ \\ \midrule"]
    for m in ["acc_v", "acc_h", "gyr", "bar", "fused"]:
        for e in ["exp-5_adv", "exp-3_adv"]:
            s = S[(S.exp == e) & (S["mod"] == m)].iloc[0]
            f = F[(F.exp == e) & (F["mod"] == m)].iloc[0]
            o = Off[(Off.exp == e) & (Off["mod"] == m)].iloc[0]
            g1 = M[e].iloc[0] if m == "fused" else s.g1
            if m == "fused":
                info = "-- & -- & -- & --"
            else:
                i = I[(I.exp == e) & (I["mod"] == m)].iloc[0]
                info = f"{i.H:.1f} & {i.I:.1f} & {i.I_E:.1f} & {i.I_C:.1f}"
            lab = names[m] if e == "exp-5_adv" else ""
            L.append(f"{lab} & {e[4]} & {100 * s.tar:.0f} & {pct(s.replay)} & {pct(g1)} & {100 * f.follow:.1f} & {info} & {int(o.commit_bits)} & {o.uniform:.1f} & {o['median']:.1f} & {100 * o.open60:.0f}\\% \\\\")
        if m != "fused":
            L.append(r"\addlinespace[1pt]")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(P + "tab_fastzip.tex", "w").write("\n".join(L) + "\n")
    return Off


def validation():
    V = pd.read_csv(R + "estimator_validation.csv")
    inn = ["gauss", "laplace", "binary"]
    err = 100 * V.rel_err.abs().max()
    L = [r"\begin{table}[tb]", r"\centering",
         r"\caption{Estimator validation on $X=S+N_A$ and $Y=S+N_B$, where $S$ is an AR(2) process driven by Gaussian, Laplace or binary innovations. "
         r"Rates are in bits/s, and estimates are the mean $\pm$ standard deviation over twenty 60\,s windows. "
         f"Every mean lies within {err:.1f}\\% of the exact second-order rate, which equals the shared information for Gaussian innovations, and pairing windows of $X$ and $Y$ taken 10 windows apart gives means between "
         f"${V.null_mean.min():+.2f}$ and ${V.null_mean.max():+.2f}$ bits/s.}}",
         r"\label{tab:validation}", r"\footnotesize", r"\begin{tabular}{@{}rrrrr@{}}", r"\toprule",
         r"SNR & Exact & Gaussian & Laplace & Binary \\ \midrule"]
    for snr, g in V.groupby("snr", sort=True):
        g = g.set_index("innovations")
        cells = [f"{g.loc[i, 'est_mean']:.2f} $\\pm$ {g.loc[i, 'est_sd']:.2f}" for i in inn]
        L.append(f"{snr:g} & {g['true'].iloc[0]:.2f} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(P + "tab_validation.tex", "w").write("\n".join(L) + "\n")


def sci(x, n):
    if n == 0:
        return "0"
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\cdot10^{{{int(e)}}}$"


def rp(x):
    return "0" if x.replay_n == 0 else f"{sci(x.replay, x.replay_n)} ({int(x.replay_n)})"


def verifier():
    V = pd.concat([pd.read_csv(R + "verifier_windows.csv"), pd.read_csv(R + "verifier_windows_hf.csv")])
    names = {"acc_v": "Vert.\\ accel., 0.3--45\\,Hz", "acc_v_hf": "Vert.\\ accel., 4--45\\,Hz", "gyr": "Yaw rate, 0.3--45\\,Hz"}
    L = [r"\begin{table*}[t]", r"\centering",
         r"\caption{The phase-only verifier on experiments 5 and 3, with its prior fitted on the other. A window sums the scores of $k$ chunks of 10\,s spaced 20\,s apart and takes the best of five residual lags. \emph{Replay} pairs a window with every window of the other experiment's recordings (number accepted in parentheses). If the verifier's assumption held, its rate could not exceed $5\cdot2^{-\gamma}$, i.e.\ $4.8\cdot10^{-6}$ at $\gamma=20$ and $4.7\cdot10^{-9}$ at $\gamma=30$. \emph{Follow}: the following car with an oracle time shift.}",
         r"\label{tab:verifier}", r"\footnotesize", r"\begin{tabular}{@{}llrrrrrrrr@{}}", r"\toprule",
         r" & & & Median & \multicolumn{2}{c}{Genuine (\%)} & \multicolumn{2}{c}{Replay} & \multicolumn{2}{c}{Follow (\%)} \\ \cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-10}",
         r"Signal & Exp. & $k$ & bits & $\gamma=20$ & $\gamma=30$ & $\gamma=20$ & $\gamma=30$ & $\gamma=20$ & $\gamma=30$ \\ \midrule"]
    for s in ["acc_v", "acc_v_hf", "gyr"]:
        first = True
        for e in ["exp-5_adv", "exp-3_adv"]:
            for k in (1, 6):
                d = V[(V.sensor == s) & (V.exp == e) & (V.k == k)].set_index("gamma")
                if d.empty:
                    continue
                a, b = d.loc[20], d.loc[30]
                lab = names[s] if first else ""
                first = False
                L.append(f"{lab} & {e[4]} & {k} & {a.gen_median:.0f} & {100 * a.tar:.1f} & {100 * b.tar:.1f} & {rp(a)} & {rp(b)} & {100 * a.follow:.1f} & {100 * b.follow:.1f} \\\\")
        if s != "gyr":
            L.append(r"\addlinespace[2pt]")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(P + "tab_verifier.tex", "w").write("\n".join(L) + "\n")
