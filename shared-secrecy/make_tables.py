"""Write the paper's LaTeX tables from results/*.csv (tab_datasets.tex and tab_measures.tex are written by hand)."""
from pathlib import Path

import numpy as np
import pandas as pd

import cross_scheme as cs

import theory as th

HERE = Path(__file__).resolve().parent
R, P = str(HERE / "results") + "/", str(HERE / "paper") + "/"
NAMES = dict(acc_v="Vert.\\ accel.", acc_h="Horiz.\\ accel.", gyr="Yaw rate", bar="Pressure", fused="Fused")
EXPS = ["exp-5_adv", "exp-3_adv"]
PUB = dict(acc_v="0.43", acc_h="0.19", gyr="$<$0.05", bar="$<$0.05", fused="0.33")          # FastZIP paper, Section 6.5 and Figure 10


def pct(x):
    return "0" if x == 0 else f"{100 * x:.1f}" if x >= .00995 else f"{100 * x:.2f}" if x >= .001 else f"{100 * x:.3f}"


def fastzip():
    """Per-chunk acceptance, min-entropy and offline guessing."""
    S = pd.read_csv(R + "fastzip_fingerprints.csv")
    F = pd.read_csv(R + "following_car.csv")
    C = pd.read_csv(R + "commitment_cost.csv")
    O = pd.read_csv(R + "offline_guessing.csv")
    G = pd.read_csv(R + "guess_seeds.csv")
    T = pd.read_csv(R + "genuine.csv")
    big = lambda x: f"{x:,}".replace(",", "{,}")
    n = F[F.exp.isin(EXPS)].chunks
    L = [r"\begin{table*}[t]", r"\centering",
         r"\caption{Per-chunk acceptance of FastZIP's fingerprints and the cost of guessing fuzzy commitments built on them, for experiments 5 and 3 after training on the other. A row covers " + big(n.min()) + "--" + big(n.max()) + r" chunks of 10\,s (20\,s for pressure). \emph{Genuine}: a co-located phone, with every pair of chunks aligned as in the authors' evaluation; \emph{Replay}: a random fingerprint from the other experiment; \emph{1 guess}: the best fixed fingerprint; \emph{Follow}: the following car. Min-entropy is in bits per bit, as published and as measured here. Fuzzy commitment: length; min-entropy at our measured rate; $-\log_2$ of the probability that a uniformly random guess and the best fixed guess open it; median $\log_2$ of guesses; and share opened within $2^{60}$. FastZIP itself uses a fuzzy PAKE, to which the last six columns do not apply.}",
         r"\label{tab:fastzip}", r"\footnotesize\setlength{\tabcolsep}{3.8pt}", r"\begin{tabular}{@{}llrrrrrrrrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{4}{c}{Acceptance (\%)} & \multicolumn{2}{c}{Min-entropy} & \multicolumn{6}{c}{Fuzzy commitment (bits)} \\ \cmidrule(lr){3-6}\cmidrule(lr){7-8}\cmidrule(l){9-14}",
         r"Fingerprint & Exp. & Genuine & Replay & 1 guess & Follow & \cite{fastzip} & Here & Length & Min-ent. & Uniform & 1 guess & Median & $\le2^{60}$ \\ \midrule"]
    for m in NAMES:
        for e in EXPS:
            s, f, c, o, g, q = (D[(D.exp == e) & (D["mod"] == m)].iloc[0] for D in (S, F, C, O, G, T))
            one = e == EXPS[0]
            ent = f"{PUB[m]} & {c.h_ours:.{2 if c.h_ours > .1 else 3}f}" if one else " & "
            L.append(f"{NAMES[m] if one else ''} & {e[4]} & {100 * q.genuine:.0f} & {pct(s.replay)} & {g.chunk:.1f} & {100 * f.follow:.1f} & {ent} & "
                     f"{int(c.bits)} & {c.min_entropy:.0f} & {c.uniform:.1f} & {c.one_guess:.1f} & {c['median']:.1f} & {100 * o.open60:.0f}\\% \\\\")
        if m != "fused":
            L.append(r"\addlinespace[1pt]")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(P + "tab_fastzip.tex", "w").write("\n".join(L) + "\n")


def sessions():
    """One submitted string against a whole FastZIP session."""
    S = pd.read_csv(R + "fastzip_sessions.csv")
    base = dict(acc_v=6, acc_h=5, gyr=4, bar=5, fused=2)
    L = [r"\begin{table*}[t]", r"\centering",
         r"\caption{One string submitted to a FastZIP session. The string is as long as the FastZIP paper requires (\emph{Req.}), rounded up to whole chunks. \emph{Accepted}: within the error tolerance. \emph{Close}: within twice the tolerance, where the FastZIP paper considers the key open to an offline search. Values are percentages of sessions, except that \emph{Uniform} gives $\log_2$ of the probability for a guess at uniformly random bits. \emph{Guess}: one fixed string chosen on the other experiment (number of sessions in parentheses). \emph{Follow}: the following car. \emph{Cabin}: another phone in the same car, whose chunks are not aligned to those of the session.}",
         r"\label{tab:sessions}", r"\footnotesize\setlength{\tabcolsep}{4.6pt}", r"\begin{tabular}{@{}llrrrrrrrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{Bits} & & \multicolumn{4}{c}{Accepted (\%)} & \multicolumn{4}{c}{Close (\%)} \\ \cmidrule(lr){3-4}\cmidrule(lr){6-9}\cmidrule(l){10-13}",
         r"Fingerprint & Exp. & Req. & Used & Sessions & Uniform & Guess & Follow & Cabin & Uniform & Guess & Follow & Cabin \\ \midrule"]
    u = lambda x: f"$-{x:.1f}$" if x >= .05 else "0.0"
    g = lambda p, k: f"{pct(p)} ({int(k)})"
    for mult in (1,):
        for m in NAMES:
            for e in EXPS:
                r = S[(S.exp == e) & (S["mod"] == m) & (S.chunks == mult * base[m])].iloc[0]
                L.append(f"{NAMES[m] if e == EXPS[0] else ''} & {e[4]} & {int(r.paper_bits)} & {int(r.bits)} & {int(r.sessions)} & "
                         f"{u(r.accept_uniform)} & {g(r.accept_guess, r.accept_guess_n)} & {pct(r.accept_follow)} & {100 * r.accept_cabin:.0f} & "
                         f"{u(r.close_uniform)} & {g(r.close_guess, r.close_guess_n)} & {pct(r.close_follow)} & {100 * r.close_cabin:.0f} \\\\")
            if m != "fused":
                L.append(r"\addlinespace[1pt]")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(P + "tab_sessions.tex", "w").write("\n".join(L) + "\n")


def one_guess():
    """The best fixed guess against every scheme."""
    D = cs.rows()
    L = [r"\begin{table*}[t]", r"\centering",
         r"\caption{One fixed string submitted to every session of five published schemes. The string is chosen on other people, on another car or drive, or in another office. \emph{Uniform}: probability that a guess at uniformly random bits is accepted, for the length and tolerance in the row. \emph{Min-entropy}: SP~800-90B estimate per fingerprint bit, and for the whole string. \emph{Best guess}: share of sessions that accept the string, with a 95\% interval over drives, people, or sensors and days. \emph{Replay}: a random session from the same training data. \emph{Genuine}: devices that share the context (gait: head, chest, upper arm and waist; heartbeats: two leads of one recording; car motion: another phone in the cabin, not aligned per chunk). \emph{Repaired}: with the bit mapping of~\cite{bruesch20}. The heartbeat scheme weighs errors by bit position, and so has no single tolerance. Its paper gives a false-positive rate of $2.7\times10^{-9}$ ($2^{-28.5}$).}",
         r"\label{tab:guess}", r"\footnotesize\setlength{\tabcolsep}{4.2pt}", r"\begin{tabular}{@{}llrrrrrrrrrr@{}}", r"\toprule",
         r" & & & & Uniform & \multicolumn{2}{c}{Min-entropy (bits)} & & \multicolumn{4}{c}{Accepted (\%)} \\ \cmidrule(lr){6-7}\cmidrule(l){9-12}",
         r"Context & Variant & Bits & Errors & ($\log_2$) & Per bit & String & Sessions & Best guess & 95\% interval & Replay & Genuine \\ \midrule"]
    prev = None
    for _, r in D.iterrows():
        k = r.scheme.split("~")[0]
        if prev and k != prev:
            L.append(r"\addlinespace[2pt]")
        ci = f"{pct(r.lo)}--{pct(r.hi)}" if r.accepted else "--"
        n = f"{int(r.sessions):,}".replace(",", "{,}")
        a = f"{int(r.accepted):,}".replace(",", "{,}")
        rep = "0" if r.replay == 0 else (pct(r.replay) if r.replay >= 5e-5 else f"{100 * r.replay:.4f}")
        L.append(f"{r.scheme if k != prev else ''} & {r.variant} & {r.bits} & {'--' if np.isnan(r.tolerance) else int(r.tolerance)} & $-{-r.log2_uniform:.1f}$ & "
                 f"{r.h:.2g} & {r.h_bits:.1f} & {n} & {pct(r.rate)} ({a}) & {ci} & {rep} & {100 * r.genuine:.0f} \\\\")
        prev = k
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(P + "tab_guess.tex", "w").write("\n".join(L) + "\n")


def refuse():
    """A device that refuses fingerprints which a common guess would open."""
    B = pd.read_csv(R + "blocklist.csv")
    K = (1, 10, 100)
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Refusing fingerprints that any of the $K$ most successful guesses would open. \emph{Ref.}: share of sessions refused. \emph{Next}: share of the remaining sessions that accept the attacker's best other guess. All values are percentages; the list and the guesses come from the training data. For pressure, the search is over whole sessions rather than chunks, hence the small difference from \cref{tab:guess}.}",
         r"\label{tab:refuse}", r"\footnotesize\setlength{\tabcolsep}{3.4pt}", r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
         r" & No list & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{$K={k}$}}" for k in K) + r" \\ \cmidrule(lr){2-2}\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
         r"Context & Guess" + r" & Ref. & Next" * 3 + r" \\ \midrule"]
    for s in ("Gait, 32 bits", "Gait, 128 bits", "Heartbeats", "Pressure", "Office light"):
        b = B[B.scheme == s].set_index("K")
        L.append(f"{s} & {pct(b.rate[0])} & " + " & ".join(f"{pct(b.refused[k])} & {pct(b.rate[k])}" for k in K) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(P + "tab_refuse.tex", "w").write("\n".join(L) + "\n")


def nfc():
    """Equal error rates of the NFC classifiers beside the lowest false-accept rate."""
    N = pd.read_csv(R + "nfc_budgets.csv")
    J = pd.read_csv(R + "nfc_joint.csv")
    U = pd.read_csv(R + "nfc_uncertainty.csv").set_index("sensor")
    nm = dict(MagneticField="Magnetometer", Light="Light", LinearAcceleration="Linear accel.", RotationVector="Rotation vector",
              Accelerometer="Accelerometer", Gyroscope="Gyroscope", Gravity="Gravity")
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{NFC proximity checks. \emph{EER}: equal error rate of the cross-validated classifier against taps recorded in another transaction (\emph{Replay}) and against the relay's remote device, averaged over 20 fold assignments. \emph{Lowest FAR}: the least that any check on the same features could accept at a true-accept rate of 95\%, from~\eqref{eq:far} and the estimated mutual information, $I$ ($\pm$ one standard error).}",
         r"\label{tab:nfc}", r"\footnotesize\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{EER (\%)} & $I$ & Lowest \\ \cmidrule(lr){3-4}",
         r"Sensor & Taps & Replay & Remote & (bits) & FAR (\%) \\ \midrule"]
    best = N.loc[N.groupby("sensor").I.idxmax()].sort_values("I", ascending=False)
    row = lambda n, k, v, I, f: f"{n} & {k} & {100 * v.eer:.0f} & {100 * v.eer_remote:.0f} & {I:.2f} $\\pm$ {v.I_se:.2f} & {100 * f:.0f} \\\\"
    for _, r in best.iterrows():
        L.append(row(nm[r.sensor], r.n, U.loc[r.sensor], r.I, r.floor_far_at_95))
    r = J[J.level == "all"].iloc[0]
    L.append(row("All seven", r.n, U.loc["all7"], r.gc, th.floor_exact(r.gc, .05)))
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(P + "tab_nfc.tex", "w").write("\n".join(L) + "\n")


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


def reimplementation():
    """The FastZIP authors' code beside our re-implementation."""
    D = {}
    for c, d in (("theirs", R), ("ours", R + "reimplementation/")):
        S = pd.read_csv(d + "fastzip_sessions.csv").drop_duplicates(["exp", "mod"]).set_index(["exp", "mod"])          # the shorter sessions come first
        D[c] = S, pd.read_csv(d + "commitment_cost.csv").set_index(["exp", "mod"]), pd.read_csv(d + "fastzip_fingerprints.csv").set_index(["exp", "mod"])
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{The FastZIP authors' code (\emph{Theirs}), used in the main text, and our re-implementation (\emph{Ours}) on the same recordings. The attacks and session lengths are those of \cref{tab:fastzip,tab:sessions}. Published min-entropies are from the FastZIP paper~\cite{fastzip}.}",
         r"\label{tab:authors}", r"\footnotesize\setlength{\tabcolsep}{4.2pt}", r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
         r"Min-entropy per bit & & Published & Theirs & Ours \\ \midrule"]
    for m in NAMES:
        L.append(f"{NAMES[m]} & & {PUB[m]} & " + " & ".join(f"{D[c][1].h_ours[EXPS[0], m]:.3f}" for c in D) + r" \\")
    L += [r"\midrule", r" & \multicolumn{2}{c}{Experiment 5} & \multicolumn{2}{c}{Experiment 3} \\ \cmidrule(lr){2-3}\cmidrule(l){4-5}",
          r" & Theirs & Ours & Theirs & Ours \\ \midrule"]
    row = lambda lab, k, m, col, f: L.append(f"{lab} & " + " & ".join(f(D[c][k][col][e, m]) for e in EXPS for c in D) + r" \\")
    whole = lambda x: f"{100 * x:.0f}"
    L.append(r"\multicolumn{5}{@{}l}{\emph{Co-located chunks accepted, not aligned (\%)}} \\")
    for m in NAMES:
        row(NAMES[m], 2, m, "tar", whole)
    for m, lab in (("bar", "Pressure"), ("fused", "Fused")):
        L += [r"\addlinespace[2pt]", rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{lab}, share of sessions (\%)}}}} \\"]
        for k, n in (("accept_guess", "Best guess accepted"), ("close_guess", "Best guess close"), ("accept_follow", "Following car accepted"),
                     ("close_follow", "Following car close"), ("accept_cabin", "Cabin phone accepted")):
            if (m, k) != ("fused", "accept_guess"):                                     # none in either version
                row(n, 0, m, k, whole if "cabin" in k else pct)
    L += [r"\addlinespace[2pt]", r"\multicolumn{5}{@{}l}{\emph{Fuzzy commitment, median $\log_2$ guesses}} \\"]
    for m in NAMES:
        row(NAMES[m], 1, m, "median", lambda x: f"{x:.1f}")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(P + "tab_authors.tex", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    fastzip()
    sessions()
    one_guess()
    refuse()
    reimplementation()
    nfc()
    verifier()
