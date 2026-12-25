"""
Experiments 1-2: master-context attacks on ambient-sensor proximity
verification (Gurulian et al. NFC relay dataset).

Threat model: the verifier compares its own reading (device A) with the
reading reported by the prover. The attacker controls what the prover reports
(malicious prover, or the attacker's own device in a context-based pairing
protocol) but never observes the verifier's context. It submits recorded,
physically realisable prover-side traces from *other* sessions, chosen by
greedy maximum coverage on training folds.

Verifiers:
  * single-sensor distance threshold |mean(A) - mean(B)| <= tau;
  * fused classifiers over per-sensor |delta mean| and |delta std|
    (random forest, logistic regression, and a gradient-boosted model
    constrained to be monotone decreasing in every distance).
Operating points: EER on training folds, and a strict point where 5% of
training relays are accepted.
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core  # noqa: E402

warnings.filterwarnings("ignore")
KS = (1, 2, 3, 5, 10)


def _means(df, col):
    return np.array([np.nanmean(x) for x in df[col]])


def single_sensor(relay, sensor, op="far5", far=0.05, seed=0):
    df = relay[sensor]
    mA, mG, mR = _means(df, "A"), _means(df, "Bg"), _means(df, "Br")
    ok = ~(np.isnan(mA) | np.isnan(mG) | np.isnan(mR))
    mA, mG, mR = mA[ok], mG[ok], mR[ok]
    n = len(mA)
    folds = np.random.default_rng(seed).permutation(n) % 5
    gen, rel, att = [], [], {k: [] for k in KS}
    for f in range(5):
        tr, te = folds != f, folds == f
        if op == "far5":
            tau = np.quantile(np.abs(mA[tr] - mR[tr]), far)
        else:
            tau = core.eer_threshold(np.abs(mA[tr] - mG[tr]), np.abs(mA[tr] - mR[tr]))
        cand = np.concatenate([mG[tr], mR[tr]])
        order = core.greedy_cover(np.abs(mA[tr][:, None] - cand) <= tau, max(KS))
        sc, _ = core.success_curve(np.abs(mA[te][:, None] - cand) <= tau, order, KS)
        gen += list(np.abs(mA[te] - mG[te]) <= tau)
        rel += list(np.abs(mA[te] - mR[te]) <= tau)
        for k in KS:
            att[k] += [sc[k]] * int(te.sum())
    out = dict(verifier=sensor, operating_point=op, n=n,
               TAR=np.mean(gen), FAR_relay=np.mean(rel))
    out.update({f"master_k{k}": np.mean(v) for k, v in att.items()})
    return out


def _make(name):
    if name == "rf":
        return RandomForestClassifier(300, min_samples_leaf=2, random_state=0, n_jobs=4)
    if name == "gbm_monotone":
        return HistGradientBoostingClassifier(monotonic_cst=[-1] * 14, random_state=0)
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    raise ValueError(name)


def fused(relay, name, op="far5", far=0.05, seed=1):
    S = core.RELAY_SENSORS
    ids = sorted(set.intersection(*[set(v.index[v.index.str.startswith("ALL_SEN")])
                                    for v in relay.values()]))

    def ms(col):
        return np.stack([np.stack([[np.nanmean(x), np.nanstd(x)]
                                   for x in relay[s].loc[ids, col]]) for s in S], 1)

    FA, FG, FR = ms("A"), ms("Bg"), ms("Br")
    pf = lambda a, b: np.log1p(np.abs(a - b).reshape(len(a), -1))  # noqa: E731
    n = len(ids)
    folds = np.random.default_rng(seed).permutation(n) % 5
    gen, rel, att = [], [], {k: [] for k in KS}
    for f in range(5):
        tr, te = folds != f, folds == f
        Xtr = np.vstack([pf(FA[tr], FG[tr]), pf(FA[tr], FR[tr])])
        ytr = np.r_[np.ones(tr.sum()), np.zeros(tr.sum())]
        clf = _make(name)
        p = cross_val_predict(clf, Xtr, ytr, cv=5, method="predict_proba")[:, 1]
        if op == "far5":
            thr = np.quantile(p[ytr == 0], 1 - far, method="higher") + 1e-12
        else:
            thr = 1 - core.eer_threshold(1 - p[ytr == 1], 1 - p[ytr == 0])
        clf.fit(Xtr, ytr)
        cand = np.concatenate([FG[tr], FR[tr]])

        def accm(A):
            F = np.log1p(np.abs(A[:, None] - cand[None]).reshape(len(A) * len(cand), -1))
            return (clf.predict_proba(F)[:, 1] >= thr).reshape(len(A), len(cand))

        order = core.greedy_cover(accm(FA[tr]), max(KS))
        sc, _ = core.success_curve(accm(FA[te]), order, KS)
        gen += list(clf.predict_proba(pf(FA[te], FG[te]))[:, 1] >= thr)
        rel += list(clf.predict_proba(pf(FA[te], FR[te]))[:, 1] >= thr)
        for k in KS:
            att[k] += [sc[k]] * int(te.sum())
    out = dict(verifier=f"fused-{name}", operating_point=op, n=n,
               TAR=np.mean(gen), FAR_relay=np.mean(rel))
    out.update({f"master_k{k}": np.mean(v) for k, v in att.items()})
    return out


def run(relay_dir, out_dir):
    relay = core.load_relay(relay_dir)
    rows = []
    for op in ("far5", "eer"):
        rows += [single_sensor(relay, s, op) for s in core.RELAY_SENSORS]
        rows += [fused(relay, m, op) for m in ("rf", "logreg", "gbm_monotone")]
    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "e12_relay_master_contexts.csv"), index=False)
    return df


if __name__ == "__main__":
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print(run(os.path.join(repo, "datasets", "relay"),
              os.path.join(repo, "attack", "results")).round(3).to_string(index=False))
