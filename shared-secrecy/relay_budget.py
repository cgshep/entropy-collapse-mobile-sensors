"""Budget of the 500 ms NFC tap recordings (Gurulian et al. relay data)."""
import glob
import os

import numpy as np
import pandas as pd
from scipy.special import digamma
from scipy.stats import norm, rankdata
from sklearn.ensemble import HistGradientBoostingClassifier

SENSORS = ["Accelerometer", "Gravity", "Gyroscope", "Light",
           "LinearAcceleration", "MagneticField", "RotationVector"]


def load(d):
    """{sensor: DataFrame(index=shared_id, columns=A,B,R)} of cleaned traces.
    A: terminal, B: co-located device, R: remote device. Trailing zero padding is
    dropped; for vector-magnitude sensors an exact zero marks a missing sample."""
    out = {}
    for s in SENSORS:
        x = pd.read_csv(os.path.join(d, s + ".csv"))
        c = [k for k in x.columns if k.endswith("ms")]
        rows = {}
        for sid, g in x.groupby("shared_id", sort=False):
            if len(g) != 4:
                continue
            v = [_clean(r, s) for r in g[c].to_numpy(float)]
            if min(len(v[0]), len(v[1]), len(v[3])) < 5:
                continue
            rows[sid] = dict(A=v[0], B=v[1], R=v[3])
        out[s] = pd.DataFrame.from_dict(rows, orient="index")
    return out


def _clean(x, s):
    if s == "Light":
        nz = np.flatnonzero(x)
        return x[:nz[-1] + 1] if len(nz) else x[:1]
    return x[x != 0]


def feats(col, level="ms"):
    """Per-trace features: mean, log-std, and three contrasts of quarter means."""
    F = []
    for x in col:
        q = [s.mean() for s in np.array_split(x, 4)]
        F.append([x.mean(), np.log(x.std() + 1e-6), q[3] - q[0], q[1] - q[2], q[0] - q[1]])
    F = np.array(F)
    return F[:, :1] if level == "m" else F[:, :2] if level == "ms" else F


def gauss_scores(F, rng):
    F = F + 1e-9 * F.std(0) * rng.standard_normal(F.shape)
    return np.column_stack([norm.ppf((rankdata(f) - .5) / len(f)) for f in F.T])


def gc_mi(X, Y):
    """Gaussian-copula MI in bits, bias-corrected (real Wishart log-det)."""
    n, p, q = len(X), X.shape[1], Y.shape[1]
    R = np.cov(np.hstack([X, Y]).T)
    ld = lambda M: np.linalg.slogdet(np.atleast_2d(M))[1]
    b = lambda k: digamma((n - 1 - np.arange(k)) / 2).sum() + k * np.log(2 / (n - 1))
    v = ld(R[:p, :p]) + ld(R[p:, p:]) - ld(R) - (b(p) + b(q) - b(p + q))
    return v / 2 / np.log(2)


def ksg_mi(X, Y, k=5):
    """Kraskov-Stoegbauer-Grassberger estimator 1, in bits, maximum norm."""
    n = len(X)
    dx = np.abs(X[:, None] - X[None]).max(-1)
    dy = np.abs(Y[:, None] - Y[None]).max(-1)
    d = np.maximum(dx, dy)
    np.fill_diagonal(d, np.inf)
    r = np.sort(d, 1)[:, k - 1:k]
    nx, ny = (dx < r).sum(1), (dy < r).sum(1)            # includes the point itself
    return (digamma(k) + digamma(n) - np.mean(digamma(nx) + digamma(ny))) / np.log(2)


# --- verifiers -----------------------------------------------------------------------

def pair_design(FA, FB):
    return np.hstack([FA, FB, np.abs(FA - FB)])


def eer(genuine, false):
    """Equal error rate: where the false-reject and false-accept rates cross."""
    t = np.unique(np.r_[genuine, false])
    frr = np.searchsorted(np.sort(genuine), t, 'left') / len(genuine)
    far = 1 - np.searchsorted(np.sort(false), t, 'left') / len(false)
    i = np.abs(frr - far).argmin()
    return (frr[i] + far[i]) / 2


def crossval_verifier(FA, FB, FR, rng, folds=10, nneg=20, tar=0.95, per_tap=False, with_eer=False):
    """Gradient-boosted pair classifier, cross-validated over taps.
    Returns the acceptance rate, at the threshold that accepts a share `tar` of genuine
    taps, of (i) a random recorded context, (ii) the best single recorded context chosen
    on training taps, (iii) the remote device of the same relay; plus the genuine rate. With per_tap, the same
    quantities for every tap instead of their means. with_eer adds the equal error rate against
    random recorded contexts (eer) and against the remote device (eer_remote)."""
    n = len(FA)
    f = rng.permutation(n) % folds
    S, B, Rm, Ms = np.zeros(n), np.zeros((n, nneg)), np.zeros(n), np.zeros(n)
    for v in range(folds):
        tr, te = np.flatnonzero(f != v), np.flatnonzero(f == v)
        neg = rng.integers(0, len(tr) - 1, (len(tr), 6))
        neg += neg >= np.arange(len(tr))[:, None]
        X = np.vstack([pair_design(FA[tr], FB[tr]), pair_design(np.repeat(FA[tr], 6, 0), FB[tr][neg.ravel()])])
        y = np.r_[np.ones(len(tr)), np.zeros(6 * len(tr))]
        m = HistGradientBoostingClassifier(max_iter=60, learning_rate=.06, max_leaf_nodes=8, min_samples_leaf=15,
                                           l2_regularization=1., random_state=0).fit(X, y)
        g = lambda P, Q: m.decision_function(pair_design(P, Q))
        S[te] = g(FA[te], FB[te])
        Rm[te] = g(FA[te], FR[te])
        q = tr[rng.integers(0, len(tr), (len(te), nneg))]
        B[te] = g(np.repeat(FA[te], nneg, 0), FB[q.ravel()]).reshape(len(te), nneg)
        # best recorded context: highest mean acceptance over training taps
        c = tr[rng.permutation(len(tr))[:120]]
        s = g(np.tile(FA[tr], (len(c), 1)), np.repeat(FB[c], len(tr), 0)).reshape(len(c), len(tr))
        thr = np.quantile(g(FA[tr], FB[tr]), 1 - tar)
        Ms[te] = g(FA[te], np.repeat(FB[c[(s >= thr).mean(1).argmax()]][None], len(te), 0))
    t = np.quantile(S, 1 - tar)
    r = dict(tar=S >= t, far=(B >= t).mean(1), master=Ms >= t, remote=Rm >= t)
    r = r if per_tap else {k: v.mean() for k, v in r.items()}
    return r | dict(eer=eer(S, B.ravel()), eer_remote=eer(S, Rm)) if with_eer else r
