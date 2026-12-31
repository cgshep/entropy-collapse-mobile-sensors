"""Window-level scores of the phase-only verifier: sums of k chunk scores spaced 20 s apart,
maximised over residual lags (a union bound of log2(#lags) bits)."""
import numpy as np


def _act(rms, thr):
    return np.asarray(rms) > thr


def windows(r, k=6, thr=.02):
    step = r["step"]
    gen, fol, rep = r["gen"].astype(np.float64), r["fol"].astype(np.float64), r["rep"].astype(np.float64)
    L, P, n = gen.shape
    act, acto = _act(r["rms"], thr), _act(r["rms_other"], thr)
    span = step * (k - 1)
    a = np.arange(n - span)
    idx = a[:, None] + step * np.arange(k)
    out = {}
    import fingerprint_attacks as fa
    g, gm = [], []
    for p, (i, j) in enumerate(fa.PAIRS):
        s = gen[:, p][:, idx].sum(-1).max(0)
        ok = (act[i][idx] & act[j][idx]).all(1)
        g.append(s[ok])
    out["gen"] = np.concatenate(g)
    import fastzip_data as fd
    FP = [(i, c, kk) for c in (0, 1) for i in fd.CAR[c] for kk in range(5)]
    f = []
    for q, (i, c, kk) in enumerate(FP):
        s = fol[:, q][:, idx].sum(-1).max(0)
        ok = act[i][idx].all(1)
        f.append(s[ok])
    out["fol"] = np.concatenate(f)
    RP = ((0, 1), (6, 8), (3, 4), (9, 7))
    nr, m = rep.shape[2], rep.shape[3]
    rr = np.arange(nr - (k - 1))
    bb = np.arange(m - span)
    rp = []
    for p, (i, j) in enumerate(RP):
        s = np.zeros((L, len(rr), len(bb)))
        for t in range(k):
            s += rep[:, p][:, rr + t][:, :, bb + step * t]
        s = s.max(0)
        okA = act[i][::step][rr[:, None] + np.arange(k)].all(1)
        okB = acto[j][bb[:, None] + step * np.arange(k)].all(1)
        rp.append(s[okA][:, okB].ravel())
    out["rep"] = np.concatenate(rp)
    out["nlags"] = L
    return out


def summary(w, gammas=(10, 20, 30, 40, 60)):
    rows = []
    for g in gammas:
        rows.append(dict(gamma=g, tar=(w["gen"] >= g).mean(), replay=(w["rep"] >= g).mean(), replay_n=int((w["rep"] >= g).sum()),
                         bound=w["nlags"] * 2.0 ** -g, follow=(w["fol"] >= g).mean()))
    return rows
