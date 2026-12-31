"""Likelihood-ratio verifier on FastZIP. Genuine pairs, recordings of another trip and
the following car with an oracle time shift; prior over coherence fitted on another trip."""
import numpy as np

import fastzip_data as fd
import fingerprint_attacks as fa
import verifier as vf

E = ["exp-5_adv", "exp-3_adv"]
CARS, PAIRS = fd.CAR, fa.PAIRS
FPAIRS = [(i, c, k) for c in (0, 1) for i in CARS[c] for k in range(5)]
RPAIRS = ((0, 1), (6, 8), (3, 4), (9, 7))


def features(npz, e, dur=10, lines=0., **kw):
    A, G, _, _ = fd.load(npz, e)
    V = fd.vertical(A)
    gz = G[:, :, 2].astype(float)
    st = np.arange(0, len(V) // 100 - 40, dur)
    d = {nm: vf.coeffs(x, st, dur=dur, lines=lines, **kw) for nm, x in (("acc_v", V), ("gyr", gz))}
    fol = {}
    for c in (0, 1):
        lg, q = fd.follow_lags(V, gz, CARS[c][2], CARS[1 - c][2])
        li = np.minimum(st // 20, len(lg) - 1)
        i0 = np.round((st + lg[li] / 100.) * 100).astype(int)
        for nm, x in (("acc_v", V), ("gyr", gz)):
            y = x[:, CARS[1 - c]]
            W = y[np.clip(i0[:, None] + np.arange(100 * dur), 0, len(y) - 1)]
            z = W.transpose(2, 0, 1).reshape(5, -1).T
            fol[c, nm] = vf.coeffs(z, np.arange(len(st)) * dur, dur=dur, lines=lines, **kw)[0]
        fol[c, "q"] = q[li]
    return d, fol, st


def evaluate(npz, e, nm, step=2, kind="phase", lags=(-.02, -.01, 0., .01, .02), lines=0., **kw):
    """Chunk scores per residual lag: genuine (lags, pairs, n), following (lags, 50, n),
    replay (lags, 4, n/step, m)."""
    d, fol, st = features(npz, e, lines=lines, **kw)
    o, _, so = features(npz, [x for x in E if x != e][0], lines=lines, **kw)
    f0 = d[nm][1]
    b = vf.bands(f0)
    C, Co = d[nm][0], o[nm][0]
    if kind == "phase":
        llr = lambda X, Y, paired=False, lag=0.: vf.phase_llr(X, Y, b, f0, lag, paired)
    else:
        llr = lambda X, Y, paired=False, lag=0.: vf.band_llr(X, Y, b, paired)
        lags = (0.,)
    # the verifier takes the best of len(lags) residual lags: at most log2(len(lags)) bits
    sc = lambda X, Y, paired=False: np.stack([vf.score(llr(X, Y, paired, l), pr) for l in lags]).astype(np.float32)
    mo = o["acc_v"][2] > .02
    Lt = np.concatenate([llr(Co[i], Co[j], True)[mo[i]][::4] for i, j in PAIRS])
    pr = vf.fit_prior(Lt)
    g = np.stack([sc(C[i], C[j], True) for i, j in PAIRS], 1)
    f = np.stack([sc(C[i], fol[c, nm][k], True) for i, c, k in FPAIRS], 1)
    r = []
    for i, j in RPAIRS:
        x = C[i][::step]
        r.append(np.concatenate([sc(x[a:a + 40], Co[j]) for a in range(0, len(x), 40)], 1))
    return dict(exp=e, sensor=nm, st=st, gen=g, fol=f, rep=np.stack(r, 1), rms=d["acc_v"][2], rms_other=o["acc_v"][2],
                q=np.array([fol[c, "q"] for c in (0, 1)]), step=step, prior=pr, kind=kind, lags=lags, lines=lines)
