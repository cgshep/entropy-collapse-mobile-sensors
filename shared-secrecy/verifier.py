"""Likelihood-ratio context verifier on multitaper Fourier coefficients.

Each 10 s window becomes a vector of nearly independent complex coefficients that
are normalised by the window's own smoothed spectrum. Under co-location the two
vectors are correlated with some coherence in every frequency band; under any other
origin they are not. The score is log2 p(x,y)/(p(x)p(y)), averaged over the coherence."""
import numpy as np
from scipy.signal.windows import dpss

LN2 = np.log(2)


def coeffs(x, starts, fs=100, dur=10, fmin=.3, fmax=45., nw=2., ntap=3, smooth=5, lines=0., detrend=False):
    """x (T, n) -> U (n, nchunk, M) complex64 normalised coefficients, f (M,), rms (n, nchunk)."""
    N = fs * dur
    w = dpss(N, nw, ntap)
    i = np.clip(np.asarray(starts)[:, None] * fs + np.arange(N), 0, len(x) - 1)
    f = np.fft.rfftfreq(N, 1 / fs)
    keep = np.arange(0, len(f), int(2 * nw))
    keep = keep[(f[keep] >= fmin) & (f[keep] <= fmax)]
    out, rms = [], []
    for c in range(x.shape[1]):
        W = x[i, c].astype(float)
        W = W - W.mean(1, keepdims=True)
        if detrend:
            # a trend inside a chunk gives every low-frequency coefficient the same phase,
            # which breaks the uniform-phase assumption; remove it
            from scipy.signal import detrend as _dt
            W = _dt(W, axis=1)
        J = np.fft.rfft(W[:, None] * w[None], axis=2)[:, :, keep]          # chunk, taper, f
        P = (np.abs(J) ** 2).mean(1)
        k = np.ones(2 * smooth + 1)
        S = np.apply_along_axis(np.convolve, 1, P, k, "same") / np.convolve(np.ones(P.shape[1]), k, "same")
        U = J / np.sqrt(S)[:, None]
        if lines:
            # Spectral lines (engine harmonics) make the coefficients near them dependent,
            # which breaks the independence the phase-only guarantee needs. Bins whose
            # taper-averaged power exceeds `lines` times the smoothed spectrum are zeroed
            # with their neighbours. A zeroed coefficient multiplies the likelihood ratio by
            # 1/I0(kappa) <= 1, so the guarantee is kept.
            L = P > lines * S
            L = L | np.roll(L, 1, 1) | np.roll(L, -1, 1)
            U = U * ~L[:, None]
        out.append(U.reshape(len(W), -1).astype(np.complex64))
        rms.append(W.std(1))
    return np.stack(out), np.tile(f[keep], ntap), np.stack(rms)


def bands(f, n=20):
    e = np.geomspace(f.min(), f.max() * 1.0001, n + 1)
    b = np.digitize(f, e) - 1
    return np.unique(b, return_inverse=True)[1]


GRID = np.r_[0, np.linspace(.1, .9, 9), .95, .98].astype(np.float32)


def band_llr(X, Y, b, paired=False):
    """log2 likelihood ratio of every coherence in GRID, per frequency band.
    X (nx, M) are the verifier's coefficients, Y (ny, M) the claimed ones, b the band of
    each coefficient. Returns (nx, ny, bands, grid), or (nx, bands, grid) when paired."""
    out = []
    for k in range(b.max() + 1):
        x, y = X[:, b == k], Y[:, b == k]
        px, py = (np.abs(x) ** 2).sum(1), (np.abs(y) ** 2).sum(1)
        if paired:
            r, s = (x.conj() * y).real.sum(1), px + py
        else:
            r, s = x.real @ y.real.T + x.imag @ y.imag.T, px[:, None] + py[None]
        q = 1 - GRID ** 2
        out.append((-x.shape[1] * np.log(q) - (GRID ** 2 * s[..., None] - 2 * GRID * r[..., None]) / q) / LN2)
    return np.stack(out, -2).astype(np.float32)


def _lse(a, axis):
    m = a.max(axis, keepdims=True)
    return (m + np.log2(np.exp2(a - m).sum(axis, keepdims=True))).squeeze(axis)


def fit_prior(L, classes=6, iters=60, seed=0):
    """EM for the prior over coherence: a mixture of `classes` road/speed classes, each with
    its own distribution over GRID in every band. L (n, bands, grid) from genuine pairs."""
    n, B, G = L.shape
    rng = np.random.default_rng(seed)
    w = np.log2(rng.dirichlet(np.ones(G), (classes, B))).astype(np.float32)
    p = np.full(classes, -np.log2(classes), np.float32)
    for _ in range(iters):
        num_w, num_p = np.full((classes, B, G), .05), np.full(classes, 1.)
        for i in range(0, n, 4000):
            a = L[i:i + 4000, None] + w                          # n, K, B, G
            s = _lse(a, -1)
            c = s.sum(-1) + p
            rc = np.exp2(c - _lse(c, 1)[:, None])
            num_p += rc.sum(0)
            num_w += (np.exp2(a - s[..., None]) * rc[..., None, None]).sum(0)
        p = np.log2(num_p / num_p.sum()).astype(np.float32)
        w = np.log2(num_w / num_w.sum(-1, keepdims=True)).astype(np.float32)
    return p, w


def score(L, prior):
    """Mixture likelihood ratio in bits. An average of likelihood ratios is a likelihood
    ratio, so the 2^-gamma guarantee holds under the model whatever the prior."""
    p, w = prior
    return _lse(np.stack([_lse(L + w[k], -1).sum(-1) + p[k] for k in range(len(p))], -1), -1)


# --- phase-only variant ---------------------------------------------------------------
# If Alice's coefficients have uniformly distributed phases that are independent of each
# other, the phase difference to ANY fixed claimed vector is uniform whatever the
# magnitudes, so E[LR] = 1 holds exactly and Pr[score >= gamma] <= 2^-gamma for a blind Eve.

KAPPA = np.array([0, .1, .2, .35, .5, .75, 1, 1.5, 2, 3, 5, 8], np.float32)


def unit(U):
    return (U / (np.abs(U) + 1e-12)).astype(np.complex64)


def phase_llr(X, Y, b, f=None, lag=0., paired=False):
    """von Mises log2 likelihood ratios per band and concentration after shifting the claimed
    recording by a residual time lag (seconds). Returns (nx[, ny], bands, kappa)."""
    from scipy.special import i0e
    lnI0 = (np.log(i0e(KAPPA)) + KAPPA).astype(np.float32)
    X, Y = unit(X), unit(Y)
    if lag:
        Y = Y * np.exp(-2j * np.pi * f * lag).astype(np.complex64)
    out = []
    for k in range(b.max() + 1):
        m = b == k
        x, y = X[:, m], Y[:, m]
        C = (x.conj() * y).real.sum(1) if paired else x.real @ y.real.T + x.imag @ y.imag.T
        out.append((C[..., None] * KAPPA - m.sum() * lnI0) / LN2)
    return np.stack(out, -2).astype(np.float32)
