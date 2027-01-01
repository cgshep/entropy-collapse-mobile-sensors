"""Multitaper estimates of the shared-information rate of co-located sensors.

For a zero-mean, locally stationary vector process, the Gaussian information
rate between channel groups A and B given Z is

    I(A;B|Z) = int_0^{fs/2} log2 det(S_{AA|Z}) det(S_{BB|Z}) / det(S_{AB,AB|Z}) df

in bits per second (real-valued process, one-sided frequency integral).
All log-determinants are corrected for finite degrees of freedom with the
complex-Wishart identity E[ln det S_hat] = ln det S + sum_i psi(K-i) - p ln K.
"""
import numpy as np
from scipy.signal.windows import dpss
from scipy.special import digamma

LN2 = np.log(2)


def tapered_fft(x, L, nw=2.0, ntap=3, hop=None):
    """x: (T, c). Returns J: (nseg*ntap, nfreq, c), mean removed per segment."""
    hop = hop or L
    w = dpss(L, nw, ntap)
    n = (len(x) - L) // hop + 1
    seg = np.stack([x[i * hop:i * hop + L] for i in range(n)])          # (n, L, c)
    seg = seg - seg.mean(1, keepdims=True)
    J = np.fft.rfft(seg[:, None] * w[None, :, :, None], axis=2)          # (n, tap, f, c)
    return J.reshape(-1, J.shape[2], J.shape[3])


def csd(J):
    """Averaged cross-spectral matrix (nfreq, c, c) and its degrees of freedom."""
    K = J.shape[0]
    return np.einsum("kfi,kfj->fij", J.conj(), J, optimize=True) / K, K


def _ld(S, idx, K, correct=True):
    p = len(idx)
    if p == 0:
        return 0.0
    v = np.linalg.slogdet(S[np.ix_(range(S.shape[0]), idx, idx)])[1]
    if correct:
        v = v - (digamma(K - np.arange(p)).sum() - p * np.log(K))
    return v


def mi_density(S, K, a, b, z=(), correct=True):
    """log2 information density per Hz, shape (nfreq,)."""
    a, b, z = list(a), list(b), list(z)
    return (_ld(S, a + z, K, correct) + _ld(S, b + z, K, correct)
            - _ld(S, z, K, correct) - _ld(S, a + b + z, K, correct)) / LN2


def rate(d, fs, L, fmin=None, fmax=None):
    """Integrate a density over (fmin, fmax]; DC bin is dropped (mean removed)."""
    f = np.fft.rfftfreq(L, 1 / fs)
    m = f > (fmin if fmin is not None else 0)
    if fmax is not None:
        m &= f <= fmax
    return d[m].sum() * fs / L


def snr_factor(S):
    """Rank-one signal fraction rho_i(f) for >=3 co-located scalar channels.

    Least-squares fit of ln|gamma_ij| = (ln rho_i + ln rho_j)/2 over all pairs
    (the generalised three-cornered-hat identity). Returns (nfreq, n)."""
    n = S.shape[1]
    d = np.sqrt(np.einsum("fii->fi", S).real)
    g = np.abs(S) / (d[:, :, None] * d[:, None, :])
    i, j = np.triu_indices(n, 1)
    A = np.zeros((len(i), n))
    A[np.arange(len(i)), i] = A[np.arange(len(i)), j] = 0.5
    y = np.log(np.maximum(g[:, i, j], 1e-9))
    return np.exp(np.linalg.lstsq(A, y.T, rcond=None)[0].T)
