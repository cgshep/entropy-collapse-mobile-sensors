"""Loading, clock alignment and lag tracking for the FastZIP car recordings."""
import numpy as np
from scipy.signal import butter, correlate, sosfiltfilt

CAR = {0: list(range(5)), 1: list(range(5, 10))}
_SOS = butter(4, [0.5, 8], "band", fs=100, output="sos")


def lag(a, b, mx):
    """Shift l in [-mx, mx] maximising corr(a[t+l], b[t]) and that correlation."""
    a, b = a - a.mean(), b - b.mean()
    c = correlate(a, b, "full", method="fft") / np.sqrt((a @ a) * (b @ b) + 1e-30)
    s = c[len(b) - 1 - mx:len(b) + mx]
    i = s.argmax()
    return i - mx, s[i]


def vertical(A, fs=100, w=5):
    """Signed vertical acceleration (g); gravity estimated per 5 s block as in FastZIP."""
    n = len(A) // (w * fs) * (w * fs)
    X = A[:n].reshape(-1, w * fs, A.shape[1], 3).astype(float)
    g = X.mean(1, keepdims=True)
    u = g / np.linalg.norm(g, axis=-1, keepdims=True)
    return ((X - g) * u).sum(-1).reshape(n, -1) / 9.80665


def _offsets(z, ref, others, fs=100, win=120, mx=150):
    W = win * fs
    T = len(z) // W
    en = np.array([z[i * W:(i + 1) * W, ref].std() for i in range(T)])
    use = np.sort(np.argsort(en)[-max(8, T // 2):])
    out = {ref: 0}
    for j in others:
        out[j] = int(np.median([lag(z[i * W:(i + 1) * W, ref], z[i * W:(i + 1) * W, j], mx)[0] for i in use]))
    return out


def _shift(x, off):
    y, t = np.empty_like(x), np.arange(len(x))
    for j in range(x.shape[1]):
        y[:, j] = x[np.clip(t - off[j], 0, len(x) - 1), j]
    return y


def load(npz_dir, exp):
    """acc (T,10,3) m/s^2 and gyr (T,10,3) rad/s at 100 Hz, bar (T/10,10) hPa at 10 Hz,
    with each phone's constant clock offset (from yaw rate) removed within its car."""
    D = [np.load(f"{npz_dir}/{exp}_{s:02d}.npz") for s in range(1, 11)]
    n = min(min(len(d["acc"]), len(d["gyr"])) for d in D)
    m = min(len(d["bar"]) for d in D)
    n = min(n, 10 * m)
    n -= n % 500
    A = np.stack([d["acc"][:n] for d in D], 1)
    G = np.stack([d["gyr"][:n] for d in D], 1)
    B = np.stack([d["bar"][:n // 10] for d in D], 1)
    z = G[:, :, 2].astype(float)
    off = {**_offsets(z, 0, range(1, 5)), **_offsets(z, 5, range(6, 10))}
    return _shift(A, off), _shift(G, off), _shift(B, {k: round(v / 10) for k, v in off.items()}), off


def _xc(x, y):
    N = len(x)
    x = x - x.mean()
    num = correlate(y, x, "valid", method="fft")
    c1, c2 = np.cumsum(np.r_[0, y]), np.cumsum(np.r_[0, y ** 2])
    s = c1[N:] - c1[:-N]
    v = c2[N:] - c2[:-N] - s * s / N
    return num / np.sqrt(np.maximum(v, 1e-12 * c2[-1] + 1e-30) * (x @ x) + 1e-30)


def follow_lags(V, z, a, e, piece=20, mx=30, fs=100):
    """Genie-aided time shift of the other car, one value per `piece` seconds.
    b[t + lag] is matched to a[t] using vertical acceleration and yaw rate."""
    va, ve = sosfiltfilt(_SOS, V[:, a]), sosfiltfilt(_SOS, V[:, e])
    ga, ge = z[:, a].astype(float), z[:, e].astype(float)
    N, M = piece * fs, mx * fs
    n = len(va) // N
    L, q = np.zeros(n, int), np.zeros(n)
    for i in range(n):
        s, t = i * N - M, (i + 1) * N + M
        if s < 0 or t > len(va):
            continue
        r = sum(np.arctanh(np.clip(_xc(p[i * N:(i + 1) * N], k[s:t]), -.999, .999))
                for p, k in ((va, ve), (ga, ge)))
        L[i], q[i] = r.argmax() - M, r.max()
    return L, q


def realign(x, lags, piece, fs):
    """Apply per-piece lags (given at 100 Hz) to an eavesdropper recording x (T, ...)."""
    y = np.array(x, copy=True)
    N = piece * fs
    for i, l in enumerate(lags):
        l = int(round(l * fs / 100))
        idx = np.clip(np.arange(i * N, (i + 1) * N) + l, 0, len(x) - 1)
        y[i * N:(i + 1) * N] = x[idx]
    return y
