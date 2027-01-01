"""How far the second-order rate I_G can fall below the true shared information.

X = S + N_A and Y = S + N_B with unit-variance Gaussian noise. S is zero except in a
fraction `eps` of samples, where it is Gaussian; its total power is the SNR. Mutual
information is computed by numerical integration. Writes results/second_order_check.csv.
"""
import csv

import numpy as np


def mutual_information(sv, pv, h):
    """I(X;Y) in bits per sample for S on support sv with probabilities pv."""
    m = np.abs(sv).max() + 7
    g = np.arange(-m, m + h, h)
    f = np.exp(-0.5 * (g[:, None] - sv[None]) ** 2)
    J = (f * pv) @ f.T
    J /= J.sum()
    a = J.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.nansum(J * np.log2(J / np.outer(a, a))))


def second_order(snr):
    r = snr / (1 + snr)
    return -0.5 * np.log2(1 - r * r)


def noise_only_bound(snr):
    """I(X;Y) <= I(S;Y) <= log2(1 + SNR) / 2 for any S of this power."""
    return 0.5 * np.log2(1 + snr)


def bound_from_rate(R, W):
    """Largest rate (bits/s) that any shared signal can have when the second-order rate
    is R over a bandwidth of W Hz and only the noise is Gaussian."""
    return R + W * np.log2(1 + np.sqrt(1 - 2.0 ** (-R / W)))


if __name__ == "__main__":
    with open("results/second_order_check.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["snr", "eps", "I_true", "I_G", "noise_only_bound"])
        for snr in (0.1, 0.3, 1, 3, 10):
            for eps in (1, 0.3, 0.1, 0.03, 0.01):
                sd = np.sqrt(snr / eps)
                q = np.linspace(-5, 5, 201)
                p = np.exp(-0.5 * q * q)
                sv, pv = np.r_[0, q * sd], np.r_[1 - eps, eps * p / p.sum()]
                mi = mutual_information(sv, pv, 0.1 if sd < 10 else 0.25)
                w.writerow([snr, eps, f"{mi:.5f}", f"{second_order(snr):.5f}",
                            f"{noise_only_bound(snr):.5f}"])
    for name, R, W in (("vertical acceleration", 17.3, 50), ("vertical acceleration", 28.9, 50),
                       ("office pressure", 0.0069, 5), ("office light", 0.2225, 5)):
        print(f"{name}: {R} -> at most {bound_from_rate(R, W):.3g} bits/s")
