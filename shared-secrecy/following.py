"""Acceptance of the following car's fingerprints (oracle time shift) by the leading car."""
import numpy as np

import fastzip_data as fd
import fingerprint_attacks as fa
import pipeline as pl


def rates(npz, FP, FOL, e, qmin=1.5):
    A, G, _, _ = fd.load(npz, e)
    V, gz = fd.vertical(A), G[:, :, 2].astype(float)
    q = {c: fd.follow_lags(V, gz, fd.CAR[c][2], fd.CAR[1 - c][2])[1] for c in (0, 1)}
    F = dict(FP[e])
    F["fused"] = fa.fused(FP[e])
    out = []
    for m in pl.MODS + ["fused"]:
        b, a = F[m]
        fo = np.zeros(4)
        for c in (0, 1):
            eb = np.concatenate([FOL[e][c][x][0] for x in pl.MODS], 1) if m == "fused" else FOL[e][c][m][0]
            li = np.minimum(np.arange(len(b)) * 5 // 20, len(q[c]) - 1)
            good = q[c][li] > qmin
            for i in fa.CARS[c]:
                ok = a[:, i]
                for y in range(5):
                    fo += [fa.match(b[ok][:, :, i], eb[ok][:, :, y], m).sum(), ok.sum(),
                           fa.match(b[ok & good][:, :, i], eb[ok & good][:, :, y], m).sum(), (ok & good).sum()]
        out.append(dict(exp=e, mod=m, follow=fo[0] / max(fo[1], 1), follow_confident=fo[2] / max(fo[3], 1), confident_share=fo[3] / max(fo[1], 1)))
    return out
