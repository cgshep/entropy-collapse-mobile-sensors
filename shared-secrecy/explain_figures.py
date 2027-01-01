"""Draw the two explanatory figures: how the attack works on one real gait session, and what fingerprints look like.

Usage: python explain_figures.py CTX_DATA_DIR FASTZIP_FP.pkl     (data as for schemes/run_schemes.py and schemes/blocklist.py)"""
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import correlate, sosfiltfilt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "schemes"))
import bandana as bn
import guess as gs
import h2h
import perils

D, FZ = sys.argv[1], sys.argv[2]
FIG = HERE / "paper" / "figures"
A, B, E, OFF = "#0072B2", "#009E73", "#D55E00", "0.82"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42})


def gait_folds():
    """every 32-bit session with its person, position and number, the folds, and the guess chosen for each fold"""
    F = pickle.load(open(f"{D}/gait/fp.pkl", "rb"))
    X, K, who, key = [], [], [], []
    for p, o in F.items():
        for (k, s), (b, r) in o["32", "shared"].items():
            X.append(b), who.append(p), key.append((p, k, s)), K.append(np.isin(np.arange(48), np.argsort(-r, kind="stable")[:32]))
    X, K, who = np.array(X), np.array(K), np.array(who)
    folds = gs.by_group(who)
    G = []
    for tr, te in folds:
        _, g = gs.best(np.vstack([gs.periodic(48), gs.slipped(48), X[tr]]), (X, K), [(tr, te)], gs.hamming(8))
        G.append(g[0])
    return X, K, key, folds, G


def vertical(p, pos):
    """vertical acceleration of the phones at the given positions and the shared cuts between gait cycles (bandana.person)"""
    R = {q: bn.read(f"{D}/gait", p, q) for q in ("acc", "gyr")}
    ks = [k for k in bn.POS if k in R["acc"] and k in R["gyr"]]
    t = np.arange(max(x[k][0, 0] for x in R.values() for k in ks) + 10000, min(x[k][-1, 0] for x in R.values() for k in ks) - 10000, 1000 / bn.FS)
    at = lambda x, u: np.stack([np.interp(u, x[:, 0], x[:, i]) for i in (1, 2, 3)], 1)
    mag = {k: sosfiltfilt(bn.BAND, np.linalg.norm(at(R["acc"][k], t), axis=1)) for k in {*pos, "waist"}}
    lag = {k: (correlate(mag[k], mag["waist"], "full", method="fft")[len(t) - 1 - 500:len(t) + 500].argmax() - 500) * 1000 / bn.FS for k in mag}
    z = {k: sosfiltfilt(bn.BAND, bn.lowpass_z(at(R["acc"][k], t + lag[k])[:, None], None)[:, 0])[5 * bn.FS:] for k in mag}
    return z, bn.cuts(z["waist"])


def cells(ax, x, y, bits, kept=None, wrong=None, colour=E, w=1.0, h=0.8):
    for i, b in enumerate(bits):
        k = kept is None or kept[i]
        ax.add_patch(plt.Rectangle((x + i * w, y), w * .88, h, fc=("0.15" if b else "white") if k else OFF, ec="0.45" if k else OFF, lw=0.5))
        if wrong is not None and wrong[i]:
            ax.add_patch(plt.Rectangle((x + i * w - .04, y - .08), w * .96, h + .16, fc="none", ec=colour, lw=1.5, zorder=5))


def attack(p=7, s=23, first=0, n=3):
    X, K, key, folds, G = gait_folds()
    i, j = key.index((p, "waist", s)), key.index((p, "upperarm", s))
    g = next(G[f] for f, (_, te) in enumerate(folds) if te[i])
    hits = sum(int(gs.hamming(8)(g_[None], (X[te], K[te]))[0].sum()) for g_, (_, te) in zip(G, folds))
    z, c = vertical(p, ("waist", "upperarm"))
    seg = c[12 * s:12 * s + 13]
    b, _ = bn.fingerprint(z["waist"], seg)
    assert (b == X[i]).all(), "the redrawn session differs from the stored fingerprint"
    kept = np.flatnonzero(K[i])
    eb, eg = X[j][kept] != b[kept], g[kept] != b[kept]
    print("session", key[i], "errors of the arm phone", eb.sum(), "of the guess", eg.sum(), "| opened in all", hits, "of", len(X), "| uniform 1 in", round(1 / gs.uniform_hamming(32, 8)))

    fig = plt.figure(figsize=(7.16, 2.25))
    ax = fig.add_axes([0.045, 0.30, 0.285, 0.50])
    t = (np.arange(len(z["waist"])) - seg[first]) / bn.FS
    cyc = np.stack([np.interp(np.linspace(a, e, 200, endpoint=False), np.arange(len(t)), z["waist"]) for a, e in zip(seg[:-1], seg[1:])]).mean(0)
    for q in range(first, first + n):
        u = np.linspace(seg[q], seg[q + 1], 201)
        u = (u - seg[first]) / bn.FS
        ax.plot(u[:-1], cyc, color="0.55", lw=1.0, ls=(0, (3, 1.5)), label="Average step cycle" if q == first else None)
        for v in range(4):
            i4 = 4 * q + v
            x0, x1 = u[50 * v], u[50 * (v + 1)]
            ax.axvline(x0, color="0.85" if v else "0.55", lw=0.6, zorder=0)
            f = ("0.15" if b[i4] else "white") if i4 in kept else OFF
            ax.add_patch(plt.Rectangle((x0 + .04 * (x1 - x0), -0.27), .92 * (x1 - x0), 0.15, transform=ax.get_xaxis_transform(), fc=f, ec="0.45" if i4 in kept else OFF, lw=0.6, clip_on=False))
    m = (t >= 0) & (t <= u[-1])
    ax.plot(t[m], z["waist"][m], color=A, lw=1.3, label="Waist phone")
    ax.set_xlim(0, u[-1]); ax.set_xticks([]); ax.set_yticks([]); ax.spines["bottom"].set_visible(False); ax.spines["left"].set_visible(False)
    ax.set_ylabel("Vertical accel."); ax.margins(y=0.05)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.97), ncols=2, handlelength=1.6, columnspacing=1.0, borderpad=0)
    fig.text(0.01, 0.955, "1. Motion becomes bits", fontsize=8.5, weight="bold", va="center")
    fig.text(0.045, 0.075, "Each quarter of a cycle gives one bit:\nblack if below average, white if above,\ngrey if too close to call.", fontsize=7, va="center", linespacing=1.25)

    bx = fig.add_axes([0.372, 0.0, 0.40, 1.0]); bx.axis("off"); bx.set_xlim(-0.2, 32.2); bx.set_ylim(0, 10)
    for y, name, bits, wrong, col, note in ((7.35, "Waist phone", b[kept], None, A, "its fingerprint for this session"),
                                            (4.75, "Arm phone, same walker", X[j][kept], eb, B, f"{eb.sum()} wrong: accepted"),
                                            (2.15, "Attacker's prepared string", g[kept], eg, E, f"{eg.sum()} wrong: also accepted")):
        cells(bx, 0, y, bits, wrong=wrong, colour=col)
        bx.text(0, y + 1.0, name, fontsize=8, color=col, va="bottom"); bx.text(31.9, y + 1.0, note, fontsize=7, ha="right", va="bottom")
    fig.text(0.365, 0.955, "2. The scheme forgives 8 wrong bits of 32", fontsize=8.5, weight="bold", va="center")
    fig.text(0.372, 0.075, "Coloured frames mark wrong bits. The attacker has never\nseen this walker and chose the string on other people.", fontsize=7, va="center", linespacing=1.25)

    cx = fig.add_axes([0.815, 0.235, 0.16, 0.16 * 7.16 / 2.25]); cx.axis("off"); cx.set_aspect("equal"); cx.set_xlim(-0.1, 10.1); cx.set_ylim(10.1, -0.1)
    share = round(100 * hits / len(X))
    for q in range(100):
        cx.add_patch(plt.Rectangle((q % 10, q // 10), .82, .82, fc=E if q < share else "0.88", lw=0))
    fig.text(0.805, 0.955, "3. Repeat for all sessions", fontsize=8.5, weight="bold", va="center")
    fig.text(0.815, 0.82, f"{share} in 100 accept the string", fontsize=7, va="center", color="#A84300")
    fig.text(0.815, 0.075, f"With random bits, 1 session\nin {1 / gs.uniform_hamming(32, 8):.0f} would accept it.", fontsize=7, va="center", linespacing=1.25)
    fig.savefig(FIG / "attack.pdf"); fig.savefig("/tmp/attack.png", dpi=220); plt.close(fig)
    return X, K, folds, G


def patterns(gait, n=50):
    """n random sessions per scheme, one per row, under the fixed guess chosen for them"""
    rng, P = np.random.default_rng(1), []
    S = pd.read_csv(HERE / "results" / "schemes.csv", dtype={"variant": str}).set_index("variant").rate
    Q = pd.read_csv(HERE / "results" / "fastzip_sessions.csv").query("mod == 'bar' and chunks == 5")
    press = Q.accept_guess_n.sum() / Q.sessions.sum()

    def add(name, bits, kept, g, accept, rate):
        i = rng.permutation(len(bits))[:n]
        b, k = bits[i], kept[i]
        ok = accept(g[None], (b, k))[0]
        o = np.argsort((k * (b != g)).sum(1) / k.sum(1), kind="stable")
        P.append((name, b[o], k[o], g, ok[o], rate))
        print(name, "accepted", ok.sum(), "of", n)

    one = lambda x: np.ones_like(x, bool)
    X, K, folds, G = gait
    r = rng.integers(0, 2, (n, 48)).astype(np.uint8)
    add("Random bits", r, K[rng.permutation(len(K))[:n]], G[0], gs.hamming(8), gs.uniform_hamming(32, 8))
    te = folds[0][1]
    add("Gait", X[te], K[te], G[0], gs.hamming(8), S["32 bits, shared cuts, fp"])
    R = [h2h.sessions(h2h.quantise(h2h.intervals(f), 9)) for f in h2h.records(D + "/heart").values()]
    H, who = np.concatenate(R).reshape(-1, 60), np.repeat(np.arange(len(R)), [len(x) for x in R])
    const = np.stack([np.tile([(c >> j) & 1 for j in (3, 2, 1, 0)], 15) for c in range(16)]).astype(np.uint8)
    tr, te = gs.by_group(who)[0]
    _, g = gs.best(const, (H,), [(tr, te)], h2h.accept)
    add("Heartbeats", H[te], one(H[te]), g[0], lambda a, s: h2h.accept(a, s[:1]), S["9"])
    L = np.concatenate([perils.windows(b, 60) for _, b in perils.office_light(D + "/office", 120).values()])
    add("Office light", L, one(L), np.zeros(60, np.uint8), gs.hamming(6), S["office light, 120s, 60 bits, no filter"])
    sys.path.insert(0, str(HERE))
    import fingerprint_attacks as fa
    F = pickle.load(open(FZ, "rb"))
    Z = {e: fa.windows_of(F[e], "bar", 5, 4).reshape(-1, 60).astype(np.uint8) for e in ("exp-5_adv", "exp-3_adv")}
    add("Air pressure", Z["exp-3_adv"], one(Z["exp-3_adv"]), np.tile(np.repeat([0, 1], 6), 5).astype(np.uint8), gs.hamming(4), press)

    fig, axs = plt.subplots(1, 5, figsize=(7.16, 2.35), gridspec_kw=dict(wspace=0.16, left=0.07, right=0.985, top=0.9, bottom=0.10))
    for ax, (name, b, k, g, ok, rate) in zip(axs, P):
        m = b.shape[1]
        im = np.where(k[..., None], np.where(b[..., None], 0.15, 1.0), 0.82) * np.ones(3)
        ax.imshow(np.where(g[None, :, None], 0.15, 1.0) * np.ones(3), extent=(0, m, -2.2, -5.2), aspect="auto", interpolation="nearest")
        ax.imshow(im, extent=(0, m, n, 0), aspect="auto", interpolation="nearest")
        ax.add_patch(plt.Rectangle((0, -5.2), m, 3, fc="none", ec=E, lw=1.0, clip_on=False))
        ax.add_patch(plt.Rectangle((0, 0), m, n, fc="none", ec="0.45", lw=0.6, clip_on=False))
        if ok.any():
            ax.add_patch(plt.Rectangle((m * 1.015, 0), m * .03, int(ok.sum()), fc=E, lw=0, clip_on=False))
        ax.set_xlim(0, m); ax.set_ylim(n, -5.2); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(name, fontsize=8, loc="left", pad=3)
        ax.set_xlabel(f"Accepted in {100 * rate:.2g}% of all" if rate < .1 else f"Accepted in {100 * rate:.3g}% of all", fontsize=7, labelpad=3)
    axs[0].text(-2, -3.7, "Fixed\nguess", fontsize=7, ha="right", va="center", color="#A84300", linespacing=0.95)
    axs[0].text(-2, n / 2, f"{n}\nsessions,\none per\nrow", fontsize=7, ha="right", va="center")
    fig.savefig(FIG / "patterns.pdf"); fig.savefig("/tmp/patterns.png", dpi=220); plt.close(fig)


if __name__ == "__main__":
    patterns(attack())
