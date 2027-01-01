"""Best fixed guess, min-entropy and genuine acceptance for schemes other than FastZIP.

Usage: EA_NON_IID=path/to/ea_non_iid python run_schemes.py CTX_DATA_DIR
CTX_DATA_DIR holds gait/fp.pkl, gait/fp_madgwick.pkl, heart/, perils/ and office/. Names after it
(gait heart audio level office) run only those and write nothing."""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import bandana
import guess as gs
import h2h
import perils

D = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = "../results/"


def gait(a):
    f, n, cut = a
    F = pickle.load(open(f"{D}/gait/{f}.pkl", "rb"))
    N, t = {"128": (128, 25), "32": (32, 8)}[n]
    X, K, who, ok, near = [], [], [], [], []
    up = {"chest", "head", "upperarm", "waist"}
    for p, o in F.items():
        for (k, s), (b, r) in o[n, cut].items():
            j = np.argsort(-r, kind="stable")[:N]
            X.append(b), who.append(p), K.append(np.isin(np.arange(len(b)), j))
            for q in bandana.POS:
                if q != k and (q, s) in o[n, cut]:
                    e = (b[j] != o[n, cut][q, s][0][j]).sum() <= t
                    ok.append(e)
                    if k in up and q in up:
                        near.append(e)
    X, K, who = np.array(X), np.array(K), np.array(who)
    S = (X, K)
    folds = gs.by_group(who)
    hit, chosen = np.zeros(len(X), bool), []
    P = np.vstack([gs.periodic(X.shape[1]), gs.slipped(X.shape[1], "map" in f)])
    acc = gs.hamming(t)
    for tr, te in folds:
        c = np.vstack([P, X[tr]])
        h, g = gs.best(c, S, [(tr, te)], acc)
        hit[te] = h[te]
        chosen.append("".join(map(str, g[0])))
    lo, hi = gs.interval(hit, who)
    h = gs.min_entropy(X)
    return dict(scheme="BANDANA", variant=f"{n} bits, {cut} cuts, {f}", bits=N, tolerance=t, published=gs.uniform_hamming(N, t), h_per_bit=h,
                h_bits=h * N, sessions=len(hit), groups=len(np.unique(who)), accepted=int(hit.sum()), rate=hit.mean(), lo=lo, hi=hi,
                groups_hit=len(np.unique(who[hit])), replay=gs.replay(S, folds, acc), genuine=np.mean(near), genuine_all=np.mean(ok), guess=" ".join(sorted(set(chosen))))


def heart(how):
    R = h2h.records(D + "/heart")
    X, who = [], []
    for i, f in enumerate(R.values()):
        x = h2h.sessions(h2h.quantise(h2h.intervals(f), how))
        X.append(x), who.append(np.full(len(x), i))
    X, who = np.concatenate(X), np.concatenate(who)
    rng = np.random.default_rng(0)
    folds = gs.by_group(who)
    hit, chosen = np.zeros(len(X), bool), []
    const = np.stack([np.tile([(c >> j) & 1 for j in (3, 2, 1, 0)], h2h.N) for c in range(16)]).astype(np.uint8)
    for tr, te in folds:
        T = X[tr]
        c = np.vstack([const, T.reshape(len(T), -1)[rng.permutation(len(T))[:1000]]])
        h, g = gs.best(c, (X.reshape(len(X), -1),), [(tr, te)], h2h.accept)
        hit[te] = h[te]
        chosen.append("".join(map(str, g[0])))
    gen = []
    if not isinstance(how, tuple):
        for k, f in R.items():
            try:
                a, b = h2h.two_leads(f)
            except (FileNotFoundError, IndexError):
                continue
            if how == "record":
                continue
            x, y = h2h.sessions(h2h.quantise(a, how)), h2h.sessions(h2h.quantise(b, how))
            u = (x != y).sum(1)
            gen.append((h2h.SCORE[np.arange(4), u].sum(1) >= h2h.TH).mean())
    lo, hi = gs.interval(hit, who)
    h = gs.min_entropy(X)
    return dict(scheme="H2H", variant=str(how), bits=60, published=h2h.CLAIM, h_per_bit=h, h_bits=60 * h, sessions=len(hit), groups=len(R),
                accepted=int(hit.sum()), rate=hit.mean(), lo=lo, hi=hi, groups_hit=len(np.unique(who[hit])),
                replay=gs.replay((X.reshape(len(X), -1),), folds, h2h.accept),
                genuine=np.mean(gen) if gen else np.nan, genuine_records=len(gen), guess=" ".join(sorted(set(chosen))))


def two_cars(sensor, half):
    """train on the other car's other half of the drive, so no session shares its surroundings with training"""
    car = (sensor > 6).astype(int)
    return [((car != c) & (half != h), (car == c) & (half == h)) for c in (0, 1) for h in (0, 1)]


def finish(scheme, variant, X, sensor, half, t, genuine, keep=None):
    n = X.shape[1]
    S = (X, np.ones_like(X, bool))
    acc = gs.hamming(t)
    P = np.vstack([np.zeros((1, n)), np.ones((1, n)), gs.periodic(n)]).astype(np.uint8)
    hit = np.zeros(len(X), bool)
    rng = np.random.default_rng(0)
    for tr, te in two_cars(sensor, half):
        T = X[tr]
        maj = (T.mean(0) > 0.5).astype(np.uint8)[None]
        h, _ = gs.best(np.vstack([P, maj, T]), S, [(tr, te)], acc)
        hit[te] = h[te]
    rep = gs.replay(S, two_cars(sensor, half), acc)
    if keep is not None:
        hit, sensor, X = hit[keep], sensor[keep], X[keep]
    lo, hi = gs.interval(hit, sensor) if len(hit) else (np.nan, np.nan)
    h = gs.min_entropy(X) if X.size > 5000 else np.nan
    return dict(scheme=scheme, variant=variant, bits=n, tolerance=t, published=gs.uniform_hamming(n, t), h_per_bit=h, h_bits=h * n, sessions=len(hit),
                groups=len(np.unique(sensor)), accepted=int(hit.sum()), rate=hit.mean() if len(hit) else np.nan, lo=lo, hi=hi,
                groups_hit=len(np.unique(sensor[hit])), replay=rep, genuine=genuine)


def audio(a):
    T, need = a
    Z = pickle.load(open(f"{D}/perils/audio_{T}.pkl", "rb"))
    X = np.concatenate([Z[s][1] for s in range(1, 13)])
    m = len(Z[1][1])
    sensor, half = np.repeat(np.arange(1, 13), m), np.tile((np.arange(m) >= m // 2).astype(int), 12)
    ok = (X < 2).all(1)
    s6 = [(Z[i][1], Z[i + 1][1]) for i in range(1, 12, 2)]                                 # aligned as pairs in the release
    gen = np.mean([(x == y).sum(1) >= need * 496 for x, y in s6])
    other = pickle.load(open(f"{D}/perils/pairs_{T}.pkl", "rb"))
    rate = lambda same: float(np.mean([v >= 100 * need for (i, j), p in other.items() if ((i < 7) == (j < 7)) == same for v in p.values()] or np.nan))
    r = finish("Schuermann-Sigg", f"{T}, {need:.0%} equal", X[ok], sensor[ok], half[ok], int(np.floor((1 - need) * 496 + 1e-9)), gen)
    return dict(r, genuine_all=rate(True), other_room=rate(False))


def level(a):
    kind, T, n, filt = a
    t = n // 10
    if kind == "noise":
        own, pairs = perils.noise(D + "/perils/miet", T)
        gen = [((perils.windows(x, n) != perils.windows(y, n)).sum(1) <= t, perils.windows(x, n)) for x, y in pairs.values()]
    else:
        own = perils.light(D + "/perils/miet", T)
        gen = [((perils.windows(own[i], n) != perils.windows(own[j], n)).sum(1) <= t, perils.windows(own[i], n))
               for i in own for j in own if i < j and (i < 7) == (j < 7)]
    W = {s: perils.windows(x, n) for s, x in own.items()}
    X = np.concatenate([W[s] for s in sorted(W)])
    sensor = np.concatenate([np.full(len(W[s]), s) for s in sorted(W)])
    half = np.concatenate([(np.arange(len(W[s])) >= len(W[s]) // 2).astype(int) for s in sorted(W)])
    p1 = X.mean().clip(1e-3, 1 - 1e-3)
    sur = lambda x: -(x * np.log2(p1) + (1 - x) * np.log2(1 - p1)).sum(1)            # Miettinen et al.'s surprisal
    keep = sur(X) >= t + filt if filt is not None else None
    g = np.concatenate([o if filt is None else o[sur(w) >= t + filt] for o, w in gen])
    r = finish("Miettinen", f"{kind}, {T}, {n} bits, " + ("no filter" if filt is None else "weekdays 8-18" if filt == "work" else f"surprisal over t+{filt}"), X, sensor, half, t,
               g.mean() if len(g) else np.nan, keep=keep)
    return dict(r, ones=X.mean())


def office(a):
    """a week of light in three offices (tags 1-8, 9-16, 17-24); surprisal uses the tag's other days at the same hour"""
    w, n, filt = a
    t = n // 10
    L = perils.office_light(D + "/office", w)
    X, tag, half, sur, slot, work = [], [], [], [], [], []
    for s, (h, b) in L.items():
        day, hour = (h // 24).astype(int), (h % 24).astype(int)
        one, tot = np.zeros((day.max() - day.min() + 1, 24)), np.zeros((day.max() - day.min() + 1, 24))
        np.add.at(one, (day - day.min(), hour), b)
        np.add.at(tot, (day - day.min(), hour), 1)
        i = (day - day.min(), hour)
        p = (one.sum(0)[hour] - one[i] + 0.5) / (tot.sum(0)[hour] - tot[i] + 1)      # the same hour on other days
        q = -np.where(b == 1, np.log2(p), np.log2(1 - p))
        W = perils.windows(b, n)
        X.append(W), sur.append(perils.windows(q, n).sum(1)), tag.append(np.full(len(W), s))
        half.append((np.arange(len(W)) >= len(W) // 2).astype(int)), slot.append(np.arange(len(W)))
        a = h[:len(W) * n:n]                              # the tags log local time; day 0 is Thursday 1 January 1970
        work.append((a % 24 >= 8) & (a % 24 + w * n / 3600 <= 18) & ((a // 24 + 3) % 7 < 5))
    X, tag, half, sur, slot, work = map(np.concatenate, (X, tag, half, sur, slot, work))
    room = (tag - 1) // 8
    keep = np.ones(len(X), bool) if filt is None else work if filt == "work" else sur > t + filt
    folds = [((room != r) & (half != h) & keep, (room == r) & (half == h)) for r in np.unique(room) for h in (0, 1)]
    P = np.vstack([np.zeros((1, n)), gs.periodic(n)]).astype(np.uint8)
    hit, S = np.zeros(len(X), bool), (X, np.ones_like(X, bool))
    for tr, te in folds:
        c = np.unique(np.vstack([P, X[tr]]), axis=0)
        hit[te] = gs.best(c, S, [(tr, te)], gs.hamming(t))[0][te]
    ix = {(a, b): i for i, (a, b) in enumerate(zip(tag, slot))}
    same = [((X[i] != X[ix[u, b]]).sum() <= t, room[i] == (u - 1) // 8) for (s, b), i in ix.items() if keep[i] for u in L if u != s and (u, b) in ix]
    same = np.array(same)
    block = tag * 100 + slot * w * n // 86400                                              # one tag and day
    lo, hi = gs.interval(hit[keep], block[keep])
    h = gs.min_entropy(X)
    return dict(scheme="Miettinen", variant=f"office light, {w}s, {n} bits, " + ("no filter" if filt is None else "weekdays 8-18" if filt == "work" else f"surprisal over t+{filt}"), bits=n,
                tolerance=t, published=gs.uniform_hamming(n, t), h_per_bit=h, h_bits=h * n, sessions=int(keep.sum()), groups=len(np.unique(block[keep])),
                accepted=int(hit[keep].sum()), rate=hit[keep].mean(), lo=lo, hi=hi, groups_hit=len(np.unique(block[keep & hit])), replay=gs.replay(S, folds, gs.hamming(t)),
                genuine=same[same[:, 1] == 1, 0].mean(), other_room=same[same[:, 1] == 0, 0].mean(), ones=X.mean())


if __name__ == "__main__":
    J = [(gait, (f, n, c)) for f in ("fp", "fp_madgwick") for n in ("32", "128") for c in ("shared", "own")]
    J += [(gait, (f, n, "shared")) for f in ("fp_map", "fp_normalise") for n in ("32", "128")]
    J += [(heart, h) for h in (9, 8, 10, 4, "record", ("beats", 60))]
    J += [(audio, (T, u)) for T in ("10sec", "30sec") for u in (0.7, 0.65, 0.6)]
    J += [(level, (k, T, n, f)) for k in ("noise", "light") for T in ("5sec", "10sec") for n in (60, 120) for f in (None, 20)]
    J += [(office, (w, n, f)) for w, n in ((120, 60), (120, 360), (30, 60)) for f in (None, 0, 20)]
    J += [(office, (120, 60, "work"))]
    J = [j for j in J if len(sys.argv) < 3 or j[0].__name__ in sys.argv[2:]]
    with ProcessPoolExecutor(4) as ex:
        R = [f.result() for f in [ex.submit(f, a) for f, a in J]]
    d = pd.DataFrame(R)
    if len(sys.argv) < 3:
        d.to_csv(OUT + "schemes.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 99, "display.max_columns", 30)
    d = d.reindex(columns=list(dict.fromkeys([*d.columns, "genuine_all", "other_room"])))
    print(d[["scheme", "variant", "bits", "published", "h_per_bit", "h_bits", "sessions", "accepted", "rate", "lo", "hi", "groups_hit", "groups", "replay", "genuine", "genuine_all", "other_room"]].to_string(float_format=lambda v: f"{v:.3g}"))
