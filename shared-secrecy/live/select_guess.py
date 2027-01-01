"""Chooses the gait guess for the live test on public recordings, before any live recording exists.

Usage: python select_guess.py LOG_DIR        after test/replay_all.sh has written LOG_DIR
The fingerprints are those that the app computes on the 15 walkers of the RealWorld dataset. The candidates are every
fingerprint and the patterns of ../schemes/guess.py, i.e. short repeats and alternating strings with one slip. The string goes into core/gl/cs/context/Guesses.java."""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../schemes"))
import guess as gs

KEEP, TOLERANCE = 32, 8
X, K, who, pos, seen, still = [], [], [], [], set(), 0
for f in sorted(glob.glob(sys.argv[1] + "/*/*/events.jsonl")):
    person, place = os.path.basename(os.path.dirname(f)).split("_")[:2]
    if (person, place) in seen:
        continue
    seen.add((person, place))
    for e in map(json.loads, open(f)):
        still += e["event"] == "still"
        if e["event"] == "session":
            X.append([int(c) for c in e["bits"]])
            K.append(np.isin(np.arange(48), e["kept"]))
            who.append(person), pos.append(place)
X, K, who, pos = np.array(X), np.array(K), np.array(who), np.array(pos)
C = np.unique(np.vstack([gs.periodic(48), gs.slipped(48), X]), axis=0)
A = (2.0 * C - 1) @ ((2.0 * X - 1) * K).T >= KEEP - 2 * TOLERANCE
text = lambda g: "".join(map(str, g))
hit, chosen = np.zeros(len(X), bool), set()
for p in np.unique(who):
    k = A[:, who != p].mean(1).argmax()
    hit[who == p] = A[k, who == p]
    chosen.add(text(C[k]))
print(f"{len(X)} sessions of {len(set(who))} people; {still} windows were refused as not walking")
print("guess:", text(C[A.mean(1).argmax()]))
print(f"on a person left out: {hit.sum()} of {len(hit)} ({hit.mean():.1%}), with {len(chosen)} string(s) chosen over the folds")
by = lambda g: ", ".join(f"{v} {hit[g == v].mean():.1%}" for v in np.unique(g))
print("by person:", by(who), "\nby position:", by(pos))
for a in ("01", "10"):
    g = np.resize([int(c) for c in a], 48)
    print(f"{a} repeated without a slip: {(((X != g) & K).sum(1) <= TOLERANCE).mean():.2%}")
