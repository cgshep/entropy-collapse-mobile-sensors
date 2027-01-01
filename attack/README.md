# Master-context attacks

Prototype attacks that turn the low min-entropy reported in *Entropy Collapse in
Mobile Sensors* into blind guessing attacks on sensor-based security. Everything
runs on the public datasets already in this repository; no live system is touched.

## Attacks

1. **Master contexts vs proximity verification** (`relay_master.py`). The
   attacker controls the context a prover reports and submits a few recorded
   traces from *other* sessions, chosen by greedy maximum coverage on training
   folds. Evaluated on the NFC relay dataset against per-sensor distance
   thresholds and fused classifiers (random forest, logistic regression,
   monotone gradient boosting), at the EER and at a strict point that accepts
   5% of random relays. 5-fold cross-validation by transaction.
2. **Master fingerprints vs fuzzy commitments** (`fuzzy_guessing.py`). A key is
   committed with a quantised fingerprint and opens within Hamming distance
   t. The attacker enumerates training-subject fingerprints in greedy coverage
   order against held-out UCI-HAR test subjects, for a FastZIP-style median
   quantiser and a multi-bit equiprobable quantiser, at FastZIP's similarity
   levels (95/90/85/80%). `core.greedy_cover_synthetic` adds hill-climbed
   synthetic master fingerprints.

## Running

```
pip install numpy pandas scikit-learn matplotlib
python attack/relay_master.py      # -> results/e12_relay_master_contexts.csv  (~1 min)
python attack/fuzzy_guessing.py    # -> results/e3_fuzzy_guessing_ucihar.csv   (~15 s)
python attack/make_figures.py      # -> results/fig_*.png
```

`results/e3b_synthetic_ucihar.csv` holds the synthetic-fingerprint variant.

## Headline numbers

* Strict operating point (5% of random relays accepted): one master context
  passes 100% (rotation vector), 71.6% (light) and 99.5% (fused random
  forest) of held-out verifications. A monotone fused verifier still accepts
  44.9%. Single-sensor success falls with min-entropy (Spearman -0.79).
* Multi-bit quantiser at 85% similarity (39.2 nominal bits): 100 offline
  guesses open 27.1% of held-out keys, 1,000 open 45.5%. The FastZIP-style
  quantiser holds up far better (1.6% and 1.7%), and on active windows only
  is near its nominal level.

## Limitations

UCI-HAR has one device per subject, so t comes from FastZIP's similarity
levels rather than measured inter-device error. The relay-dataset verifiers
are weak even without attack. The next step is the PerilZIS and SHL data and
the released implementations of FastZIP and the schemes in Fomichev et al. 2019.
