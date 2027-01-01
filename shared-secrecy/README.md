# Guessing sensor context (paper code)

Code, derived results and LaTeX source for the paper *Guessing Sensor Context: One Fixed Guess
Against Device Pairing Schemes* (IEEE TDSC format, `paper/main.tex`). The paper submits one
fixed string to every session of five published schemes: FastZIP (car motion), BANDANA (gait),
H2H (heartbeats), Schuermann and Sigg (sound) and Miettinen et al. (light and noise levels).

## Gait, heartbeats, sound, light and noise (`schemes/`)

```
cd schemes
python fetch.py CTX_DATA_DIR                     # downloads only the parts that are read
for v in "" madgwick map normalise; do
  python bandana.py CTX_DATA_DIR/gait CTX_DATA_DIR/gait/fp${v:+_$v}.pkl $v
done
EA_NON_IID=/path/to/ea_non_iid python run_schemes.py CTX_DATA_DIR      # results/schemes.csv
python tolerance.py CTX_DATA_DIR                                       # results/tolerance.csv
python blocklist.py CTX_DATA_DIR AFP.pkl                               # results/blocklist.csv
```

| Script | What it computes |
|---|---|
| `fetch.py` | Downloads the recordings: RealWorld (gait), MIT-BIH and Fantasia (heartbeats), and the processed car data and office light of *Perils of Zero-Interaction Security* (Zenodo 2537705 and 2537701, ODC-BY) |
| `bandana.py` | BANDANA fingerprints, 32 and 128 bits, with either gravity filter and with the two repairs of Bruesch et al. |
| `h2h.py` | H2H's quantisation of heartbeat intervals and its Neyman-Pearson test |
| `perils.py` | Loads the released sound, noise and light fingerprints, and computes Miettinen's fingerprint from office light |
| `guess.py` | Search for the best fixed string, replays, cross-validation folds, bootstrap intervals and min-entropy |
| `run_schemes.py`, `tolerance.py`, `blocklist.py` | The attack on every scheme, its dependence on the error tolerance, and the refusal of common fingerprints |

`cross_scheme.py` joins these results with the FastZIP sessions for the paper's main table and figure.
`explain_figures.py CTX_DATA_DIR AFP.pkl` draws the two figures that explain the attack: one real gait
session, and samples of fingerprints from each scheme.

The current paper uses the results above, `sessions.py` and the min-entropy estimates. The offline
guessing, NFC and road-vibration verifier studies below are kept with their results, but are no
longer in the paper.

## FastZIP and NFC

Raw data are not included. The scripts read three public datasets:

* FastZIP car convoy recordings (experiments 3, 4 and 5), converted to per-phone `.npz`
  files by `prep.py` (Zenodo record 4906396, ODC-BY);
* the NFC relay dataset of Gurulian et al. (TrustCom 2017), read by `relay_budget.py`;
* the PerilZIS office sensor-tag data (Zenodo record 2537701, ODC-BY), which
  `run_office.py` downloads with range requests (light, humidity, temperature and
  pressure only). The current paper does not use the office results.

`min_entropy.py` needs NIST's reference implementation of SP 800-90B
(<https://github.com/usnistgov/SP800-90B_EntropyAssessment>), built so that `ea_non_iid` is
available.

The FastZIP results in the paper are from fingerprints that the FastZIP authors' own code
computes; `authors_code/` runs it and `authors_code/collect.py` writes them as `AFP.pkl` (all
phones) and `AFOL.pkl` (the following car after its oracle time shift). `build_fingerprints.py`
writes `FP.pkl`, the same fingerprints from our re-implementation, for the comparison in
`results/reimplementation/`. The attack scripts take either file and write to `results/`, or to the folder that
the environment variable `RESULTS` names, e.g. `RESULTS=results/reimplementation python min_entropy.py FP.pkl EA_NON_IID`.

| Script | What it computes |
|---|---|
| `build_fingerprints.py` | Our re-implementation of the FastZIP fingerprints, for every phone in experiments 3, 4 and 5 (`python build_fingerprints.py RAW_DIR NPZ_DIR FP.pkl`) |
| `min_entropy.py` | SP 800-90B min-entropy per bit of the fingerprints (`python min_entropy.py AFP.pkl EA_NON_IID`) |
| `fuzzy_min_entropy.py` | Success of the best single guess within the error tolerance, and commitments lengthened for low min-entropy (`python fuzzy_min_entropy.py AFP.pkl`) |
| `guess_seeds.py` | How far the best guess depends on its training sample, over 20 seeds (`python guess_seeds.py AFP.pkl`) |
| `sessions.py` | One submitted string against whole FastZIP sessions: fixed guess, replay, following car and cabin phone (`python sessions.py AFOL.pkl AFP.pkl`, or `python sessions.py NPZ_DIR FP.pkl` for the re-implementation) |
| `reimplementation_checks.py` | Effect of three choices in which our re-implementation differs from the FastZIP authors' evaluation code, tested in our own pipeline (`python reimplementation_checks.py NPZ_DIR FP.pkl` writes to `results/reimplementation/`) |
| `authors_code/` | Fingerprints, genuine rates and the similar-context attack from the FastZIP authors' own code (<https://github.com/seemoo-lab/fastzip>, GPL-3.0, commit dd572a6), which is imported unmodified from a separate clone and not included here. `run_all.sh` runs their code under Python 3.8 (`requirements.txt`); `collect.py` then writes `AFP.pkl`, `AFOL.pkl`, `results/genuine.csv`, `results/similar_context.csv` and `results/authors_code_agreement.csv` (`python authors_code/collect.py FASTZIP_OUT NPZ_DIR AFP.pkl AFOL.pkl`) |
| `theory.py` | Numerical forms of the bounds: replay floor, key cap, time to key |
| `spectral.py`, `budget.py` | Multitaper conditional information rates (bits/s) and car budgets |
| `second_order_check.py` | Where second-order rates understate shared information, and the noise-only bound |
| `nfc_uncertainty.py` | NFC classifiers over 20 random splits: error rates, equal error rates and intervals over taps, and jackknife errors of the mutual information |
| `commitment_cost.py` | Guessing cost of each commitment beside its min-entropy |
| `relay_budget.py`, `run_nfc.py` | NFC tap budgets, floors and cross-validated classifiers |
| `perilzis.py`, `run_office.py` | Not used in the current paper. Office budgets: hourly budgets per room over the full week (`python run_office.py DATA_DIR` writes `results/office_rates.csv`, `results/office_summary.csv` and `results/office_tests.csv`) |
| `fastzip_data.py`, `pipeline.py` | Loading, alignment and our FastZIP fingerprint re-implementation |
| `fingerprint_attacks.py`, `export_fastzip.py`, `following.py` | Acceptance per chunk, master fingerprints and information per fingerprint (`python export_fastzip.py AFP.pkl`). `following.py` is superseded by `sessions.py`, which aligns the other car's recording before computing its fingerprints |
| `run_offline.py` | Exact offline-guessing work against fuzzy commitments built over FastZIP's fingerprints (FastZIP itself uses a fuzzy PAKE) (`python run_offline.py AFP.pkl OFFLINE.pkl`) |
| `verifier.py`, `run_verifier.py`, `verifier_windows.py` | Phase-only likelihood-ratio verifier and its window-level evaluation |
| `make_tables.py`, `make_figures.py` | The paper's tables and figures from `results/` and `results/reimplementation/` (`python make_tables.py`, `python make_figures.py OFFLINE.pkl`; `/none` in place of the pickle skips `figures/offline.pdf`, which the paper no longer uses) |

`results/` holds every number the paper quotes as CSV. `results/fingerprint_information.csv` and
`results/fused_masters_1024.csv` predate the switch to the authors' code, come from our
re-implementation and are not quoted. Large intermediate files
(attack ranks, per-chunk verifier scores) are written outside the repository.
