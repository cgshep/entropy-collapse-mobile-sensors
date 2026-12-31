# Shared information in context-based security (paper code)

Code, derived results and LaTeX source for the paper *Shared Information in Context-Based
Security: Measurements and Attacks* (IEEE TDSC format, `paper/main.tex`).

Raw data are not included. The scripts read three public datasets:

* FastZIP car convoy recordings (experiments 3, 4 and 5), converted to per-phone `.npz`
  files by `prep.py`;
* the NFC relay dataset of Gurulian et al. (TrustCom 2017), read by `relay_budget.py`;
* the PerilZIS office sensor-tag data (Zenodo record 2537701, ODC-BY), which
  `run_office.py` downloads with range requests (light, humidity, temperature and
  pressure only).

| Script | What it computes |
|---|---|
| `theory.py` | Numerical forms of the bounds: replay floor, key cap, time to key |
| `spectral.py`, `budget.py` | Multitaper conditional information rates (bits/s) and car budgets |
| `second_order_check.py` | Where second-order rates understate shared information, and the noise-only bound |
| `nfc_uncertainty.py` | NFC classifiers over 20 random splits, with intervals over taps, and jackknife errors of the shared information |
| `commitment_cost.py` | Guessing cost of each commitment beside its fingerprint entropy and shared information |
| `relay_budget.py`, `run_nfc.py` | NFC tap budgets, floors and cross-validated classifiers |
| `perilzis.py`, `run_office.py` | Office budgets: hourly budgets per room over the full week (`python run_office.py DATA_DIR` writes `results/office_rates.csv`, `results/office_summary.csv` and `results/office_tests.csv`) |
| `fastzip_data.py`, `pipeline.py` | Loading, alignment and our FastZIP fingerprint re-implementation |
| `fingerprint_attacks.py`, `export_fastzip.py`, `following.py` | Master fingerprints, information per fingerprint, following-car attack |
| `run_offline.py` | Exact offline-guessing work against fuzzy commitments built over FastZIP's fingerprints (FastZIP itself uses a fuzzy PAKE) |
| `verifier.py`, `run_verifier.py`, `verifier_windows.py` | Phase-only likelihood-ratio verifier and its window-level evaluation |
| `make_tables.py`, `make_figures.py` | The paper's tables and figures from `results/` |

`results/` holds every number the paper quotes as CSV. Large intermediate files
(attack ranks, per-chunk verifier scores) are written outside the repository.
