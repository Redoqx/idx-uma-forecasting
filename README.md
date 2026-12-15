# idx-uma-forecasting

Code for an exploratory study that forecasts the onset of **Unusual Market Activity (UMA)**
announcement episodes on the Indonesia Stock Exchange (IDX). It also evaluates how those
forecasts behave as daily alert lists under a fixed review budget.

- **Task:** predict whether an equity enters a new UMA episode within the next 1, 3 or 5 trading
  sessions, using seven trailing daily price and volume features.
- **Scorers:** logistic regression, random forest, XGBoost, and single-feature rules.
- **Data:** 192 sampled IDX equities. Development uses 2024, validation January–June 2025, and
  test July 2025–September 2026.
- **Protocol-locked check:** the frozen models were also scored on 599 equities that no model
  had scored, under a protocol hashed before any of their data was downloaded.

> **Read this first.** The test period was inspected by an earlier baseline run, so the
> test-period results are exploratory, not confirmatory. The protocol-locked check covers
> new equities over the *same* period, not new time. See *Limitations* below.

---

## 1. Repository layout

| Folder | What it does |
|---|---|
| `pilot/` | Retrieves the IDX UMA archive and Yahoo Finance daily bars; time-rule tests |
| `baseline_p09/` | Samples the cohort and builds the feature panel (`lengkapi_data.py`); earlier baseline run |
| `eksperimen/` | Main pipeline (`jalankan_eksperimen.py`), statistics, configs, contract tests |
| `hasil_eksperimen/*_20261208/` | Post hoc analyses: single-feature rules, prevalence, attrition |
| `holdout_20261215/` | Protocol-locked evaluation of the frozen models on unscored equities |
| `analisis_revisi/tools/` | Analyses added during revision: alert budgets, episode tests, Holm, permutation importance, figures |
| `paper_uma/tools/` | Figure script for the earlier manuscript layout |
| `tools/` | `verify_artifacts.py`: checks release assets and the protocol lock |

Folder and file names follow the original working layout, so relative paths in the scripts work
unchanged. Several names are in Indonesian:

| Indonesian | English | Indonesian | English |
|---|---|---|---|
| `eksperimen` | experiment | `hasil` | results |
| `jalankan` | run | `kebijakan alarm` | alarm policy |
| `lengkapi data` | complete the data | `kurva anggaran` | budget curve |
| `unduh dan bangun` | download and build | `selisih episode` | episode difference |
| `evaluasi` | evaluation | `kontras` | contrast |
| `uji reproduksi` | reproduction test | `permutasi dan kegagalan` | permutation and failures |
| `protokol` / `kunci` | protocol / lock | `penyimpangan` | deviation |
| `emiten` | listed company | `analisis atrisi` | attrition analysis |

## 2. Setup

Python 3.12 is recommended (later versions also work).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt     # exact versions used by the frozen run
# or: pip install -r requirements.txt    # version ranges
```

**Pin scikit-learn 1.9.1 and xgboost 3.3.0** when loading the released models. Other versions
can warn or change predictions. PyTorch is needed only for the earlier baseline's neural model
in `baseline_p09/`.

## 3. Getting the data

The repository holds code only. Data and outputs are attached to the GitHub release
(`SHA256SUMS.txt` lists their hashes). **Each asset unzips into a different folder:**

| Release asset | Unzip into | Contents |
|---|---|---|
| `uma_run_penelitian_revisi_giga_v1.zip` | `hasil_eksperimen/` | Frozen run: configs, predictions, the 27 final models, bootstrap outputs, SHA-256 manifest |
| `uma_analisis_tambahan_20261208.zip` | `hasil_eksperimen/` | Outputs of the post hoc analyses |
| `uma_data_label_kohort.zip` | `baseline_p09/data_expanded/` | Cohort list, UMA archive and episodes, session calendar, coverage, download failures |
| `uma_holdout_dan_revisi_20261215.zip` | repository root | Holdout scores and results, announcement lists (factual fields only), logs; revision analysis outputs |

```bash
sha256sum -c SHA256SUMS.txt
unzip uma_run_penelitian_revisi_giga_v1.zip -d hasil_eksperimen/
unzip uma_analisis_tambahan_20261208.zip     -d hasil_eksperimen/
unzip uma_data_label_kohort.zip              -d baseline_p09/data_expanded/
unzip uma_holdout_dan_revisi_20261215.zip    -d .
python tools/verify_artifacts.py
```

`verify_artifacts.py` checks every file in the frozen-run manifest. It also follows the holdout
lock chain: lock file → protocol hash → code hashes → frozen model hashes. The 3,384
cross-validation checkpoints (2 GB) listed in the manifest are not in the release and are reported
as such, not as failures.

**Raw prices and feature panels are not redistributed.** Rebuild them from the public sources
(section 5). Prices come from Yahoo Finance and can be revised after retrieval. The live IDX
archive also drops old records: the October–December 2023 announcements were no longer listed
on 15 December 2026. A rebuild today may therefore differ slightly from the panel used in the
study. The released cohort, label, and episode files are the reference.

## 4. What you can check without rebuilding anything

After section 3:

```bash
python tools/verify_artifacts.py                  # hashes and lock chain
python -m unittest discover -s pilot/tests -v     # time-rule tests
```

The contract tests in `eksperimen/` read the feature panel. Run them after section 5, when they
should all pass (11 tests):

```bash
python -m unittest discover -s eksperimen -p 'test_*.py' -v
```

- **Released outputs.** Predictions for every test stock-day are in
  `hasil_eksperimen/penelitian_revisi_giga_v1/test_predictions_h{1,3,5}.csv`. Holdout scores are
  in `holdout_20261215/hasil/A/scores_h{1,3,5}.csv`.
- **Final models.** These are scikit-learn and XGBoost estimators in `fits/*_final_seed*.joblib`.
  Load them with `joblib.load` and the pinned versions from section 2.

## 5. Rebuilding the feature panel

Section 6 needs this step. It requires internet access to IDX and Yahoo Finance.

```bash
python baseline_p09/lengkapi_data.py
```

This writes `baseline_p09/data_expanded/processed/panel_with_splits.csv`. Downloads are cached
under `data_expanded/raw/`, so an interrupted run can simply be restarted.

`holdout_20261215/uji_reproduksi.py` checks that the holdout panel builder reproduces this
panel exactly: same rows, labels and episodes, with feature differences below 1e-14.

## 6. Reproducing the results

Run from the repository root. Each script writes only inside its own folder.

| Result | Command | Output |
|---|---|---|
| Frozen run (models, test metrics, bootstrap) | `python eksperimen/jalankan_eksperimen.py run --config eksperimen/config_penelitian_revisi.json --out hasil_eksperimen/<new_run>` | `hasil_eksperimen/<new_run>/` |
| Single-feature rules, prevalence, attrition | `python hasil_eksperimen/<analysis>_20261208/<script>.py` (see each folder's README) | same folder |
| Alarm policies, daily budget curve, episode tests (McNemar), Holm, episode reconciliation, figures | `python analisis_revisi/tools/analisis_revisi.py` | `analisis_revisi/hasil/`, `analisis_revisi/figures/` |
| Permutation importance and missed-episode diagnostics | `python analisis_revisi/tools/permutasi_dan_kegagalan.py` | `analisis_revisi/hasil/` |
| Supplementary tables (LaTeX) | `python analisis_revisi/tools/buat_tabel_suplemen.py` | `analisis_revisi/supplement_tables.tex` |
| Protocol-locked holdout | see section 7 | `holdout_20261215/hasil/A/` |

**The full training run is expensive.** It covers 1,620 search fits and 27 final fits, and was
run on a lab server. To check the analyses, use the released run instead of retraining.

**Randomness is fixed.** The model seeds are 42, 123 and 2026. Bootstraps use 2,000 resamples
with seed 2026.

## 7. Protocol-locked holdout

`protokol_holdout.json` was written and hashed (`KUNCI_PROTOKOL.json`, 2026-12-15 00:57 UTC)
before any holdout data was downloaded. It fixes the following:
- the equities;
- the endpoints, with the primary one being ΔAP of random forest minus the development-selected
  rule at h = 3;
- the hashes of the evaluation code and of every frozen model.

Models, thresholds and rules were not changed.

```bash
python holdout_20261215/unduh_dan_bangun.py A      # download and build the holdout panel (restartable)
python holdout_20261215/evaluasi.py holdout_20261215/data/A/panel.csv \
       baseline_p09/data_expanded/processed/observed_sessions.csv holdout_20261215/hasil/A
python holdout_20261215/holm_A.py                  # Holm adjustment over the four contrasts
```

**Deviation.** The protocol also defined a later-sessions extension (`B`). It was not evaluated
because the IDX archive held no announcements after 30 October 2026 when retrieved. This
deviation was recorded before any B score was computed; see `PENYIMPANGAN_PROTOKOL.md`.

## 8. Limitations

- **Test period previously inspected.** An earlier run scored the same test period. Test-period
  results are exploratory, and the analyses in `analisis_revisi/` and `*_20261208/` are post hoc.
- **Same period in the holdout.** It tests generalisation across equities, not across time.
- **Survivorship.** The cohort uses equities listed today, so delisted equities are missing.
- **Label definition.** Labels are the exchange's own UMA announcements, not ground-truth
  manipulation.

## 9. License and citation

- **Code:** MIT License (`LICENSE`).
- **Release data and results:** CC BY 4.0 (`LICENSE-DATA.md`). This does not cover the
  third-party sources (IDX announcements, Yahoo Finance prices).
- **Citation:** see `CITATION.cff` or the Zenodo record linked from this repository. The paper
  citation will be added after publication.
