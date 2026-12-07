# Clinical Note Specialty Classification

EXSU 500 Fundamentals of AI in Medicine, McGill University, Fall 2026
**Group:** 5
**Team:** Gabriel Barrere, Yuhan Zhang, Jessica Oentoro, Karman Kang

> **Course prototype for research and educational purposes only. Not a medical device. Not for clinical use.**

## At a glance

| | |
|---|---|
| **Problem** | Route clinical documents to the right specialty team |
| **Task** | Predict the medical specialty of a note from its free text |
| **Task type** | Single-label, multi-class text classification (11 classes; final list confirmed by manual validation) |
| **Dataset** | MTSamples medical transcriptions, ~5,000 notes, ~40 raw specialty labels |
| **Licence** | CC0: Public Domain (as listed on Kaggle) |
| **Access** | Public download with a free Kaggle account, no credentialing or data use agreement |
| **Privacy** | Sample transcriptions, not real patient records, no PHI |
| **Live demo** | [specialty-router-demo.onrender.com](https://specialty-router-demo.onrender.com) (TF-IDF + logistic regression; built by Karman Kang and Yuhan Zhang). Course prototype, not for clinical use. The free host sleeps when idle, so the first load can take a minute |

## Problem

Clinical documents and referrals must reach the right specialty team. Misrouted documents delay care and create manual rework for referral intake and health information management staff. We classify a note's specialty from its text alone, as decision support for routing teams, with a human always in the loop.

**Research question:** Under a leakage-controlled evaluation, how accurately can a clinical note's medical specialty be predicted from its free text, how do model families compare, and how much does performance change when label strings in the text are masked?

## Dataset

**MTSamples** ([Kaggle: Medical Transcriptions, tboyle10](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions), file `mtsamples.csv`), scraped from [mtsamples.com](https://www.mtsamples.com).
Columns: `description`, `medical_specialty`, `sample_name`, `transcription`, `keywords`.

The data is **not stored in this repo**. Download steps: [`data/README.md`](data/README.md).

**Known issues, all addressed in the cleaning pipeline below:**

1. Some labels are document types, not specialties (e.g. "Discharge Summary").
2. "Surgery" (~22% of rows) overlaps with surgical subspecialties.
3. Some transcriptions are duplicated under several labels.
4. `keywords`, `description` and, in 8.7% of notes, the transcription itself reveal the label (leakage).
5. Several specialties have very few samples.

The class mapping, deduplication, Surgery handling and leakage control were decided after EDA and are documented in [docs/data_cleaning.md](docs/data_cleaning.md); the final dataset is frozen before any model is trained.

## Data cleaning pipeline

| Step | Action | Tool / rule | Remaining | Change |
|---|---|---|---|---|
| 0 | Raw dataset | none | 4,999 rows | |
| 1 | Strip leading spaces in labels | `str.strip()` | 4,999 rows | 0 |
| 2 | Drop rows with no transcription | `.notna()` filter | 4,966 rows | -33 |
| 3 | Drop document-type labels (6 labels) | label blacklist | 4,028 rows | -938 |
| 4 | Drop the Surgery label | byte-level duplicate matching (1,039 of 1,088 rows are identical to another specialty's note) | 2,940 rows | -1,088 |
| 5 | Deduplicate to unique note texts | `normalize_text` + `groupby` | 2,279 texts (+48 surgery-only) | |
| 6 | Manual review of conflicting notes (Jessica Oentoro, Karman Kang) | offline browser tool; keyword-rule first pass (48.5% agreement with human labels) | 606 texts reviewed | |
| 7 | Map raw labels to 11 final classes | `CLASS_MAP` + thyroid-surgery rule + `text_id` | **2,230 notes** (2,327 candidates - 97 excluded) | |
| | ↳ of which 97 texts are excluded here: 65 no specialty home (incl. 14 Bariatrics surgery notes) + 4 reviewer DROP + 21 general surgery + 7 thyroid surgery | | | |

Pipeline figure: [`figures/fig2_cleaning_flow.png`](figures/fig2_cleaning_flow.png).

Final class distribution:

| Class | Notes | Share |
|---|---:|---:|
| Cardiovascular / Pulmonary | 358 | 16.1% |
| Orthopedic | 345 | 15.5% |
| General Medicine | 286 | 12.8% |
| ENT / Ophthalmology | 221 | 9.9% |
| Gastroenterology | 204 | 9.1% |
| Urology / Nephrology | 198 | 8.9% |
| Neurology | 194 | 8.7% |
| Obstetrics / Gynecology / Pediatrics | 174 | 7.8% |
| Radiology | 105 | 4.7% |
| Hematology - Oncology | 95 | 4.3% |
| Psychiatry / Psychology | 50 | 2.2% |
| **Total** | **2,230** | 100% |

Full rationale, tools and keyword tables: [docs/data_cleaning.md](docs/data_cleaning.md).

## Approach

**Models:** majority-class reference line + a keyword-rule baseline (mutual-information-selected keywords, voting, majority fallback); TF-IDF + logistic regression and TF-IDF + linear SVM; fine-tuned ClinicalBERT. Original proposal with literature: [docs/model_proposal.md](docs/model_proposal.md).

**Evaluation protocol**
- Stratified 70/15/15 train / validation / test split (1,560 / 335 / 335 notes, seed 42), with duplicates kept within one split
- Test set used **once**, at the end. All tuning on validation.
- Primary metric: **macro-F1**. Secondary: per-class precision, recall, F1; one-vs-rest AUROC and AUPRC.
- Uncertainty: three seeds for ClinicalBERT and bootstrap 95% confidence intervals (1,000 resamples), with paired comparisons between models
- Confusion matrix with error analysis, plus a reliability diagram and ECE for calibration
- Leakage checks: the label-masking experiment (24 specialty names masked) and a near-duplicate analysis across splits

## Results (test set)

Single run on the held-out test split (335 notes), read once after every model was frozen (`results/test_runs.log`, commit `5894cbb`). All tuning used the validation split.

| Model | Macro-F1 (95% CI) | Accuracy (95% CI) | ECE | Validation macro-F1 |
|---|---|---|---:|---:|
| TF-IDF + linear SVM | 0.876 (0.825 to 0.914) | 0.875 (0.839 to 0.913) | 0.092 | 0.875 |
| **TF-IDF + logistic regression (deployed)** | **0.843 (0.788 to 0.883)** | **0.845 (0.806 to 0.884)** | **0.055** | **0.862** |
| Bio_ClinicalBERT (3 seeds) | 0.795 (0.742 to 0.833) | 0.805 (0.763 to 0.842) | 0.198 | 0.805 |
| Keyword rule | 0.171 (0.105 to 0.220) | 0.179 (0.140 to 0.224) | | 0.157 |
| Majority class | 0.025 (0.020 to 0.031) | 0.161 (0.122 to 0.203) | | 0.025 |

95% bootstrap CIs, 1,000 resamples, same draws for every model. ECE is not shown for the two baselines because their probabilities are one-hot.

- On test, the linear SVM is ahead of logistic regression (paired difference +0.032, 95% CI +0.007 to +0.067); on validation the two were tied. The deployed model is logistic regression, chosen on validation **before** the test run for its calibration and interpretable coefficients, and not revised afterwards ([model card](docs/model_card.md)).
- ClinicalBERT is behind both linear models (vs SVM: -0.080, 95% CI -0.129 to -0.043), for one fixed 3-epoch recipe.
- Masking 24 specialty names in the text changes validation macro-F1 by at most 0.0007, and removing near-duplicate test notes changes test macro-F1 by at most 0.0039.

Figure: [`figures/fig3_model_comparison_test.png`](figures/fig3_model_comparison_test.png). Full report: [docs/results_test.md](docs/results_test.md) (validation: [docs/results_validation.md](docs/results_validation.md)).

## How to reproduce

1. Install the pinned environment: `pip install -r requirements.txt` (Python 3.11 or later; the Colab runs used 3.13).
2. Download `mtsamples.csv` from Kaggle into `data/` ([data/README.md](data/README.md)). The data is never committed.
3. Run the numbered pipeline in [docs/run_order.md](docs/run_order.md): cleaning and split (frozen in `splits/split_seed42.csv`), baselines locally on CPU, ClinicalBERT on a Colab GPU, then evaluation, tables and figures.
4. The test split is read once, by `src/predict_test.py --final`; every such run is logged in `results/test_runs.log`. Re-running it adds a line to that log, and the evaluator warns about it.

Without retraining or touching the test split again, the committed metrics in `results/` rebuild every test table and figure: `python scripts/make_results_tables.py --split test` and `python scripts/make_figure3_comparison.py --split test`. Validation metrics can be recomputed freely with `python src/evaluate.py --split val`.

## Repository

```
README.md
LICENSE                          MIT
requirements.txt                 pinned versions (from the Colab run logs)
data/README.md                   download instructions (data itself is gitignored)
notebooks/
  01_data_check.ipynb            dataset loads, class balance, lengths, duplicates
  02_eda.ipynb                   EDA and data cleaning
  05_clinicalbert_masked.ipynb   the masked ClinicalBERT run
src/                             the pipeline, numbered in docs/run_order.md
scripts/                         split, near-duplicate, table and figure scripts
splits/split_seed42.csv          frozen 70/15/15 split, seed 42 (no text)
labels/                          final labels and blind-review labels (no text)
results/                         predictions, metrics, run logs, tables (no data)
figures/                         manuscript and evaluation figures
app/                             the deployed interface (TF-IDF + logistic regression)
docs/
  run_order.md                   numbered pipeline, step by step
  data_cleaning.md               cleaning decisions and rationale
  results_validation.md          validation report
  results_test.md                test report (single run)
  model_card.md                  best-model card (TF-IDF + logistic regression)
  CONTRIBUTIONS.md               CRediT + Use of Generative AI statements
  final/                         final manuscript, one file per section
```

## Team roles

| Role | Member |
|---|---|
| Data lead, team coordinator | Gabriel Barrere |
| Modelling lead | Yuhan Zhang |
| Writing lead | Jessica Oentoro |
| Interface lead, writing support | Karman Kang |

All members contribute code and writing and commit under their own accounts.

## Status

**October 2, 2026:** topic and dataset selected, repo set up.

**October 26, 2026:** EDA and label cleaning complete: final dataset of 2,230 notes across 11 classes. The pipeline and every decision are documented in [docs/data_cleaning.md](docs/data_cleaning.md).

**November 20, 2026:** validation runs done for every model ([docs/results_validation.md](docs/results_validation.md)).

**December 5, 2026:** single test-set run done; results above. The deployed interface runs TF-IDF + logistic regression.

## Timeline to the final submission

Team-agreed dates, revised Dec 4 (course deadline: Fri Dec 11).

| Date | Milestone |
|---|---|
| Fri Nov 20 | Validation runs done for every model (validation split only) ✅ |
| Sat Dec 5 | Single `--final` test-set run; manuscript section owners named |
| Tue Dec 8 | Full manuscript draft |
| Wed Dec 9 | Video recorded |
| Thu Dec 10 | Final read-through |
| Fri Dec 11 | Submission (course deadline) |

## Use of Generative AI statement

| Tool + version | Date | Used for | How output was verified |
|---|---|---|---|
| Claude Code, Claude Opus 5.5 | Sep 27 to Oct 9 | repo setup, README, data README, CLAUDE.md conventions, 01_data_check configuration | verified by review and a Colab run |
| Claude (Anthropic, Claude Opus 5.5), via the Claude desktop app and Claude Code | Sep 27 to Dec 4 (whole project, ongoing) | initial literature search and draft summaries of candidate papers; reference first drafts of report sections; code for the blind-review statistics, data split, near-duplicate check, evaluation harness and figures; numbers sheet; document assembly in the IEEE template; the masked-run notebook, the final manuscript skeleton and Figure 3; repository administration and issue tracking | every cited paper read in full by a named team member, who verified or rewrote its note; sections reviewed and rewritten by their owners; scripts tested on dummy predictions and cross-checked against scikit-learn; numbers checked against `docs/midterm_numbers.md` |
| Claude Code (Anthropic CLI; model backend selected per session: claude-sonnet-5.5 and kimi-k3) | Oct 15 to Nov 5 | EDA and the data cleaning pipeline, the review tools, drafts of literature notes and the model proposal (each then reviewed and finalized by the modelling lead), and a targeted audit of the first-pass labels (3 suspicious labels flagged, each correction confirmed by the modelling lead). No AI assigned a final label. | pipeline re-run top to bottom (2,230 notes, 11 classes); session logs available to the instructors on request |
| ChatGPT, GPT-6 | Nov 9 to Nov 11 | assisted with related work writing | verified by group members |
| ChatGPT, GPT-6 | Nov 28 | assisted with scriptwriting | read and verified by all group members |
