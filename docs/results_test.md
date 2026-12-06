# Test results: the single test run

Author: Yuhan Zhang (Modelling lead)
Date: Dec 6, 2026
Scope: the test split, read once, after the model choice was recorded (`docs/model_card.md`,
commit `f267dc7`).

## 1. Protocol

The test split was read exactly twice by design: once to write predictions
(`src/predict_test.py --final`), once to score them (`src/evaluate.py --split test --final`).
Both runs are logged in `results/test_runs.log`, two lines, both at commit `5894cbb`:

```
2026-12-06T03:54:43+00:00  commit=5894cbb  majority,keyword_rule,tfidf_lr,tfidf_svm,clinicalbert
2026-12-06T03:56:00+00:00  commit=5894cbb  7 prediction files
```

Order of operations inside `--final` (the same as review issue #29 asked for): load every
model, re-predict the validation split and compare against the committed validation
predictions, append to the log, and only then read test. All five models reproduced their
validation macro-F1 exactly on the run machine (0.8623, 0.8750, 0.7892, 0.8098, 0.8155) before
the test split was opened.

Environment: Google Colab, one Tesla T4 (15 GB), `torch 2.14.1+cu130`, `transformers 5.22.1`,
`scikit-learn 1.6.1`, `numpy 2.4.6`, `pandas 2.2.3`, Python 3.13.18 from the pinned
`requirements.txt`. Models: the two TF-IDF `.joblib` pipelines and the three ClinicalBERT
checkpoints, fetched from the public release `v1.0` and verified against the committed
validation predictions.

`evaluate.py` prints `WARNING: the test set has already been evaluated 1 time(s)` on this run.
That is expected and not a second read: the log's first line was written by `predict_test.py`,
and the check counts every line in the file rather than only its own. The log has exactly two
lines, one per script.

## 2. Results (test, 335 notes)

| Model | Macro-F1 (95% CI) | Accuracy (95% CI) | AUROC | AUPRC | ECE |
|---|---|---|---|---|---|
| Majority class | 0.025 (0.020 to 0.031) | 0.161 (0.122 to 0.203) | degenerate | degenerate | degenerate |
| Keyword rule | 0.171 (0.105 to 0.220) | 0.179 (0.140 to 0.224) | degenerate | degenerate | degenerate |
| **TF-IDF + logistic regression (deployed)** | **0.843 (0.788 to 0.883)** | **0.845 (0.806 to 0.884)** | **0.988** | **0.931** | **0.055** |
| TF-IDF + linear SVM | 0.876 (0.825 to 0.914) | 0.875 (0.839 to 0.913) | 0.987 | 0.931 | 0.092 |
| Bio_ClinicalBERT (3 seeds) | 0.795 (0.742 to 0.833) | 0.805 (0.763 to 0.842) | 0.978 | 0.887 | 0.198 |

ClinicalBERT per seed: 0.781, 0.819, 0.787; standard deviation across seeds 0.021.

Sensitivity and specificity at the 0.5 threshold, macro over 11 classes:
`table_threshold_metrics_test.md` (LR 0.795 / 0.992; SVM 0.831 / 0.993; ClinicalBERT
0.676, 0.615, 0.705 / 0.993, 0.996, 0.992).

## 3. Validation against test

| Model | Validation macro-F1 | Test macro-F1 | Change |
|---|---:|---:|---:|
| Majority class | 0.025 | 0.025 | 0.000 |
| Keyword rule | 0.157 | 0.171 | +0.014 |
| TF-IDF + logistic regression | 0.862 | 0.843 | -0.019 |
| TF-IDF + linear SVM | 0.875 | 0.876 | +0.001 |
| Bio_ClinicalBERT (3 seeds) | 0.805 | 0.795 | -0.010 |

Nothing moved far. A large jump on test would have suggested leakage; a large drop would have
suggested the validation split was unrepresentative. Neither happened. The one visible change
is that the gap between the two linear models reversed sign: on validation the SVM led by
0.013 with an interval including zero, on test it leads by 0.032 with an interval excluding
zero. That is a fact about this test set at this size, not a reason to revisit the choice.

## 4. Paired comparisons on test

Paired on the same 335 notes, 1,000 bootstrap resamples, seed 42, identical draws.

| Comparison | Difference in macro-F1 | 95% CI |
|---|---:|---|
| Logistic regression minus SVM | -0.0324 | -0.0667 to -0.0066 |
| ClinicalBERT minus SVM | -0.0802 | -0.1288 to -0.0431 |
| ClinicalBERT minus logistic regression | -0.0478 | -0.0901 to -0.0085 |

McNemar, logistic regression against the SVM: 2 notes only logistic regression gets right, 12
only the SVM, exact p = 0.013. On this split all three paired intervals exclude zero, so on
test the ranking is resolvable at this sample size: SVM above logistic regression above
ClinicalBERT.

**The deployed model is still logistic regression.** It was chosen on the validation split
before the test run, on calibration (ECE 0.055 against 0.092 on test, matching the validation
margin) and on interpretability. The choice was not revised after seeing test numbers, and the
manuscript reports both models rather than claiming the deployed one has the highest macro-F1.

## 5. Near-duplicate sensitivity

Nine of the 335 test notes appear in a cross-pile near-duplicate pair (cosine >= 0.8), six of
them with a training note. Removing all nine changes macro-F1 by at most 0.0039 across the five
models, so the ranking is not an artefact of near-duplicates; the numbers are in
`summary_test.csv` under `excl_near_dup`.

## 6. Error analysis

The weakest class for every model is General Medicine, and the two model families fail it in
opposite directions:

| Model | General Medicine precision | recall | F1 | notes predicted as General Medicine |
|---|---:|---:|---:|---:|
| TF-IDF + logistic regression | 0.585 | 0.884 | 0.704 | 65 |
| TF-IDF + linear SVM | 0.691 | 0.884 | 0.776 | 55 |
| ClinicalBERT seed 42 | 0.667 | 0.326 | 0.438 | 21 |

The linear models over-predict General Medicine: 22 of their errors are notes from another
class pulled into it (Obstetrics/Pediatrics 6, Cardiovascular/Pulmonary 6,
Urology/Nephrology 4, Gastroenterology 4, Psychiatry 2). ClinicalBERT makes the opposite
error and misses 29 of the 43 true General Medicine notes. On validation ClinicalBERT's misses
went mostly to Orthopedic (10 of 43); on test they spread more evenly.

ClinicalBERT's remaining confusions are small: Orthopedic to Radiology 2, Orthopedic to
ENT/Ophthalmology 2, General Medicine to Gastroenterology 2. The confusion matrix for the
deployed model is `figures/tfidf_lr_42_test_confusion.png`; the ClinicalBERT matrices are the
three `figures/clinicalbert_{42,43,44}_test_confusion.png`.

## 7. What these numbers do not show

- One test set of 335 notes from one source, scored once. The intervals are bootstrap
  intervals on that fixed sample; they do not cover a new hospital, a new filing convention or
  a new set of specialties.
- The deployed model was selected on validation and is not the highest-scoring model on test.
  Anyone quoting "the best model" should quote the SVM's 0.876; anyone using the interface is
  using the logistic regression at 0.843.
- Small classes stay small: Psychiatry has 7 test notes, Hematology-Oncology 14, so per-class
  numbers there move by tens of points on one or two notes.
- The ClinicalBERT figure is one fixed 3-epoch recipe with no hyperparameter search, so its
  deficit is a statement about that recipe.

## 8. Artifacts

| Path | Content |
|---|---|
| `results/preds_{majority,keyword_rule,tfidf_lr,tfidf_svm}_42_test.csv` | Per-note predictions, 335 rows, 11 class probabilities |
| `results/preds_clinicalbert_{42,43,44}_test.csv` | The three ClinicalBERT seeds |
| `results/test_runs.log` | The two `--final` invocations, timestamps and commit |
| `results/metrics/*_test.json` | Every test metric, both subsets, per model and seed |
| `results/summary_test.csv`, `summary_test.md` | Full comparison |
| `results/table_manuscript_test.md` | Manuscript table with the paired comparisons |
| `results/table_threshold_metrics_test.md` | Macro sensitivity and specificity at 0.5 |
| `figures/*_test_*.png` | Confusion matrix, reliability diagram and per-class F1 per model |

## 9. Reproduction

```bash
python src/predict_test.py --verify         # load every model, check against validation
python src/predict_test.py --final          # the one test read
python src/validate_predictions.py results/preds_*_test.csv
python src/evaluate.py --split test --final
python scripts/make_results_tables.py --split test
python scripts/class_threshold_metrics.py --split test
```

Re-running the `--final` commands is a second read of the test set and must be disclosed.
