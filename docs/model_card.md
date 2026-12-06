# Model card: clinical-note specialty classifier (TF-IDF + logistic regression)

- **Model**: TF-IDF + multinomial logistic regression, class-weighted, C = 500
  (`src/train_baselines.py`)
- **Task**: single-label, multi-class (11 classes) classification of a clinical note's free
  text into its medical specialty
- **Owner**: Yuhan Zhang (Modelling lead), EXSU 500 Group 5, Fall 2026
- **Date**: Dec 5, 2026 (model choice recorded before the test run, issue #31)
- **Licence**: code MIT; data MTSamples, CC0
- **Reference**: `docs/results_validation.md`

## Why this model (decided on validation only, before the test run)

The linear SVM has the highest macro-F1 point estimate (0.875 against 0.862), but the paired
bootstrap difference is +0.013 with a 95% CI of -0.010 to +0.036, which includes zero, so the
two are statistically indistinguishable at this sample size. Logistic regression was chosen as
the deployed model for two reasons recorded here before any test data was read:

1. **Calibration.** ECE 0.059 against 0.102 for the SVM, so the confidence the interface shows
   is the more trustworthy of the two.
2. **Interpretability.** The per-class coefficients give the top contributing terms for a note
   directly, with no separate calibration layer in between, which is what the interface
   displays and what the course requires.

Both models are reported side by side in the comparison table; neither is described as better
than the other on macro-F1. Choosing on validation evidence only, before the test run, keeps
the decision free of test-set selection.

## Intended use

Decision support for document routing and referral intake. The model reads a clinical note
and proposes the most likely specialty; a human routing or triage coordinator reviews the
proposal and makes the decision. It is a course prototype for research and educational
purposes only. It is not a medical device and is not for clinical use.

## Out-of-scope and prohibited use

- No autonomous routing: a person must always be in the loop.
- No patient-facing use.
- No use on notes from sources other than the US medical-transcription style represented in
  MTSamples, or in languages other than English.

## Data

- MTSamples (`data/README.md`), CC0 as listed on Kaggle.
- 11 specialty classes; final labels in `labels/final_labels.csv` (manual validation plus a
  blind audit).
- 2,230 unique notes; frozen stratified 70/15/15 split, seed 42 (`splits/split_seed42.csv`).
- Known issues (README, `docs/data_cleaning.md`): filing-label noise, the Surgery overlap
  merged, duplicates kept within one split, rare classes.

## Training

- Features: TF-IDF, 1-2 grams, sublinear tf, min_df 2, no stopword removal, L2 normalised.
- Estimator: class-weighted multinomial logistic regression, max_iter 2000.
- Regularisation strength C = 500, selected on the validation split over a pre-declared grid
  (the grid was extended once, from a maximum of 100 to 2000, after the first sweep put the
  optimum on the boundary); evidence in `results/lr_c_sweep_42_val.json`.
- Fitted on the training split (1,560 notes) only. No test data was used for any choice.

## Evaluation (validation split, 335 notes)

| Metric | Value |
|---|---|
| Macro-F1 (primary) | 0.862 (95% CI 0.816 to 0.899) |
| Accuracy | 0.854 (95% CI 0.818 to 0.890) |
| AUROC (macro, one-vs-rest) | 0.985 |
| AUPRC (macro, one-vs-rest) | 0.922 |
| ECE (15 equal-width bins) | 0.059 |
| Macro sensitivity / specificity at 0.5 | 0.774 / 0.992 |

Per-class values: `results/metrics/tfidf_lr_42_val.json` and
`results/metrics/threshold_metrics_val.csv`.

## Evaluation (test split, 335 notes, read once on Dec 5)

| Metric | Value |
|---|---|
| Macro-F1 (primary) | 0.843 (95% CI 0.788 to 0.883) |
| Accuracy | 0.845 (95% CI 0.806 to 0.884) |
| AUROC (macro, one-vs-rest) | 0.988 |
| AUPRC (macro, one-vs-rest) | 0.931 |
| ECE (15 equal-width bins) | 0.055 |
| Macro sensitivity / specificity at 0.5 | 0.795 / 0.992 |

On test the linear SVM scores higher than this model (0.876 against 0.843, paired 95% CI
-0.067 to -0.007). The deployed model is unchanged: the choice was made on the validation
split before the test run, on calibration and interpretability, and is not revised after
seeing test numbers. Both models are reported. Full test results: `docs/results_test.md`.

The linear SVM (`results/metrics/tfidf_svm_42_val.json`) scores 0.875 macro-F1 with ECE 0.102
on the same split; the comparison is in `results/table_manuscript_val.md`. Test-set numbers are
added to this card after the single test run.

## Other models in the comparison (validation split, 335 notes)

Only the logistic regression above is deployed, and it is the model this card describes. The
public release (`v1.0`) bundles five trained artifacts: the two linear models described here
and in the comparison below, and the three ClinicalBERT seeds. Anyone downloading that release
should read the comparison table before choosing one; the deployed interface, the manuscript
results table and this card all name logistic regression. The full study compares five models;
these are the validation numbers, with the test numbers to follow after the single test run.

| Model | Validation macro-F1 (95% CI) | Test macro-F1 (95% CI) | ECE (val / test) | Role |
|---|---|---|---|---|
| TF-IDF + linear SVM (Platt) | 0.875 (0.831 to 0.910) | 0.876 (0.825 to 0.914) | 0.102 / 0.092 | classical, highest point estimate on both splits |
| **TF-IDF + logistic regression** | **0.862 (0.816 to 0.899)** | **0.843 (0.788 to 0.883)** | **0.059 / 0.055** | **deployed** |
| Bio_ClinicalBERT (3 seeds) | 0.805 (0.758 to 0.843) | 0.795 (0.742 to 0.833) | 0.208 / 0.198 | deep learning, one fixed recipe |
| Keyword rule (mutual information) | 0.157 (0.101 to 0.202) | 0.171 (0.105 to 0.220) | not meaningful | rule-based baseline |
| Majority class | 0.025 (0.019 to 0.030) | 0.025 (0.020 to 0.031) | not meaningful | reference line |

Full tables, per-class values and the leakage experiment: `docs/results_validation.md`,
`results/table_manuscript_val.md`, `results/summary_val.md`.

## Limitations

- One dataset, one source, one split; no external validation.
- Imbalanced and small classes: Psychiatry has 8 validation notes, Hematology-Oncology 14, so
  per-class figures there are noisy.
- Labels reflect how mtsamples.com filed each note, not a real routing workflow; the blind
  audit measured 13.8% disagreement (6.9% excluding definitional class merges).
- Under-confident: mean top-class confidence 0.806 against accuracy 0.854.
- The reported C is a selection maximum on validation, so its interval does not carry
  selection uncertainty.
- Two validation notes have a near-duplicate in the training split; removing the four
  near-duplicate-involved validation notes changes macro-F1 by 0.0023.

## Excluded populations and situations

Non-English clinical text; specialties outside the 11 MTSamples classes; notes from clinical
workflows or populations not represented in MTSamples. The model has not been evaluated for
any of these.

## Use of GenAI

See the Use of GenAI log in `docs/CONTRIBUTIONS.md`.
