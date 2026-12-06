> Skeleton (Claude Code, Nov 21; numbers filled Dec 6). Owner: TBD. Page budget: about 1.5 pages.
> Sources: `docs/results_test.md`, `results/table_manuscript_test.md`, `results/summary_test.csv`, `docs/results_validation.md`, Fig 3

# V. Results

Numbers below are from the single test run (`results/test_runs.log`, commit `5894cbb`).
Validation numbers are in `docs/results_validation.md`; the two are compared in item 3.

- [ ] **Table 2: model comparison on test, 335 notes, 95% bootstrap CIs** (validation in a
      parenthetical or the appendix)

      | Model | Macro-F1 test | Validation |
      |---|---|---|
      | TF-IDF + linear SVM | 0.876 (0.825 to 0.914) | 0.875 |
      | TF-IDF + logistic regression (deployed) | 0.843 (0.788 to 0.883) | 0.862 |
      | Bio_ClinicalBERT, 3 seeds | 0.795 (0.742 to 0.833) | 0.805 |
      | Keyword rule | 0.171 (0.105 to 0.220) | 0.157 |
      | Majority class | 0.025 (0.020 to 0.031) | 0.025 |

- [ ] **Paired comparison: ClinicalBERT vs the linear models.** Test differences, three seeds
      averaged per bootstrap draw: ClinicalBERT minus SVM -0.080 (95% CI -0.129 to -0.043);
      ClinicalBERT minus logistic regression -0.048 (-0.090 to -0.009). Validation gave -0.070
      and -0.058. All paired intervals exclude zero, so the ordering is resolvable at this
      sample size.

- [ ] **Logistic regression vs linear SVM, and the model we deploy.** The paired difference is
      -0.032 on test (95% CI -0.067 to -0.007, McNemar p = 0.013), so on test the SVM is ahead;
      on validation the same comparison was +0.013 with an interval including zero. State both.
      Then state that the deployed model is logistic regression, chosen on the validation split
      before the test run for its calibration (ECE 0.055 against 0.092 on test) and because its
      coefficients explain a prediction directly, and that the choice was not revised after
      seeing test numbers (`docs/model_card.md`).

- [ ] **Table 3: leakage experiment (validation only).** Masking 24 specialty names changes
      macro-F1 by at most 0.0007 and at most 9 of 335 predictions; the keyword rule and
      majority rows are unchanged by construction.

- [ ] **Fig 3: model comparison with CIs** (`scripts/make_figure3_comparison.py`).

- [ ] **Near-duplicates.** 9 of 335 test notes sit in a cross-pile near-duplicate pair;
      dropping them changes macro-F1 by at most 0.0039, so the ranking is not an artefact.

- [ ] **Fig 4 and error analysis: the deployed model on test.**
      `figures/tfidf_lr_42_test_confusion.png`. General Medicine is the weakest class, and the
      two families fail it in opposite directions: the linear models over-predict it (LR
      precision 0.585, recall 0.884, 65 notes predicted as General Medicine, 22 of the errors
      pulled in from other classes), while ClinicalBERT misses 29 of 43 of its notes (recall
      0.326). Three to four sentences is enough.

- [ ] **Calibration.** Reliability curves are in `figures/*_test_reliability.png`; the three
      probabilistic models are under-confident, ECE 0.055 (LR), 0.092 (SVM) and 0.198
      (ClinicalBERT). The one-hot baselines have no meaningful calibration curve.
