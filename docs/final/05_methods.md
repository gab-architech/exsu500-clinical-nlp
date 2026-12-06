> Skeleton (Claude Code, Nov 21). Owner: TBD. Page budget: about 1.25 pages. Draft due Tue Dec 8.
> Sources: `docs/clinicalbert_pipeline.md`, `docs/results_validation.md` sections 1 to 3, `src/train_baselines.py`, `src/train_clinicalbert.py`, `src/evaluate.py`

# IV. Methods

- [ ] Five models and why each (baseline, classical, deep)
- [ ] **Which model is deployed, decided on validation only before the test run:** the linear
      SVM has the higher macro-F1 point estimate (0.875 against 0.862) but the paired bootstrap
      difference is +0.013 (95% CI -0.010 to +0.036), which includes zero, so the two are
      statistically indistinguishable. Logistic regression is deployed for its better
      calibration (ECE 0.059 against 0.102) and because its per-class coefficients explain a
      prediction directly; both appear in the comparison table and neither is called better on
      macro-F1 (`docs/model_card.md`, issue #31)
- [ ] Training details, the two validation-selected choices (LR C; ClinicalBERT epoch)
- [ ] Masking experiment (option C, 24 terms, 10.8% of notes)
- [ ] Metrics: macro-F1 primary, AUROC, AUPRC, sensitivity and specificity at 0.5, ECE; bootstrap CIs; seeds
- [ ] Test set read once, in the single test run (Dec 5) (`results/test_runs.log`)
- [ ] Compute: Colab T4, about 2.5 min per ClinicalBERT run
