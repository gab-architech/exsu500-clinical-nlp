> Skeleton (Claude Code, Nov 21). Owner: TBD. Page budget: about 1.5 pages. Draft due Tue Dec 8.
> Sources: `results/summary_test.md` (after the Dec 5 test run), `results/table_*.md`, `docs/results_validation.md`, Fig 3, confusion matrix and reliability figures

# V. Results

- [ ] Table 2: model comparison on **test** with 95% CIs (validation in a column or the appendix)
- [ ] Paired comparison: ClinicalBERT vs the linear models
- [ ] Logistic regression vs linear SVM: state the paired difference with its CI and that it
      includes zero, so no ranking is claimed; name logistic regression as the deployed model
      and give the two validation-only reasons (calibration ECE 0.059 against 0.102;
      per-class coefficients explain a prediction directly). Chosen before the test run
      (`docs/model_card.md`)
- [ ] Table 3: leakage experiment (validation)
- [ ] Fig 3: model comparison with CIs (`scripts/make_figure3_comparison.py`)
- [ ] Error analysis: confusion matrix of the best model, main confusions
- [ ] Calibration: reliability curve, under-confidence
