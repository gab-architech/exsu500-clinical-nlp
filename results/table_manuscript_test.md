# Model comparison, test split (original text)

| Model | Macro-F1 (95% CI) | Accuracy (95% CI) | AUROC | AUPRC | ECE |
|---|---|---|---:|---:|---:|
| Majority class | 0.025 (0.020-0.031) | 0.161 (0.122-0.203) | degenerate | degenerate | degenerate |
| Keyword rule (MI, 2 per class) | 0.171 (0.105-0.220) | 0.179 (0.140-0.224) | degenerate | degenerate | degenerate |
| TF-IDF + logistic regression | 0.843 (0.788-0.883) | 0.845 (0.806-0.884) | 0.988 | 0.931 | 0.055 |
| TF-IDF + linear SVM (Platt) | 0.876 (0.825-0.914) | 0.875 (0.839-0.913) | 0.987 | 0.931 | 0.092 |
| Bio_ClinicalBERT (3 seeds) | 0.795 (0.742-0.833) | 0.805 (0.763-0.842) | 0.978 | 0.887 | 0.198 |

95% bootstrap CIs, 1000 resamples, seed 42, identical draws for every model. "Degenerate" marks models whose probabilities are one-hot, for which AUROC, AUPRC and ECE are not meaningful.

Near-duplicates: 6 of the 335 test notes have a near-duplicate (cosine >= 0.8) with the training split. The evaluator's "no near-duplicates" subset removes 9 test notes, because it also drops notes whose only partner is in the other held-out pile; those cannot leak into a test score. Removing them changes macro-F1 by at most 0.0039.

Logistic regression vs linear SVM: the difference in macro-F1 is +0.0324 (paired bootstrap 95% CI +0.0066 to +0.0667); on 2 notes only logistic regression is right and on 12 only the SVM is (exact McNemar p = 0.013, which tests the proportion of notes classified correctly, not the macro-F1 difference; the bootstrap interval is the macro-F1 test). The interval excludes zero, so on this split the linear SVM is ahead on macro-F1. The deployed model is still logistic regression, chosen on the validation split before this test run for its calibration and interpretability, and not revised after seeing these numbers.

The logistic-regression regularisation strength C was selected on the validation split over a pre-specified grid that was extended once, from a maximum of 100 to 2000, after the first sweep put the optimum on the boundary; the second sweep has an interior optimum at C = 500 (validation macro-F1 0.8623). The validation score is therefore a selection maximum and its confidence interval does not carry the selection uncertainty. Evidence: results/lr_c_sweep_42_val.json.

ClinicalBERT versus the linear models, paired on the same 335 notes with the three ClinicalBERT seeds averaged on each bootstrap draw: ClinicalBERT 0.795 versus the linear SVM 0.876, difference -0.0802 (95% CI -0.1288 to -0.0431), per-seed differences -0.095, -0.057, -0.089. Versus logistic regression the difference is -0.0478 (95% CI -0.0901 to -0.0085). The marginal intervals overlap, so the paired comparison is the one to quote. This compares one fixed 3-epoch fine-tuning recipe with two linear bag-of-words models on a task whose classes are defined by procedure and anatomy vocabulary; it is not a general claim about transformers.
