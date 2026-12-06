# Model comparison, test split

| Model | Notes | Seeds | Macro-F1 (95% CI) | SD | Accuracy (95% CI) | AUROC | AUPRC | ECE |
|---|---:|---:|---|---:|---|---:|---:|---:|
| clinicalbert | 335 | 3 | 0.795 (0.742 to 0.833) | 0.021 | 0.805 (0.763 to 0.842) | 0.978 | 0.887 | 0.198 |
| clinicalbert (no near-duplicates) | 326 | 3 | 0.795 (0.744 to 0.833) | 0.024 | 0.807 (0.767 to 0.844) | 0.978 | 0.884 | 0.198 |
| keyword_rule | 335 | 1 | 0.171 (0.105 to 0.220) |  | 0.179 (0.140 to 0.224) | 0.551 | 0.159 | 0.821 |
| keyword_rule (no near-duplicates) | 326 | 1 | 0.173 (0.114 to 0.226) |  | 0.184 (0.147 to 0.233) | 0.552 | 0.160 | 0.816 |
| majority | 335 | 1 | 0.025 (0.020 to 0.031) |  | 0.161 (0.122 to 0.203) | 0.500 | 0.091 | 0.839 |
| majority (no near-duplicates) | 326 | 1 | 0.026 (0.020 to 0.032) |  | 0.166 (0.126 to 0.212) | 0.500 | 0.091 | 0.834 |
| tfidf_lr | 335 | 1 | 0.843 (0.788 to 0.883) |  | 0.845 (0.806 to 0.884) | 0.988 | 0.931 | 0.055 |
| tfidf_lr (no near-duplicates) | 326 | 1 | 0.839 (0.783 to 0.880) |  | 0.840 (0.801 to 0.877) | 0.987 | 0.928 | 0.057 |
| tfidf_svm | 335 | 1 | 0.876 (0.825 to 0.914) |  | 0.875 (0.839 to 0.913) | 0.987 | 0.931 | 0.092 |
| tfidf_svm (no near-duplicates) | 326 | 1 | 0.872 (0.824 to 0.911) |  | 0.871 (0.831 to 0.908) | 0.987 | 0.928 | 0.093 |
| CLiGNet benchmark* | | | 0.279 | | | | | |

\* Reference only (Barman and Barman 2026): 40 raw MTSamples labels and a different split, so not directly comparable with our 11 classes.
Bootstrap: 1000 resamples, seed 42, same draws for every model. With several seeds, the CI is pooled: the seeds' scores are averaged on each draw. "No near-duplicates" excludes the 9 test notes listed in `results/near_duplicate_pairs.csv`.
