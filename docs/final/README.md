# Final manuscript (due Fri Dec 11; full draft Tue Dec 8)

IEEE conference two-column, **6 to 8 pages, references included** (spec section 7.1); shorter than 6 or longer than 8 is penalised. Submit the PDF **and** the editable source. One file per section, each with a named owner. Assembled in the IEEE Word template at the end (like `docs/midterm/`).

## Sections

| File | Section | Budget | Owner | Status |
|---|---|---|---|---|
| `00_title_authors.md` | Title, authors | | TBD | skeleton |
| `01_abstract.md` | Abstract (max 250 words) | 0.25 p | TBD | skeleton |
| `02_introduction.md` | I. Introduction and clinical motivation | 0.75 p | TBD | skeleton |
| `03_related_work.md` | II. Related work | 0.75 p | Karman | drafted Nov 24 |
| `04_data.md` | III. Data | 1 p | TBD | skeleton |
| `05_methods.md` | IV. Methods | 1.25 p | TBD | skeleton |
| `06_results.md` | V. Results | 1.5 p | TBD | skeleton |
| `07_discussion_limitations.md` | VI. Discussion and limitations | 1 p | TBD | skeleton |
| `08_conclusion.md` | VII. Conclusion | 0.25 p | TBD | skeleton |
| `09_credit_genai.md` | CRediT and Use of GenAI | 0.25 p (assume it counts) | TBD | skeleton |
| `10_references.md` | References | 1 p | TBD | skeleton |

## Figures and tables

| Item | Content | Source | Status |
|---|---|---|---|
| Fig 1 | Class distribution | `scripts/make_figure1.py` | ready |
| Fig 2 | Cleaning flow | `scripts/make_figure2_cleaning_flow.py` | ready |
| Fig 3 | Model comparison, macro-F1 with 95% CI | `scripts/make_figure3_comparison.py --split test` | script ready; test numbers Dec 5 |
| Fig 4 | Confusion matrix of the best model (error analysis) | `src/evaluate.py --split test --final` | Dec 5 |
| Table 1 | Cleaning steps | `docs/midterm_numbers.md` | ready |
| Table 2 | Model comparison with CIs | `scripts/make_results_tables.py` | val ready; test Dec 5 |
| Table 3 | Leakage experiment | `results/table_masking_val.md` | ready |

## What the spec requires (section 7.1)

- **Results** must include: the model comparison table with uncertainty (Table 2), the interpretability or calibration artifact (Fig 4 confusion matrix with error analysis, and/or a reliability curve), and at least one figure that is our own work (Figs 1 to 3 qualify).
- **Discussion** must state honestly what the model cannot do and what would be required before anything like it could be used clinically.
- Rubric weights: manuscript 30%, modelling rigour 35% (declared splits, metrics, comparison, **evidence of no test-set leakage**: cite `results/test_runs.log` and the near-duplicate check), presentation 15%, repository 15%, CRediT/GenAI consistent with commits 5%.

## Rules

- Every number comes from a committed file (`results/`, `docs/midterm_numbers.md`, `docs/results_validation.md`); cite the file in a comment while drafting.
- Headline results are **test** numbers, read once, in the single test run (Dec 5). Validation numbers are labelled as validation.
- Every reference has a literature note with a named reader.
- No em dashes. No note text from MTSamples.
- The checklist in the repo `CLAUDE.md` ("Final manuscript checklist") is the definition of done.
