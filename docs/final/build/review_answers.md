# Fact-gathering answers for the final manuscript review (Group 5)

Prepared Dec 8, 2026 by Claude Code (Claude Opus 5.5) for Gabriel. Read-only: no change to the manuscript, `docs/final/` sources or any teammate's file. Every answer cites its source. "NOT FOUND" means the fact is not in any place listed under "Looked in".

Sources used throughout:

- Git history of all branches (`git log --all`, state of `origin/main` at `e9b02a5`, Dec 7).
- GitHub issues and comments (`gh issue list --state all`, `gh api .../issues/comments`).
- Claude Code session logs on Gabriel's Mac (`~/.claude/projects/<EXSU project>/*.jsonl`). Each assistant message records its model in `message.model`. There are four EXSU 500 sessions:

| Session | Dates (first to last message) | Model IDs found | Messages |
|---|---|---|---|
| `1fb75a9d` | Sep 28 to Nov 5 | `claude-opus-5-5` only | 568 |
| `cc9eee68` | Nov 2 to Nov 12 | `claude-opus-5-5` only | 248 |
| `f16d20e6` | Nov 2 to Dec 4 | `claude-opus-5-5` only | 831 |
| `ec1d9031` | Nov 17 to Dec 8 | `claude-opus-5-5` only | 683 |

No subagent logs exist under that folder. No `claude-sonnet`, `kimi` or other model ID appears in any of them. The only other Claude Code projects on this Mac (EXSU 620, personal website) are unrelated and also only `claude-opus-5-5`.

**Yuhan's, Jess's and Karman's sessions are not on this machine.** Yuhan's commits carry no `Co-Authored-By` trailer (checked on all 65 + 5 commits), so git cannot name the model either.

---

## 1. Model IDs for the five "model backend selected per session" rows

All five rows were written by Yuhan, and the work in rows (b) to (e) was committed by Yuhan. The model IDs are therefore in Yuhan's own session logs.

| Row | Who did the work (commits) | Row added in | Model ID |
|---|---|---|---|
| (a) Nov 6 to 18 | Mixed. Gabriel: pipeline spec, `src/data.py`, masked runs (`995286a`, `76c39e4`, `9a7ecef`, `b2b8b3a`, `c9b9471`, `5901ce5`, Nov 17 to 18). Yuhan: `src/masking.py`, `src/train_clinicalbert.py` (`2b24291`, `6b61391`, Nov 18) | `fbdbe20` (Yuhan, Nov 20) | **Gabriel's part: `claude-opus-5-5` only** (sessions `cc9eee68`, `f16d20e6`, `ec1d9031`). **Yuhan's part: NOT FOUND** |
| (b) Nov 19 | Yuhan (`33bc116`, `67f29ef`) | `7e07a10` (Yuhan, Nov 19) | NOT FOUND |
| (c) Nov 20, seeds and `results_validation.md` | Yuhan (`4832af0`, `e091ee8`, `927d1a6`) | `fbdbe20` (Yuhan, Nov 20) | NOT FOUND |
| (d) Nov 20, final review, `predict_test.py`, model card, run order | Yuhan (`642e23a`, `d5e89d6`, `85b4034`, `c7eb512`) | `c7eb512` (Yuhan, Nov 20) | NOT FOUND |
| (e) Dec 5 to 6, test run | Yuhan (`f267dc7`, `11d67d5`, `5894cbb`, `f67ac85`, `d97f790`, `e18963f`, `dde0776`) | `dde0776` (Yuhan, Dec 5) | NOT FOUND |

Looked in: the four session logs above; commit trailers of every Yuhan commit; `docs/CONTRIBUTIONS.md` and README history; issues #4, #28 to #31.

**Note on row (a):** Gabriel's Nov 17 to 18 work is also covered by the "Claude Code (Claude Opus 5.5), Nov 17 to Dec 4" row (`d25aac2`). Row (a) says "the identifier is recorded in the session logs available to the instructors". That is true for Gabriel's part only, unless Yuhan's logs are kept too.

---

## 2. Missing GenAI rows for Sep 27 to Nov 5

These three rows are in the README (lines 187 to 189 on `main`) but not in `docs/CONTRIBUTIONS.md`. CONTRIBUTIONS.md lost its GenAI table in `d4da341` (yuhanniubility, Oct 16, "Remove Generative AI statement from CONTRIBUTIONS.md"). Later rows were added back from Nov 6 onward, so Sep 27 to Nov 5 never returned.

### 2a. Claude Code, Sep 27 to Oct 9

- **Tool and version:** Claude Code, Claude Opus 5.5. The model is confirmed by session `1fb75a9d` (`claude-opus-5-5` only) and by the `Co-Authored-By: Claude Opus 5.5` trailers on Gabriel's commits of Oct 1 (2) and Oct 9 (4).
- **Use:** repo setup, README, data README, CLAUDE.md conventions, `01_data_check` configuration. Source: README line 187, first written by Jess in `449cb4d` (Oct 15) from issue #4.
- **Verification:** "verified by review and a Colab run" (README line 187).
- **Note:** the first message in `1fb75a9d` is Sep 28. The four `gab-architech` commits of Sep 27 have no trailer, so the Sep 27 start date cannot be confirmed from logs.

Draft row:

> Claude Code (Anthropic CLI, Claude Opus 5.5) (Sep 27 to Oct 9, 2026). Used for: repository setup, the README and data README, the CLAUDE.md conventions and the `01_data_check` configuration. Verified by: review of every file by Gabriel and a full run of `01_data_check` on Colab.

### 2b. Claude desktop app and Claude Code, Sep 27 to Dec 4

- **Tool and version:** Claude (Anthropic, Claude Opus 5.5), through the Claude desktop app and Claude Code. Claude Code sessions are `1fb75a9d`, `cc9eee68` and `f16d20e6`, all `claude-opus-5-5`.
- **Desktop-app chats:** their model ID is NOT FOUND. Looked in the Claude Code logs only. Desktop chats are not stored there.
- **Use:** README line 188. Literature search and draft paper summaries; reference first drafts of report sections; code for blind-review statistics, split, near-duplicate check, evaluation harness and figures; numbers sheet; IEEE assembly; masked-run notebook; final manuscript skeleton and Figure 3; repo admin and issue tracking. Row origin: `eb79936` (Gabriel, Nov 17), end date changed to Dec 4 in `b44948e` (Dec 4).
- **Verification (README line 188):** every cited paper read in full by a named member; sections rewritten by owners; scripts tested on dummy predictions and cross-checked with scikit-learn; numbers checked against `docs/midterm_numbers.md`.
- **Overlap:** the Nov 17 to Dec 4 part of this row duplicates the "Claude Code (Claude Opus 5.5), Nov 17 to Dec 4" row in CONTRIBUTIONS.md. Trimming this row to Sep 27 to Nov 16 would remove the double count.

Draft row:

> Claude (Anthropic, Claude Opus 5.5), through the Claude desktop app and Claude Code (Sep 27 to Nov 16, 2026). Used for: the initial literature search and draft summaries of candidate papers; reference first drafts of midterm sections; code for the blind-review statistics, data split, near-duplicate check and figures; the numbers sheet; IEEE assembly of the midterm; repository administration and issue tracking. Verified by: each cited paper read in full by a named member, who verified or rewrote its note; sections rewritten by their owners; statistics re-run from repository files and checked against `docs/midterm_numbers.md`; citations checked against Crossref and arXiv.

### 2c. Claude Code with claude-sonnet-5.5 and kimi-k3, Oct 15 to Nov 5

- **Tool and version:** Claude Code with backends claude-sonnet-5.5 and kimi-k3.
  - Yuhan first wrote "kimi-k3 and other models" (`d522602`, Nov 5).
  - The same day, yuhanniubility changed it to "claude-sonnet-5.5 and kimi-k3" (`2de8926`, Nov 5 15:49, "Update model backend details in README").
  - These IDs are Yuhan's own statement. **They cannot be confirmed from logs on this Mac** (no such model ID in any local log). Yuhan's logs are the only proof.
- **Use and outputs (README line 189):** EDA and the cleaning pipeline (`5933502` Oct 15, `5e50f77` Oct 26); review tools; drafts of literature notes and the model proposal (`ebcbe9e` Oct 26); targeted audit of first-pass labels, with 3 labels flagged and each correction confirmed by Yuhan (`docs/data_cleaning.md` Step 6, Round 2). "No AI assigned a final label."
- **Verification:** "pipeline re-run top to bottom (2,230 notes, 11 classes); session logs available to the instructors on request" (README line 189).
- **Possible gap:** `data_cleaning.md` calls the auditor "the LLM assistant" without naming a model.

Draft row:

> Claude Code (Anthropic CLI; model backends claude-sonnet-5.5 and kimi-k3, selected per session) (Oct 15 to Nov 5, 2026). Used for: the EDA and data cleaning pipeline, the label review tools, drafts of literature notes and the model proposal (each reviewed and finalized by the modelling lead), and a targeted audit of the first-pass labels that flagged 3 suspicious labels. No AI assigned a final label. Verified by: the pipeline re-run top to bottom (2,230 notes, 11 classes); each of the 3 corrections confirmed by the modelling lead; session logs available to the instructors on request.

---

## 3. The Dec 7 row

Source: session `ec1d9031` (this session) on Dec 7, and commits `e9b02a5` (18:11), `3a1b10e` (18:33) and `60d5ce9` (18:54) on Dec 7. The row exists complete only as a proposed tracked insertion inside the PR #34 docx. Its source text is in the build script `drafts.js` (`genai_row`, scratchpad, not committed).

What the Dec 7 session did:

1. **README polish** for the final submission (`e9b02a5`, on `main`).
2. **Revision 1** (`3a1b10e`, PR #34). It assembled the manuscript as one IEEE two-column Word file:
   - Owner text was used as received: Related Work (Karman), the Results draft and the Methods model-selection paragraph (Yuhan), and statements from `docs/CONTRIBUTIONS.md`.
   - Tables I to III and Figs. 1 to 3 were built by code from `results/`, `labels/` and `splits/`.
   - 78 tracked language and number edits and 26 comments.
   - An appendix, "ASSEMBLY NOTES (delete before submission)".
3. **Revision 2** (`60d5ce9`, PR #34), done after Gabriel relayed the GenAI rule change. It drafted these sections as tracked insertions:
   - **Abstract:** all.
   - **Introduction:** all.
   - **Data:** all.
   - **Methods:** everything except Yuhan's model-selection paragraph (models, selection on validation, leakage experiment, metrics, test-set protection).
   - **Discussion:** all, including limitations and "what the model cannot do".
   - **Conclusion:** all.
   - **Related Work and Results:** language edits only.
   - **GenAI statement:** the Dec 7 row itself.
4. **Revision 2 output:** 35 comments, 114 revisions, renders to 7 pages.

Verification done in the session:

- Every Results number recomputed from `results/preds_*_test.csv`.
- All 16 reference DOIs checked on Crossref, and the CLiGNet arXiv ID checked.
- Overclaims corrected, for example "most LR errors" became "about half (27 of 52)".
- Page count measured by exporting through Microsoft Word.
- The README reproduce step was checked not to re-run the test evaluation.

Draft row (from `drafts.js`, unchanged except for the date format):

> Claude Code (Anthropic CLI, Claude Opus 5.5) (Dec 7, 2026). Used for: assembling this manuscript in IEEE format; generating Tables I to III and Figs. 2 and 3 from the committed results; drafting the Abstract, Introduction, Data, Methods (except the model-selection paragraph), Discussion and Conclusion, and editing the language of Related Work and Results, as allowed by the course's revised GenAI policy for this report; and auditing numbers, references and statements. Verified by: every number checked against the committed result files; every DOI checked against Crossref; each drafted section reviewed and accepted by its owner.

The last clause ("reviewed and accepted by its owner") is only true once owners accept the PR #34 insertions.

**Uncovered dates:** no row covers Gabriel's Claude Code commits of Dec 5 to 6, all in session `ec1d9031` with Opus 5.5 trailers:

- `f71017a`: ChatGPT rows copied into CONTRIBUTIONS.md.
- `9e176cd`: port fix in `app/README.md`.
- `487dfb2`: Figure 3 on the test split.
- `cbb96a1`: README test results.

No row covers Dec 8 (this report) either. A draft row for Dec 5 to 6:

> Claude Code (Anthropic CLI, Claude Opus 5.5) (Dec 5 to 6, 2026). Used for: Figure 3 on the test split (`scripts/make_figure3_comparison.py`), the README test-results section, the interface port fix in `app/README.md` and syncing the GenAI rows between the README and CONTRIBUTIONS.md. Verified by: Figure 3 values checked against the full-precision metrics JSON; README numbers checked against `results/summary_test.md`; the test evaluation was not re-run (`results/test_runs.log` still holds two lines).

---

## 4. Evidence that the instructor changed the GenAI policy

**No primary source was found in the repo or on GitHub.** No instructor email, announcement, syllabus excerpt or myCourses post is saved anywhere I can read.

The only records are secondhand and come from Gabriel:

1. **This session, Dec 7.** Gabriel wrote: "There's been a change to the course instructions where the use of GenAI has been lifted to write the full report as long as it is mentioned in the GenAI statement. This is due to time constraints, where the professor wants us to focus on other coursework compared to this."
2. **PR #34 comment by gab-architech, Dec 7 23:54 UTC.** It says: "The professor lifted the GenAI restriction for this report, as long as it is disclosed." ([link](https://github.com/gab-architech/exsu500-clinical-nlp/pull/34#issuecomment-7500015314))
3. **Commit `60d5ce9`** (Dec 7) and the drafted GenAI row ("as allowed by the course's revised GenAI policy for this report").
4. **Claude memory file** `exsu500-final-spec.md` (outside the repo), which records the same statement.

The earlier rule is in `CLAUDE.md` line 81 on `main`: "AI use is permitted but must be disclosed". The narrower rule (coding, debugging and language editing only) appeared in the PR #34 body. That body quotes the Dec 7 brief, not a course document in the repo.

Looked in:

- `git log --all --grep` for genai, generative, policy, instructor and professor.
- `git grep` on `main` for lifted, revised genai, policy change, professor and announcement.
- All issue bodies and comments.
- `CLAUDE.md` and `docs/final/README.md`.

**Recommendation:** save the instructor's actual wording (email or myCourses post, with date) before Dec 11. The manuscript now leans on it.

---

## 5. The two ChatGPT (GPT-6) sessions

What is recorded:

| Field | Nov 9 to 11 row | Nov 28 row |
|---|---|---|
| Tool and version | "ChatGPT, GPT-6" | "ChatGPT, GPT-6" |
| Used for | README: "assisted with related work writing"; CONTRIBUTIONS: "Assisted with writing the related work section" | README: "assisted with scriptwriting"; CONTRIBUTIONS: "Assisted with scriptwriting for the video" |
| Verified by | "verified by group members" | "read and verified by all group members" |
| Added in | `eb59c84` (jessoen, Dec 4 17:27, "Update ChatGPT contributions in README") | same commit |
| Copied to CONTRIBUTIONS.md | `f71017a` (Gabriel, Dec 5) | same commit |

From issue #4:

- Jess, Dec 4: "I updated the table again with AI assisting with the scriptwriting."
- Gabriel, Dec 6: copied both rows into CONTRIBUTIONS.md and asked that future rows go into both files.
- Nothing else about these sessions is in the issue.

Context: Jess's and Karman's related-work commits fall in the window. Jess has 4 commits on Nov 9 (`docs/midterm`, related work). Karman has 1 commit on Nov 11. The midterm was submitted Nov 9.

**What Jess still needs to supply:**

1. **Who used it.** Was it Jess alone, or Karman too? The Nov 9 to 11 work touches both their related-work text.
2. **Exact model name as shown in ChatGPT.** "GPT-6" alone is fine if that is what the interface showed. Also whether it was the free or paid tier, if the spec asks.
3. **What it produced.** Drafting, rewriting, or language editing only? Which paragraphs? Did any of it reach the final Related Work (`docs/final/03_related_work.md`), or only the midterm?
4. **The Nov 28 video script.** Which parts did ChatGPT draft, and is there a saved script file?
5. **How it was verified.** "Verified by group members" does not say how. For example: claims checked against the literature notes, script timed and read aloud.
6. **Where the chat lives.** Whether a share link or export exists, in case instructors ask (the Claude rows say "logs available on request").

---

## 6. Raw labels merged into General Medicine

**Eight raw labels map to General Medicine, counting "General Medicine" itself.** So seven other labels are merged into it.

1. General Medicine
2. Pain Management
3. Physical Medicine - Rehab
4. Sleep Medicine
5. Endocrinology
6. Rheumatology
7. Diets and Nutritions
8. Allergy / Immunology

Sources:

- `CLASS_MAP` in `notebooks/02_eda.ipynb`, section 12.1 (on `main`).
- `docs/data_cleaning.md` Appendix A.2, line 380.

**Verdict:** "merged from eight raw labels" is correct if it means the class is formed from eight raw labels. It would be wrong as "eight labels merged into General Medicine" (that is seven).

The midterm uses "combines 8 raw labels" (`docs/midterm/03_data.md` line 10) and "merges 8 raw labels" (`docs/midterm/05_work_plan_risks.md` line 16).

Two caveats if the manuscript describes the class in detail:

- Cross-label notes reach General Medicine through the reviewer label, not `CLASS_MAP`. Of the reviewed notes, 10 ended in General Medicine (`data_cleaning.md` lines 199 to 201).
- Thyroid-surgery notes with a General Medicine or Endocrinology label are dropped (7 texts, Step 7).

---

## 7. Per-class test metrics, TF-IDF + LR and TF-IDF + SVM

Computed from `results/preds_tfidf_lr_42_test.csv` and `results/preds_tfidf_svm_42_test.csv` (335 notes each) with `sklearn.metrics.precision_recall_fscore_support`. Then compared with `per_class` and `macro_f1` in `results/metrics/tfidf_{lr,svm}_42_test.json`.

**Largest difference: 0 (exact match on every per-class precision, recall and F1, and on both macro-F1 values).** Not added to the manuscript.

### Markdown table

| Class | LR precision | LR recall | LR F1 | SVM precision | SVM recall | SVM F1 | Support |
|---|---|---|---|---|---|---|---|
| Cardiovascular / Pulmonary | 0.918 | 0.833 | 0.874 | 0.917 | 0.815 | 0.863 | 54 |
| ENT / Ophthalmology | 0.857 | 0.909 | 0.882 | 0.857 | 0.909 | 0.882 | 33 |
| Gastroenterology | 0.926 | 0.806 | 0.862 | 0.929 | 0.839 | 0.881 | 31 |
| General Medicine | 0.585 | 0.884 | 0.704 | 0.691 | 0.884 | 0.776 | 43 |
| Hematology - Oncology | 0.857 | 0.857 | 0.857 | 0.722 | 0.929 | 0.812 | 14 |
| Neurology | 0.897 | 0.897 | 0.897 | 0.933 | 0.966 | 0.949 | 29 |
| Obstetrics / Gynecology / Pediatrics | 0.950 | 0.731 | 0.826 | 0.920 | 0.885 | 0.902 | 26 |
| Orthopedic | 0.957 | 0.865 | 0.909 | 0.920 | 0.885 | 0.902 | 52 |
| Psychiatry / Psychology | 0.833 | 0.714 | 0.769 | 1.000 | 0.714 | 0.833 | 7 |
| Radiology | 0.778 | 0.875 | 0.824 | 0.933 | 0.875 | 0.903 | 16 |
| Urology / Nephrology | 0.960 | 0.800 | 0.873 | 1.000 | 0.867 | 0.929 | 30 |
| **Macro average** | **0.865** | **0.834** | **0.843** | **0.893** | **0.870** | **0.876** | **335** |

### IEEE Table IV (ready to paste)

> TABLE IV
> PER-CLASS PRECISION, RECALL AND F1 ON THE TEST SET (N = 335) FOR THE TWO TF-IDF MODELS
>
> (same rows as above; columns: Class | LR P | LR R | LR F1 | SVM P | SVM R | SVM F1 | n)
>
> LR, logistic regression (C = 500); SVM, linear support vector machine with Platt scaling; P, precision; R, recall. Macro average is the unweighted mean over the 11 classes. Source: `results/preds_tfidf_lr_42_test.csv` and `results/preds_tfidf_svm_42_test.csv`, single test run at commit `5894cbb` (`results/test_runs.log`).

What the table shows:

- General Medicine has the lowest F1 for both models (LR 0.704, SVM 0.776), driven by low precision (0.585 and 0.691). Recall is the same in both (0.884).
- Psychiatry / Psychology (n = 7) and Hematology - Oncology (n = 14) have very small supports, so their per-class values are unstable.

---

## 8. Commits and issues by member, compared with CRediT

`git shortlog -sne --all` (Dec 8, all branches; emails omitted here because the repo is public):

| Name in git | Commits |
|---|---|
| Gabriel Barrere | 80 |
| Yuhan Zhang | 65 |
| jessoen | 37 |
| karman27 | 16 |
| gab-architech | 5 |
| yuhanniubility | 5 |

Totals per person: Barrere 85, Zhang 70, Oentoro 37, Kang 16.

The two Barrere identities share one email, and so do the two Zhang identities. The 80 includes the two Dec 7 commits on `final-manuscript`.

Files touched (count of file changes by top folder) and assigned issues:

| Member | Main areas | Issues assigned |
|---|---|---|
| Barrere | `docs/midterm` 37, `docs/final` 28, `docs/` 19, README 15, `scripts/` 8, `results/` 8, CLAUDE.md 7, `src/` 4 (evaluation harness, data loader), `notebooks/` 4 (masked runs) | #2 split, #5, #6, #14 blind review/kappa, #18 literature, #21 data, #23 work plan, #33; author of all 33 issues |
| Zhang | `figures/` 73, `docs/` 48, `results/` 38 + `results/metrics` 23, `docs/literature_notes` 23, `src/` 13, `results/run_logs` 11, `docs/midterm` 10, README 10, `scripts/` 9, `notebooks/` 6 | #1 EDA, #3 model proposal, #7, #8 labelling tool, #9, #10, #15 final dataset, #17 literature, #22 methods, #29 to #32 model lock, test run, model card, interface |
| Oentoro | `docs/literature_notes` 19, `docs/` 7 (CONTRIBUTIONS), README 5, `docs/midterm` 4 | #4 GenAI log, #5, #11 303-note review, #16 literature, #19 intro, #20 related work, #24 CRediT/GenAI, #25 midterm milestones |
| Kang | `docs/literature_notes` 12, `app/` 6 (interface incl. Dockerfile, `dd469f3`), `docs/midterm` 1, `docs/final` 1 (Related Work) | #12 303-note review, #13 LLM papers, #20 related work, #32 interface |

Comparison with the CRediT lines:

- **Barrere: consistent.**
  - Software: `src/evaluate.py`, `src/data.py`, scripts.
  - Visualization: Fig. 3 and the confusion matrix fix `98ff5f2`.
  - Data curation: split (#2), blind review (#14).
  - Project administration: all issues.
  - Investigation: masked runs.
  - Every claimed role has commit or issue evidence.
- **Zhang: consistent, possibly missing two roles.**
  - Software, Data curation, Formal analysis, Investigation and Methodology all have strong commit evidence.
  - **Visualization** is not claimed, but Zhang has the most figure commits (73 file changes in `figures/`, including Figure 2 and the cleaning pipeline figure `f3b31f4`).
  - **Writing (review and editing)** is not claimed, but Zhang made audit corrections to docs (`dde0776`, `85b4034`).
  - Zhang to decide.
- **Oentoro: mostly consistent.**
  - Investigation (literature notes), Validation (303-note review, #11) and Writing (original draft and review/editing) are supported.
  - **Conceptualization** has no commit evidence. Early planning is not in git, so this is not proof either way.
  - **Data curation** could be argued from the 303-note label review. It is currently listed as Validation, which also fits.
- **Kang: possibly missing Software.**
  - Investigation (literature notes), Validation (303-note review, #12) and Writing (Related Work) are supported.
  - **Software is not claimed but `app/` (the interface, #32) is Kang's code.** PR #34 already flagged this.
  - Writing (review and editing) has little commit evidence (one `docs/final` change).

---

## 9. Abdel-Hafez et al. (2023), note `2023_abdel-hafez`

Note: `docs/literature_notes/2023_abdel-hafez_referral_triage.md` (Karman, `7aa8936` Oct 31, `c9747a0` Nov 6). **The note gives no table or page reference for either number.** So I checked the paper itself: [Frontiers full text](https://www.frontiersin.org/articles/10.3389/fdgth.2023.1192975/full), read Dec 8.

**1,689 of 17,378: confirmed.**

- 17,378 total referrals: Section 2.2 and Table 2 ("All referrals").
- 1,689 with CPC labels: Table 2 ("Referrals with CPC", 1,082 + 607) and Sections 2.3 and 2.3.3.
- The paper gives the share as both 9.6% (Section 2.3) and 9.7% (Section 2.3.4). 1,689/17,378 = 9.72%, so the note's 9.7% is right.

**33% to 40%: not stated in the paper and only loosely supported by the data.**

- The paper never states a "33% to 40%" range in words. The supervised models are reported only in Table 4 (Section 3, "Level of agreement of the proposed methods with the historical categories"), as decimals over 12 columns (4 similarity measures x 3 inputs).
- Under the Levenshtein columns, the supervised models range from 0.263 (MLP) to 0.452 (LinearSVM, error-correcting). Most fall between about 0.35 and 0.45. On the CPC-keywords input alone, most fall between 0.35 and 0.40.
- The 0.333 random baseline appears in the Section 3 text, not in Table 4. The 0.538 best result (Levenshtein, CPC keywords) appears in Table 4, Section 3 and the abstract.
- Caveat: the table was read from flattened web text. The column alignment was inferred, so a check against the PDF's Table 4 is advisable.

**Where the claim is used:** `docs/final/03_related_work.md` line 14 (and the midterm equivalent) says "[4] evaluated 17,378 ENT referrals and found that most supervised models achieved only 33–40% agreement with historical urgency categories."

Draft fix for Karman to consider:

> [4] evaluated 17,378 ENT referrals, of which only 1,689 had historical urgency labels, and found that most supervised models agreed with historical urgency categories in only about 35% to 45% of cases (Table 4), against 33% for random assignment.

---

## Items only a team member can answer

| Person | Question |
|---|---|
| **Yuhan Zhang** | Exact model ID(s) used in each of rows 1(a) (your part: `masking.py`, `train_clinicalbert.py`), 1(b) Nov 19, 1(c) Nov 20, 1(d) Nov 20 and 1(e) Dec 5 to 6, read from your Claude Code session logs (`~/.claude/projects/.../*.jsonl`, field `message.model`). List all if a session used more than one. |
| **Yuhan Zhang** | Confirm claude-sonnet-5.5 and kimi-k3 for Oct 15 to Nov 5 (`2de8926`) from your logs, and whether any other backend was used. Confirm the logs are kept, since the rows promise them "on request". |
| **Yuhan Zhang** | Whether to add Visualization and Writing (review and editing) to your CRediT line. |
| **Jessica Oentoro** | The six ChatGPT details in section 5 (who used it, exact model, what it produced, which text survived, how it was verified, where the chat is saved). |
| **Jessica Oentoro** | Confirm Conceptualization on your CRediT line, and whether the 303-note review should also count as Data curation. |
| **Karman Kang** | Whether you used ChatGPT (or any AI) for related work on Nov 9 to 11 or for `app/`. If so, it needs a row. |
| **Karman Kang** | Whether to add Software for `app/` to your CRediT line. Check the 33–40% wording in Related Work against Table 4 of the paper (section 9). |
| **Gabriel Barrere** | The instructor's actual wording and date for the GenAI rule change, saved somewhere citable (section 4). Whether to add the Sep 27 to Nov 5 rows and the Dec 5 to 6 and Dec 7 rows to CONTRIBUTIONS.md, and trim the Sep 27 to Dec 4 row to avoid double counting. The model ID of any desktop-app chats. |
| **All members** | Accept or reject the PR #34 insertions, so the Dec 7 row's "reviewed and accepted by its owner" becomes true. |
