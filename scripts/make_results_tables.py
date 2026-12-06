"""Turn results/summary_{split}.csv into the manuscript tables.

    python scripts/make_results_tables.py                  # validation (default)
    python scripts/make_results_tables.py --split test     # after the single test run

Outputs:
  results/table_manuscript_{split}.md  one row per model family (original text)
  results/table_masking_val.md         original vs masked, per model family (validation only)

The masking table is a validation-only experiment, so it is written only for --split val.

The near-duplicate footnote counts only the notes that actually have a TRAINING
counterpart: a validation note that pairs with a note in the test split cannot leak into
the validation score. results/near_duplicate_pairs.csv is read to work that out.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# Models whose probabilities are one-hot, so AUROC/AUPRC/ECE are degenerate
# (docs/predictions_format.md says to report them as such).
ONE_HOT_MODELS = {"majority", "keyword_rule"}
DISPLAY = {
    "majority": "Majority class",
    "keyword_rule": "Keyword rule (MI, 2 per class)",
    "tfidf_lr": "TF-IDF + logistic regression",
    "tfidf_svm": "TF-IDF + linear SVM (Platt)",
    "clinicalbert": "Bio_ClinicalBERT (3 seeds)",
    "clinicalbert_masked": "Bio_ClinicalBERT (masked, 3 seeds)",
}
ORDER = ["majority", "keyword_rule", "tfidf_lr", "tfidf_svm", "clinicalbert"]


def f3(x):
    return "n/a" if pd.isna(x) else f"{x:.3f}"


def ci(low, high, point):
    return "n/a" if pd.isna(point) else f"{point:.3f} ({low:.3f}-{high:.3f})"


def exact_values(split):
    """Full-precision point estimates from the metrics JSONs, keyed by (model, subset).

    results/summary_{split}.csv is written with 4 decimals, and rounding a rounded value a
    second time can move the third decimal (0.171481 -> 0.1715 -> "0.172"). The JSONs keep the
    unrounded numbers, so the tables are built from those; the confidence intervals still come
    from the summary, where 4 decimals cannot change a value quoted to 3.
    """
    import json
    out = {}
    for f in (RESULTS / "metrics").glob(f"*_{split}.json"):
        d = json.loads(f.read_text())
        for subset, m in d["subsets"].items():
            out.setdefault((d["model"], subset), []).append(m)
    keys = ("macro_f1", "accuracy", "auroc_macro_ovr", "auprc_macro_ovr", "ece")
    return {(model, subset): {k: float(np.mean([m[k] for m in ms])) for k in keys}
            for (model, subset), ms in out.items()}


def leaky_notes(split):
    """Notes of this split that have a near-duplicate in the TRAINING split."""
    path = RESULTS / "near_duplicate_pairs.csv"
    pairs = pd.read_csv(path)
    leaking = set()
    for _, r in pairs.iterrows():
        if r.split_a == split and r.split_b == "train":
            leaking.add(r.id_a)
        elif r.split_b == split and r.split_a == "train":
            leaking.add(r.id_b)
    return leaking


def excluded_notes(split):
    """Notes of this split that the evaluator drops in its 'no near-duplicates' subset.

    evaluate.py excludes every note that appears in ANY cross-pile pair, including pairs
    whose partner is in the other held-out pile. Those notes cannot leak into this split's
    score, so the count is larger than the number of genuinely leaking notes.
    """
    pairs = pd.read_csv(RESULTS / "near_duplicate_pairs.csv")
    excluded = set()
    for _, r in pairs.iterrows():
        if r.split_a == split:
            excluded.add(r.id_a)
        if r.split_b == split:
            excluded.add(r.id_b)
    return excluded


def paired_vs_multiseed(models_a, model_b, split, n_boot=1000, seed=42):
    """Paired bootstrap between a multi-seed model and a single-seed one.

    models_a is a list of prediction-file name stems (one per seed) and model_b is one stem.
    On every bootstrap draw the seeds of A are averaged first, then A minus B is taken. Because
    the seeds are averaged inside each draw, the interval treats the seed set as fixed and does
    NOT include training-seed variance; the seed standard deviation is the separate estimate of
    that variability, and a seed-level t-test is the check that does treat the seed as the unit.
    Each seed's own difference is also returned.
    """
    classes = sorted(pd.read_csv(ROOT / "labels" / "final_labels.csv")["label"].unique())
    pos = {c: i for i, c in enumerate(classes)}
    k = len(classes)

    def load(stem):
        d = pd.read_csv(RESULTS / f"preds_{stem}_{split}.csv", dtype={"note_id": str}).sort_values("note_id")
        return d["note_id"].tolist(), d["true_label"].map(pos).to_numpy(), d["pred_label"].map(pos).to_numpy()

    ids_b, y_b, p_b = load(model_b)
    seeds = []
    for stem in models_a:
        ids_a, y_a, p_a = load(stem)
        assert ids_a == ids_b and (y_a == y_b).all(), "all files must cover the same notes"
        seeds.append(p_a)
    y = y_b

    def macro_f1(yt, yp):
        cm = np.bincount(yt * k + yp, minlength=k * k).reshape(k, k)
        tp = np.diag(cm).astype(float)
        den = cm.sum(axis=0) + cm.sum(axis=1)
        return np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0).mean()

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    pooled = np.array([np.mean([macro_f1(y[i], p[i]) for p in seeds]) - macro_f1(y[i], p_b[i]) for i in idx])
    lo, hi = np.percentile(pooled, [2.5, 97.5])
    mean_a = np.mean([macro_f1(y, p) for p in seeds])
    per_seed = [float(macro_f1(y, p) - macro_f1(y, p_b)) for p in seeds]
    return {"mean_a": float(mean_a), "mean_b": float(macro_f1(y, p_b)),
            "diff": float(mean_a - macro_f1(y, p_b)),
            "ci": (float(lo), float(hi)), "per_seed": per_seed,
            "p_le_0": float((pooled <= 0).mean())}


def paired_comparison(model_a="tfidf_lr", model_b="tfidf_svm", split="val", n_boot=1000, seed=42):
    """Paired bootstrap difference in macro-F1 and an exact McNemar test.

    Both point estimates come from the same notes of one split, so two overlapping marginal
    confidence intervals do not imply "no difference". This computes the difference directly
    on shared resamples, which is the comparison the manuscript needs.
    """
    a = pd.read_csv(RESULTS / f"preds_{model_a}_42_{split}.csv", dtype={"note_id": str}).sort_values("note_id")
    b = pd.read_csv(RESULTS / f"preds_{model_b}_42_{split}.csv", dtype={"note_id": str}).sort_values("note_id")
    assert list(a["note_id"]) == list(b["note_id"]), "the two files must cover the same notes"
    classes = sorted(pd.read_csv(ROOT / "labels" / "final_labels.csv")["label"].unique())
    pos = {c: i for i, c in enumerate(classes)}
    y = a["true_label"].map(pos).to_numpy()
    pa = a["pred_label"].map(pos).to_numpy()
    pb = b["pred_label"].map(pos).to_numpy()
    k = len(classes)

    def macro_f1(yt, yp):
        cm = np.bincount(yt * k + yp, minlength=k * k).reshape(k, k)
        tp = np.diag(cm).astype(float)
        den = cm.sum(axis=0) + cm.sum(axis=1)
        f1 = np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0)
        return f1.mean()

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    diffs = np.array([macro_f1(y[i], pb[i]) - macro_f1(y[i], pa[i]) for i in idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # McNemar, exact binomial on the discordant pairs
    only_b = int(((pa != y) & (pb == y)).sum())
    only_a = int(((pa == y) & (pb != y)).sum())
    from math import comb
    n = only_a + only_b
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n) if n else 1.0
    return {"diff": float(macro_f1(y, pb) - macro_f1(y, pa)),
            "ci": (float(lo), float(hi)), "only_b_right": only_b,
            "only_a_right": only_a, "mcnemar_p": float(p)}


def main():
    parser = argparse.ArgumentParser(description="Write the manuscript tables for one split.")
    parser.add_argument("--split", default="val", choices=["val", "test"],
                        help="which split the tables describe (default: val; test after the single run)")
    args = parser.parse_args()
    split = args.split
    label = "validation" if split == "val" else split
    summary = pd.read_csv(RESULTS / f"summary_{split}.csv")
    exact = exact_values(split)

    def row(model, subset):
        hit = summary[(summary["model"] == model) & (summary["subset"] == subset)]
        return None if hit.empty else hit.iloc[0]

    n_notes = int(summary.loc[summary["subset"] == "all", "n_notes"].max())

    # ---- Table 1: one row per model, original text ----
    lines = [f"# Model comparison, {label} split (original text)", "",
             "| Model | Macro-F1 (95% CI) | Accuracy (95% CI) | AUROC | AUPRC | ECE |",
             "|---|---|---|---:|---:|---:|"]
    for model in ORDER:
        r = row(model, "all")
        if r is None:
            continue
        degenerate = model in ONE_HOT_MODELS
        e = exact[(model, "all")]
        ece = "degenerate" if degenerate else f3(e["ece"])
        auroc = "degenerate" if degenerate else f3(e["auroc_macro_ovr"])
        auprc = "degenerate" if degenerate else f3(e["auprc_macro_ovr"])
        lines.append(
            f"| {DISPLAY.get(model, model)} | "
            f"{ci(r['macro_f1_ci_low'], r['macro_f1_ci_high'], e['macro_f1'])} | "
            f"{ci(r['accuracy_ci_low'], r['accuracy_ci_high'], e['accuracy'])} | "
            f"{auroc} | {auprc} | {ece} |"
        )
    n_leak = len(leaky_notes(split))
    n_excl = len(excluded_notes(split))
    # Largest change in macro-F1 when the evaluator's "no near-duplicates" subset is used.
    worst = 0.0
    for model in ORDER:
        a, b = row(model, "all"), row(model, "excl_near_dup")
        if a is not None and b is not None:
            worst = max(worst, abs(a["macro_f1_mean"] - b["macro_f1_mean"]))
    paired = paired_comparison(split=split)
    bert = paired_vs_multiseed(["clinicalbert_42", "clinicalbert_43", "clinicalbert_44"], "tfidf_svm_42", split)
    bert_lr = paired_vs_multiseed(["clinicalbert_42", "clinicalbert_43", "clinicalbert_44"], "tfidf_lr_42", split)
    seeds_txt = ", ".join(f"{d:+.3f}" for d in bert["per_seed"])

    # The LR-vs-SVM verdict depends on the split: on validation the interval includes zero,
    # on test it does not. Say whichever is true, never the convenient one.
    includes_zero = paired["ci"][0] <= 0 <= paired["ci"][1]
    if includes_zero:
        lr_vs_svm_verdict = (
            "The two are statistically indistinguishable on macro-F1 at this sample size, so the "
            "table does not rank them; logistic regression has the lower calibration error.")
    else:
        lr_vs_svm_verdict = (
            "The interval excludes zero, so on this split the linear SVM is ahead on macro-F1. "
            "The deployed model is still logistic regression, chosen on the validation split "
            "before this test run for its calibration and interpretability, and not revised after "
            "seeing these numbers.")

    lines += ["",
              f"95% bootstrap CIs, 1000 resamples, seed 42, identical draws for every model. "
              f"\"Degenerate\" marks models whose probabilities are one-hot, for which AUROC, "
              f"AUPRC and ECE are not meaningful.",
              "",
              f"Near-duplicates: {n_leak} of the {n_notes} {label} notes have a near-duplicate "
              f"(cosine >= 0.8) with the training split. The evaluator's "
              f"\"no near-duplicates\" subset removes {n_excl} {label} notes, because it also "
              f"drops notes whose only partner is in the other held-out pile; those cannot leak "
              f"into a {label} score. Removing them changes macro-F1 by at most {worst:.4f}.",
              "",
              f"Logistic regression vs linear SVM: the difference in macro-F1 is "
              f"{paired['diff']:+.4f} (paired bootstrap 95% CI {paired['ci'][0]:+.4f} to "
              f"{paired['ci'][1]:+.4f}); on {paired['only_a_right']} notes only logistic "
              f"regression is right and on {paired['only_b_right']} only the SVM is "
              f"(exact McNemar p = {paired['mcnemar_p']:.3f}, which tests the proportion of "
              f"notes classified correctly, not the macro-F1 difference; the bootstrap interval "
              f"is the macro-F1 test). {lr_vs_svm_verdict}",
              "",
              "The logistic-regression regularisation strength C was selected on the validation "
              "split over a pre-specified grid that was extended once, from a maximum "
              "of 100 to 2000, after the first sweep put the optimum on the boundary; the second "
              "sweep has an interior optimum at C = 500 (validation macro-F1 0.8623). The "
              "validation score is therefore a selection maximum and its confidence interval does "
              "not carry the selection uncertainty. Evidence: results/lr_c_sweep_42_val.json.",
              "",
              f"ClinicalBERT versus the linear models, paired on the same {n_notes} notes with the "
              f"three ClinicalBERT seeds averaged on each bootstrap draw: ClinicalBERT "
              f"{bert['mean_a']:.3f} versus the linear SVM {bert['mean_b']:.3f}, difference "
              f"{bert['diff']:+.4f} (95% CI {bert['ci'][0]:+.4f} to {bert['ci'][1]:+.4f}), "
              f"per-seed differences {seeds_txt}. Versus logistic regression the difference is "
              f"{bert_lr['diff']:+.4f} (95% CI {bert_lr['ci'][0]:+.4f} to "
              f"{bert_lr['ci'][1]:+.4f}). The marginal intervals overlap, so the paired comparison "
              f"is the one to quote. This compares one fixed 3-epoch fine-tuning recipe with two "
              f"linear bag-of-words models on a task whose classes are defined by procedure and "
              f"anatomy vocabulary; it is not a general claim about transformers.",
              ]
    out = RESULTS / f"table_manuscript_{split}.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")

    if split != "val":
        print("masking table is validation-only; not written for", split)
        return

    # ---- Table 2: masking effect (validation only) ----
    lines = ["# Leakage experiment: original vs label-masked text (validation)", "",
             "| Model | Macro-F1 original | Macro-F1 masked | Difference |",
             "|---|---:|---:|---:|"]
    for model in ORDER:
        a, b = row(model, "all"), row(model + "_masked", "all")
        if a is None or b is None:
            continue
        va, vb = exact[(model, "all")]["macro_f1"], exact[(model + "_masked", "all")]["macro_f1"]
        lines.append(f"| {DISPLAY.get(model, model)} | {f3(va)} | {f3(vb)} | {vb - va:+.4f} |")
    lines += ["", "Masking removes 24 specialty names (option C) and touches 10.8% of notes. "
                  "The keyword rule and the majority baseline are unchanged by construction: none "
                  "of their 22 keywords is in the mask list, so their identical rows carry no "
                  "evidence about leakage."]
    (RESULTS / "table_masking_val.md").write_text("\n".join(lines) + "\n")
    print("wrote results/table_masking_val.md")


if __name__ == "__main__":
    main()
