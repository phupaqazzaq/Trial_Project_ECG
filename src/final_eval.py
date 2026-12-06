"""Plan Step 5: the final evaluation on the test fold (fold 10), run once.

Frozen setup (chosen on the validation fold in plan Steps 1-4, never on the test fold):
  models     1D-CNN (baseline), Transformer + time shift (main model), hybrid
  seeds      5 runs per model (seeds 42, 1, 2, 3, 4), already trained
  ensemble   average of the 5 runs' probabilities ("5-seed ensemble")
  thresholds tuned per class on the VALIDATION fold, two rules:
               F1            best F1 (the original rule, comparable with papers and v1)
               recall>=0.90  disease classes: highest threshold that still finds 90 % of the
                             positives on validation (screening view: fewer misses);
                             NORM keeps its F1 threshold (a "miss" of NORM is not a missed disease)

For each run this script
  1. calls evaluate_run(run, use_test=True): predicts validation and test, tunes F1
     thresholds on validation, saves test_probs.npy and metrics.json;
  2. scores the test predictions under both threshold rules.
Then it builds the 5-seed ensemble of each model and saves it like a normal run in
results/ensemble_<model>/, so src.confusion can use it too.

    python -m src.final_eval
    python -m src.confusion --runs ensemble_cnn ensemble_aug_transformer_shift ensemble_hybrid
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import CACHE_DIR, CLASSES, FIG_DIR, RESULTS_DIR, TEST_FOLD, VAL_FOLD
from src.evaluate import auroc_scores, classification_metrics, evaluate_run, tune_thresholds
from src.explain import plot_roc_curves

MODELS = {"cnn": "1D-CNN (baseline)",
          "aug_transformer_shift": "Patch Transformer + time shift",
          "hybrid": "Hybrid CNN + Transformer"}
SEEDS = [42, 1, 2, 3, 4]
DISEASES = ["MI", "STTC", "CD", "HYP"]
RULES = ["F1", "recall>=0.90"]
V1_TRANSFORMER = 0.8901  # original Transformer, seed 42, test macro AUROC from v1 (results/transformer)
PUBLISHED = 0.93         # published deep models on this task (approximate)


def run_name(model, seed):
    return model if seed == 42 else f"{model}_s{seed}"


def labels_of(fold):
    folds = np.load(os.path.join(CACHE_DIR, "folds.npy"))
    return np.load(os.path.join(CACHE_DIR, "Y.npy"))[folds == fold]


def thresholds_for(rule, val_labels, val_probs):
    """Per-class thresholds chosen on the validation fold with one of the two rules."""
    f1_thresholds = tune_thresholds(val_labels, val_probs, rule="f1")
    if rule == "F1":
        return f1_thresholds
    recall = tune_thresholds(val_labels, val_probs, rule="recall_target", recall_target=0.90)
    return {c: (recall[c] if c in DISEASES else f1_thresholds[c]) for c in CLASSES}


def score(test_labels, test_probs, thresholds):
    """Test metrics for one set of thresholds: per class, plus totals over the disease classes."""
    per_class = classification_metrics(test_labels, test_probs, thresholds)
    misses = false_alarms = 0
    for c in DISEASES:
        i = CLASSES.index(c)
        pred = test_probs[:, i] >= thresholds[c]
        y = test_labels[:, i].astype(bool)
        misses += int((~pred & y).sum())
        false_alarms += int((pred & ~y).sum())
    return per_class, {
        "macro_f1": float(np.mean([per_class[c]["f1"] for c in CLASSES])),
        "disease_sensitivity": float(np.mean([per_class[c]["recall"] for c in DISEASES])),
        "disease_specificity": float(np.mean([per_class[c]["specificity"] for c in DISEASES])),
        "disease_misses": misses,
        "disease_false_alarms": false_alarms,
    }


def evaluate_one(name, val_labels, val_probs, test_labels, test_probs):
    """All numbers for one run (or one ensemble): AUROC plus both threshold rules."""
    macro, per_class_auroc = auroc_scores(test_labels, test_probs)
    row = {"test_macro_auroc": macro, **{f"auroc_{c}": v for c, v in per_class_auroc.items()}}
    details = {}
    for rule in RULES:
        thresholds = thresholds_for(rule, val_labels, val_probs)
        per_class, totals = score(test_labels, test_probs, thresholds)
        row.update({f"{rule}: {k}": v for k, v in totals.items()})
        details[rule] = {"thresholds": thresholds, "per_class": per_class}
    return row, details


def save_ensemble(model, val_probs, test_probs, row, details):
    """Store the ensemble like a normal run so src.confusion and the ROC plot can read it."""
    run_dir = os.path.join(RESULTS_DIR, f"ensemble_{model}")
    os.makedirs(run_dir, exist_ok=True)
    np.save(os.path.join(run_dir, "val_probs.npy"), val_probs)
    np.save(os.path.join(run_dir, "test_probs.npy"), test_probs)
    metrics = {
        "run": f"ensemble_{model}",
        "members": [run_name(model, s) for s in SEEDS],
        "thresholds": details["F1"]["thresholds"],  # what src.confusion reads
        "thresholds_recall90": details["recall>=0.90"]["thresholds"],
        "test_macro_auroc": row["test_macro_auroc"],
        "test_auroc_per_class": {c: row[f"auroc_{c}"] for c in CLASSES},
        "test_macro_f1": row["F1: macro_f1"],
        "test_per_class": details["F1"]["per_class"],
        "test_per_class_recall90": details["recall>=0.90"]["per_class"],
    }
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)


def fmt(values):
    return f"{np.mean(values):.4f} ± {np.std(values, ddof=1):.4f}"


def write_table(runs, ensembles, params, times):
    """results/final_table.md: the numbers for the report and the slides."""
    lines = ["# Final results on the PTB-XL test fold (fold 10)", "",
             "Each model was trained 5 times (seeds 42, 1, 2, 3, 4) and every run was scored on the "
             "test fold. Every choice was made on the validation fold; nothing was chosen or tuned "
             "on the test fold. The seed-42 CNN and hybrid runs had already been scored on it in v1 "
             "(same numbers again).", "",
             "## 1. Ranking quality (AUROC)", "",
             "| Model | Parameters | Train time per run | Macro AUROC, mean ± std (5 runs) | "
             "5-seed ensemble | " + " | ".join(f"{c} (ens.)" for c in CLASSES) + " |",
             "|---|---|---|---|---|" + "---|" * len(CLASSES)]
    for model, name in MODELS.items():
        part = runs[runs["model"] == model]
        e = ensembles[model]
        lines.append(f"| {name} | {params[model]:,} | {times[model]:.0f} s | "
                     f"{fmt(part['test_macro_auroc'])} | **{e['test_macro_auroc']:.4f}** | "
                     + " | ".join(f"{e[f'auroc_{c}']:.3f}" for c in CLASSES) + " |")
    lines += [f"| *Patch Transformer, original (v1, seed 42 only)* | 610,565 | 50 s | "
              f"{V1_TRANSFORMER:.4f} (one run) | | " + " | " * (len(CLASSES) - 1) + " |", "",
              "## 2. Decisions at a threshold (5-seed ensembles)", "",
              "Thresholds chosen on the validation fold. Misses and false alarms are counted over "
              "the four disease classes (MI, STTC, CD, HYP).", "",
              "| Model | Threshold rule | Macro F1 | Mean sensitivity | Mean specificity | "
              "Missed diseases | False alarms |",
              "|---|---|---|---|---|---|---|"]
    for model, name in MODELS.items():
        e = ensembles[model]
        for rule in RULES:
            lines.append(f"| {name} | {rule} | {e[f'{rule}: macro_f1']:.3f} | "
                         f"{e[f'{rule}: disease_sensitivity']:.3f} | "
                         f"{e[f'{rule}: disease_specificity']:.3f} | "
                         f"{e[f'{rule}: disease_misses']:,} | {e[f'{rule}: disease_false_alarms']:,} |")
    lines += ["", "## 3. Single runs (macro F1 with the F1 rule, mean ± std over 5 runs)", "",
              "| Model | Macro F1 | Mean sensitivity (diseases) | Mean specificity (diseases) |",
              "|---|---|---|---|"]
    for model, name in MODELS.items():
        part = runs[runs["model"] == model]
        lines.append(f"| {name} | {fmt(part['F1: macro_f1'])} | "
                     f"{fmt(part['F1: disease_sensitivity'])} | {fmt(part['F1: disease_specificity'])} |")
    lines += ["", "- Test fold = official PTB-XL fold 10 (2,158 ECGs).",
              "- recall>=0.90 rule: NORM keeps its F1 threshold; HYP cannot always reach 0.90 "
              "within the threshold grid (lowest threshold 0.05).",
              "- Train time: one run on an NVIDIA RTX 4050 laptop GPU, with early stopping. "
              "An ensemble costs 5 runs.",
              f"- Published deep models reach about {PUBLISHED} macro AUROC on this task."]
    with open(os.path.join(RESULTS_DIR, "final_table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot_comparison(runs, ensembles):
    """figures/model_comparison.png: every run as a dot, mean ± std, ensemble as a star."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for i, model in enumerate(MODELS):
        vals = runs.loc[runs["model"] == model, "test_macro_auroc"]
        ax.scatter(np.full(len(vals), i), vals, color="grey", s=22, zorder=3,
                   label="one run" if i == 0 else None)
        ax.errorbar(i, vals.mean(), yerr=vals.std(ddof=1), fmt="_", color="black", markersize=22,
                    capsize=6, zorder=2, label="mean ± std (5 runs)" if i == 0 else None)
        ens = ensembles[model]["test_macro_auroc"]
        ax.scatter(i + 0.22, ens, marker="*", s=160, color="#e8833a", zorder=4,
                   label="5-seed ensemble" if i == 0 else None)
        ax.annotate(f"{vals.mean():.4f}\nens. {ens:.4f}", (i, max(vals.max(), ens)),
                    textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8)
    ax.scatter(len(MODELS), V1_TRANSFORMER, marker="x", s=60, color="#c0392b", zorder=3,
               label="original Transformer (v1, one run)")
    ax.axhline(PUBLISHED, color="red", linestyle="--", linewidth=1, label=f"published deep models (~{PUBLISHED})")
    ax.set_xticks(range(len(MODELS) + 1))
    ax.set_xticklabels([n.replace(" + ", "\n+ ").replace(" (baseline)", "\n(baseline)")
                        for n in MODELS.values()] + ["Transformer\n(original, v1)"], fontsize=8)
    ax.set_ylim(0.88, 0.95)
    ax.set_ylabel("Test macro AUROC")
    ax.set_title("Final comparison on the PTB-XL test fold (fold 10)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "model_comparison.png"), dpi=150)
    plt.close(fig)


def main():
    val_labels, test_labels = labels_of(VAL_FOLD), labels_of(TEST_FOLD)
    rows, params, times = [], {}, {}
    val_sets, test_sets = {m: [] for m in MODELS}, {m: [] for m in MODELS}

    # 1) every single run: test fold once
    for model in MODELS:
        for seed in SEEDS:
            run = run_name(model, seed)
            m = evaluate_run(run, use_test=True)
            run_dir = os.path.join(RESULTS_DIR, run)
            val_probs = np.load(os.path.join(run_dir, "val_probs.npy"))
            test_probs = np.load(os.path.join(run_dir, "test_probs.npy"))
            val_sets[model].append(val_probs)
            test_sets[model].append(test_probs)
            row, _ = evaluate_one(run, val_labels, val_probs, test_labels, test_probs)
            rows.append({"model": model, "seed": seed, "run": run, **row})
            params[model] = m["params"]
            times.setdefault(model, []).append(m["train_time_s"])
    runs = pd.DataFrame(rows)
    times = {m: float(np.mean(t)) for m, t in times.items()}

    # 2) 5-seed ensembles: average the probabilities, thresholds tuned on the averaged validation probs
    ensembles = {}
    for model in MODELS:
        val_probs = np.mean(val_sets[model], axis=0)
        test_probs = np.mean(test_sets[model], axis=0)
        row, details = evaluate_one(f"ensemble_{model}", val_labels, val_probs, test_labels, test_probs)
        ensembles[model] = row
        save_ensemble(model, val_probs, test_probs, row, details)

    runs.round(4).to_csv(os.path.join(RESULTS_DIR, "final_runs.csv"), index=False)
    pd.DataFrame([{"model": m, **r} for m, r in ensembles.items()]).round(4).to_csv(
        os.path.join(RESULTS_DIR, "final_ensembles.csv"), index=False)
    write_table(runs, ensembles, params, times)
    plot_comparison(runs, ensembles)

    # ROC curves of the best model by validation (the CNN ensemble, chosen in Step 4)
    plot_roc_curves(test_labels, np.load(os.path.join(RESULTS_DIR, "ensemble_cnn", "test_probs.npy")),
                    "ensemble_cnn")
    print(f"Saved {RESULTS_DIR}/final_table.md, final_runs.csv, final_ensembles.csv, "
          f"results/ensemble_*/ and {FIG_DIR}/model_comparison.png, roc_curves.png")


if __name__ == "__main__":
    main()
