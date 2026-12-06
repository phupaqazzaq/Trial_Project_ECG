"""Plan Step 4: several seeds per model (validation fold only).

Each model was trained 5 times with seeds 42, 1, 2, 3, 4 and nothing else changed.
The seed decides the random starting weights, the batch order, dropout and the
augmentation, so the spread between seeds shows how much of a difference between
models is just luck.

This script only READS the saved results; nothing is trained and the test fold is
not used. It reports:
  - mean +- standard deviation of validation AUROC over the 5 seeds,
  - the seed ensemble: average the 5 runs' predicted probabilities, then score that,
  - a CNN + hybrid ensemble (all 10 runs averaged).

Run after the training runs:
    python -m src.train --config configs/seeds/cnn_s1.yaml --no-test   (and the other seed configs)
    python -m src.seeds
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import CACHE_DIR, CLASSES, FIG_DIR, RESULTS_DIR, VAL_FOLD
from src.evaluate import auroc_scores

MODELS = {
    "cnn": "1D-CNN",
    "transformer": "Transformer",
    "aug_transformer_shift": "Transformer + time shift",
    "hybrid": "Hybrid CNN + Transformer",
}
SEEDS = [42, 1, 2, 3, 4]


def run_name(model, seed):
    # seed 42 is the original run of each model, trained earlier with the same settings
    return model if seed == 42 else f"{model}_s{seed}"


def val_labels():
    folds = np.load(os.path.join(CACHE_DIR, "folds.npy"))
    return np.load(os.path.join(CACHE_DIR, "Y.npy"))[folds == VAL_FOLD]


def collect():
    """One row per (model, seed) with the validation numbers saved by training."""
    rows = []
    for model in MODELS:
        for seed in SEEDS:
            with open(os.path.join(RESULTS_DIR, run_name(model, seed), "metrics.json")) as f:
                m = json.load(f)
            rows.append({"model": model, "seed": seed, "val_macro_auroc": m["val_macro_auroc"],
                         **{f"val_auroc_{c}": v for c, v in m["val_auroc_per_class"].items()},
                         "best_epoch": m["best_epoch"], "epochs_run": m["epochs_run"],
                         "train_time_s": m["train_time_s"]})
    return pd.DataFrame(rows)


def ensemble_auroc(models, labels):
    """Average the predicted probabilities of all seeds of the given models, then score."""
    probs = [np.load(os.path.join(RESULTS_DIR, run_name(m, s), "val_probs.npy"))
             for m in models for s in SEEDS]
    return auroc_scores(labels, np.mean(probs, axis=0))


def summarize(table, labels):
    """Mean, std (over seeds), min, max, and the seed ensemble for each model."""
    rows = []
    groups = {**{m: [m] for m in MODELS}, "cnn + hybrid": ["cnn", "hybrid"]}
    for name, models in groups.items():
        part = table[table["model"].isin(models)]
        ens_macro, ens_per_class = ensemble_auroc(models, labels)
        row = {"model": name, "runs": len(part)}
        if len(models) == 1:  # mean/std only make sense for one model's seeds
            row.update({"mean": part["val_macro_auroc"].mean(),
                        "std": part["val_macro_auroc"].std(ddof=1),  # sample std over the 5 seeds
                        "min": part["val_macro_auroc"].min(),
                        "max": part["val_macro_auroc"].max(),
                        **{f"mean_{c}": part[f"val_auroc_{c}"].mean() for c in CLASSES},
                        **{f"std_{c}": part[f"val_auroc_{c}"].std(ddof=1) for c in CLASSES},
                        "mean_epochs_run": part["epochs_run"].mean(),
                        "mean_train_time_s": part["train_time_s"].mean()})
        row["ensemble"] = ens_macro
        row.update({f"ensemble_{c}": v for c, v in ens_per_class.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def plot(table, summary):
    """Left: every seed as a dot, the mean as a bar, the ensemble as a star.
    Right: mean +- std per class."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": [1, 1.4]})
    ax = axes[0]
    for i, model in enumerate(MODELS):
        vals = table.loc[table["model"] == model, "val_macro_auroc"]
        s = summary.set_index("model").loc[model]
        ax.scatter(np.full(len(vals), i), vals, color="grey", zorder=3, s=20,
                   label="one seed" if i == 0 else None)
        ax.errorbar(i, s["mean"], yerr=s["std"], fmt="_", color="black", markersize=20, capsize=6,
                    zorder=2, label="mean ± std" if i == 0 else None)
        ax.scatter(i + 0.2, s["ensemble"], marker="*", s=140, color="#e8833a", zorder=4,
                   label="5-seed ensemble" if i == 0 else None)
        ax.annotate(f"{s['mean']:.4f}\n± {s['std']:.4f}", (i, s["max"]), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([MODELS[m].replace(" + ", "\n+ ") for m in MODELS], fontsize=8)
    ax.set_ylabel("Validation macro AUROC")
    ax.set_title("Macro AUROC over 5 seeds")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[1]
    width = 0.8 / len(MODELS)
    x = np.arange(len(CLASSES))
    for i, model in enumerate(MODELS):
        s = summary.set_index("model").loc[model]
        ax.bar(x + (i - 1.5) * width, [s[f"mean_{c}"] for c in CLASSES], width,
               yerr=[s[f"std_{c}"] for c in CLASSES], capsize=3, label=MODELS[model])
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES)
    ax.set_ylim(0.8, 0.97)
    ax.set_ylabel("Validation AUROC (mean ± std)")
    ax.set_title("Per class")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.suptitle("Step 4: how much do results change with the random seed? (validation fold, 5 seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "step4_seeds.png"), dpi=150)
    plt.close(fig)


def main():
    labels = val_labels()
    table = collect()
    summary = summarize(table, labels)
    table.round(4).to_csv(os.path.join(RESULTS_DIR, "step4_seed_runs.csv"), index=False)
    summary.round(4).to_csv(os.path.join(RESULTS_DIR, "step4_seed_summary.csv"), index=False)
    print(table[["model", "seed", "val_macro_auroc", "val_auroc_HYP", "best_epoch",
                 "epochs_run"]].round(4).to_string(index=False))
    print()
    print(summary[["model", "runs", "mean", "std", "min", "max", "ensemble"]].round(4).to_string(index=False))
    plot(table, summary)
    print(f"Saved {RESULTS_DIR}/step4_seed_runs.csv, step4_seed_summary.csv and {FIG_DIR}/step4_seeds.png")


if __name__ == "__main__":
    main()
