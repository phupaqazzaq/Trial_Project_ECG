"""Plan Step 1: learning curve. Is the amount of training data the bottleneck?

Each model was trained on 10 %, 25 %, 50 % and 100 % of the training ECGs (folds 1-8),
with everything else unchanged. This script only READS the saved validation results
and plots validation AUROC against the number of training ECGs. The test fold is not used.

Run after the training runs:
    python -m src.train --config configs/lc_cnn_10.yaml --no-test   (and the other lc_* configs)
    python -m src.learning_curve
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.data import FIG_DIR, RESULTS_DIR

MODELS = {"cnn": "1D-CNN", "transformer": "Patch Transformer"}
PERCENTS = [10, 25, 50, 100]
FULL_TRAIN_ECGS = 17084  # folds 1-8; the 100 % runs were trained before train_ecgs was logged


def run_name(model, percent):
    # The 100 % point is the original training run, which used exactly the same settings.
    return model if percent == 100 else f"lc_{model}_{percent}"


def collect():
    """One row per (model, percent) with the validation numbers saved by training."""
    rows = []
    for model in MODELS:
        for percent in PERCENTS:
            run_dir = os.path.join(RESULTS_DIR, run_name(model, percent))
            with open(os.path.join(run_dir, "metrics.json")) as f:
                m = json.load(f)
            history = pd.read_csv(os.path.join(run_dir, "history.csv"))
            rows.append({
                "model": model,
                "percent": percent,
                "train_ecgs": m.get("train_ecgs", FULL_TRAIN_ECGS),
                "val_macro_auroc": round(m["val_macro_auroc"], 4),
                **{f"val_auroc_{c}": round(v, 4) for c, v in m["val_auroc_per_class"].items()},
                "best_epoch": m["best_epoch"],
                "epochs_run": m["epochs_run"],
                # lowest validation loss: a second view on how well the model fits
                "min_val_loss": round(history["val_loss"].min(), 4),
                "train_time_s": m["train_time_s"],
            })
    return pd.DataFrame(rows)


def plot(table):
    """Left: macro AUROC. Right: HYP AUROC (the rarest and weakest class)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, column, title in [(axes[0], "val_macro_auroc", "Validation macro AUROC"),
                              (axes[1], "val_auroc_HYP", "Validation HYP AUROC")]:
        for model, label in MODELS.items():
            part = table[table["model"] == model]
            ax.plot(part["train_ecgs"], part[column], marker="o", label=label)
            for _, r in part.iterrows():
                ax.annotate(f"{r[column]:.3f}", (r["train_ecgs"], r[column]),
                            textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
        # log scale: each step doubles (roughly) the data, so equal steps = equal effort
        ax.set_xscale("log")
        ax.set_xticks(table["train_ecgs"].unique())
        ax.set_xticklabels([f"{n:,}\n({p} %)" for n, p in
                            zip(table["train_ecgs"].unique(), PERCENTS)])
        ax.minorticks_off()
        ax.set_xlabel("Training ECGs (log scale)")
        ax.set_ylabel("AUROC")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Learning curve: does more training data help? (validation fold, one seed)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "learning_curve.png"), dpi=150)
    plt.close(fig)


def main():
    table = collect()
    table.to_csv(os.path.join(RESULTS_DIR, "learning_curve.csv"), index=False)
    print(table[["model", "percent", "train_ecgs", "val_macro_auroc", "val_auroc_HYP",
                 "best_epoch", "epochs_run", "min_val_loss"]].to_string(index=False))

    # Gain from the last doubling (50 % -> 100 %): the key number for the decision.
    for model in MODELS:
        part = table[table["model"] == model].set_index("percent")
        gain = part.loc[100, "val_macro_auroc"] - part.loc[50, "val_macro_auroc"]
        print(f"{model}: 50 % -> 100 % changes val macro AUROC by {gain:+.4f}")
    plot(table)
    print(f"Saved {FIG_DIR}/learning_curve.png and {RESULTS_DIR}/learning_curve.csv")


if __name__ == "__main__":
    main()
