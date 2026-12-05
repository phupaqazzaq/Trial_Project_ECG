"""Plan Step 2: compare each overfitting fix with its baseline (validation fold only).

Reads the saved results of the training runs; nothing is trained here and the test
fold is not used.

Run after the training runs:
    python -m src.train --config configs/aug_cnn.yaml --no-test   (and the other Step 2 configs)
    python -m src.compare_variants
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.data import FIG_DIR, RESULTS_DIR

# baseline run -> the variants that change exactly one thing compared with it
GROUPS = {
    "cnn": ["aug_cnn"],
    "transformer": ["aug_transformer", "aug_transformer_shift", "aug_transformer_scalenoise",
                    "reg_transformer_dropout02",
                    "reg_transformer_wd01", "reg_transformer_2layers"],
    "hybrid": ["aug_hybrid"],
}
LABELS = {
    "cnn": "CNN (baseline)", "transformer": "Transformer (baseline)", "hybrid": "Hybrid (baseline)",
    "aug_cnn": "+ augmentation", "aug_transformer": "+ augmentation", "aug_hybrid": "+ augmentation",
    "aug_transformer_shift": "+ time shift only", "aug_transformer_scalenoise": "+ scaling and noise only",
    "reg_transformer_dropout02": "dropout 0.2", "reg_transformer_wd01": "weight decay 0.1",
    "reg_transformer_2layers": "2 layers",
}


def load_run(run):
    with open(os.path.join(RESULTS_DIR, run, "metrics.json")) as f:
        metrics = json.load(f)
    history = pd.read_csv(os.path.join(RESULTS_DIR, run, "history.csv"))
    return metrics, history


def summarize(run, baseline):
    """The numbers that answer 'did this reduce overfitting, and did it help?'."""
    m, h = load_run(run)
    best = h.loc[h["epoch"] == m["best_epoch"]].iloc[0]
    return {
        "baseline": baseline,
        "run": run,
        "change": LABELS[run],
        "params": m["params"],
        "val_macro_auroc": round(m["val_macro_auroc"], 4),
        "val_auroc_HYP": round(m["val_auroc_per_class"]["HYP"], 4),
        "best_epoch": m["best_epoch"],
        "epochs_run": m["epochs_run"],
        "min_val_loss": round(h["val_loss"].min(), 4),
        # how far validation loss climbs after its lowest point: a direct overfitting measure
        "val_loss_rise": round(h["val_loss"].iloc[-1] - h["val_loss"].min(), 4),
        # train vs. validation loss at the chosen epoch (training loss is measured on
        # augmented batches for the aug_* runs, so compare this one with care)
        "train_loss_at_best": round(best["train_loss"], 4),
        "val_loss_at_best": round(best["val_loss"], 4),
        "train_time_s": m["train_time_s"],
    }


def plot_val_loss(table):
    """Validation loss per epoch: one panel per model, baseline vs. its variants."""
    fig, axes = plt.subplots(1, len(GROUPS), figsize=(15, 4))
    for ax, (baseline, variants) in zip(axes, GROUPS.items()):
        for run in [baseline] + variants:
            _, h = load_run(run)
            style = {"color": "black", "linewidth": 2} if run == baseline else {}
            auroc = table.loc[table["run"] == run, "val_macro_auroc"].iloc[0]
            ax.plot(h["epoch"], h["val_loss"], label=f"{LABELS[run]} ({auroc:.4f})", **style)
        ax.set_title(f"{baseline}: validation loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation BCE loss")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, title="run (val macro AUROC)", title_fontsize=8)
    fig.suptitle("Step 2: does the change keep validation loss low for longer? (validation fold, one seed)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "step2_val_loss.png"), dpi=150)
    plt.close(fig)


def main():
    rows = []
    for baseline, variants in GROUPS.items():
        for run in [baseline] + variants:
            rows.append(summarize(run, baseline))
    table = pd.DataFrame(rows)
    # difference to the baseline of the same model
    base = table.groupby("baseline")["val_macro_auroc"].transform("first")
    table["delta_auroc"] = (table["val_macro_auroc"] - base).round(4)
    table.to_csv(os.path.join(RESULTS_DIR, "step2_comparison.csv"), index=False)
    print(table[["run", "change", "val_macro_auroc", "delta_auroc", "val_auroc_HYP", "best_epoch",
                 "epochs_run", "min_val_loss", "val_loss_rise"]].to_string(index=False))
    plot_val_loss(table)
    print(f"Saved {RESULTS_DIR}/step2_comparison.csv and {FIG_DIR}/step2_val_loss.png")


if __name__ == "__main__":
    main()
