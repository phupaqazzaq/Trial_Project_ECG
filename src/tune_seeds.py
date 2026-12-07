"""5-seed check of the tuning runs after Step 5 (validation fold only).

Same idea as src/seeds.py (plan Step 4): each version is trained with seeds 42, 1, 2, 3, 4
and nothing else changed, so we can see whether a difference between versions is bigger
than the normal seed-to-seed spread. Besides AUROC it also reports the loss numbers the
tuning was about (validation loss, train/val gap, rise after the best epoch).

This script only READS saved results; nothing is trained and the test fold is not used.

Run after the training runs:
    python -m src.train --config configs/tune/seeds/<name>_s1.yaml --no-test   (and the others)
    python -m src.tune_seeds
"""

import os

import pandas as pd

from src.data import RESULTS_DIR
from src.seeds import SEEDS, ensemble_auroc, run_name, val_labels

# Original versions (5 seeds from Step 4) and the tuned versions, in the order to show them.
MODELS = {
    "cnn": "CNN (original)",
    "tune_cnn_ema": "CNN + EMA",
    "tune_cnn_ema_ls01": "CNN + EMA + label smoothing",
    "tune_cnn_ema_crop": "CNN + EMA + 2.5 s windows",
    "hybrid": "Hybrid (original)",
    "tune_hybrid_shift_ema": "Hybrid + time shift + EMA",
    "tune_hybrid_shift_ema_ls01": "Hybrid + time shift + EMA + label smoothing",
    "tune_hybrid_ema_crop": "Hybrid + EMA + 2.5 s windows",
    "aug_transformer_shift": "Transformer + time shift (original)",
    "tune_transformer_shift_ema_e100": "Transformer + time shift + EMA, 100 epochs",
    "tune_transformer_shift_ema_e100_ls01": "Transformer + time shift + EMA, 100 epochs + label smoothing",
    "tune_transformer_ema_crop_e200": "Transformer + EMA + 2.5 s windows, 200 epochs",
}


def run_numbers(name):
    """Numbers of one run, read from its history.csv (all against the real 0/1 labels)."""
    h = pd.read_csv(os.path.join(RESULTS_DIR, name, "history.csv"))
    best = h["val_macro_auroc"].idxmax()  # the epoch that early stopping keeps
    return {"val_macro_auroc": h.loc[best, "val_macro_auroc"],
            "val_loss": h.loc[best, "val_loss"],
            "gap": h.loc[best, "val_loss"] - h.loc[best, "train_loss"],
            "rise": h["val_loss"].iloc[-1] - h["val_loss"].min(),  # climb after the lowest point
            "best_epoch": int(h.loc[best, "epoch"])}


def main():
    labels = val_labels()
    rows, summary = [], []
    for model, label in MODELS.items():
        runs = pd.DataFrame([{"model": model, "seed": s, **run_numbers(run_name(model, s))}
                             for s in SEEDS])
        rows.append(runs)
        ens_macro, _ = ensemble_auroc([model], labels)
        row = {"model": model, "label": label}
        for col in ["val_macro_auroc", "val_loss", "gap", "rise"]:
            row[f"{col}_mean"] = runs[col].mean()
            row[f"{col}_std"] = runs[col].std(ddof=1)  # sample std over the 5 seeds
        row["ensemble_auroc"] = ens_macro
        row["mean_best_epoch"] = runs["best_epoch"].mean()
        summary.append(row)

    runs = pd.concat(rows)
    summary = pd.DataFrame(summary)
    runs.round(4).to_csv(os.path.join(RESULTS_DIR, "tune_seed_runs.csv"), index=False)
    summary.round(4).to_csv(os.path.join(RESULTS_DIR, "tune_seed_summary.csv"), index=False)

    print("Validation fold, 5 seeds each (mean ± std):")
    for _, r in summary.iterrows():
        print(f"  {r['label']:<62} AUROC {r['val_macro_auroc_mean']:.4f} ± {r['val_macro_auroc_std']:.4f}"
              f"  ens {r['ensemble_auroc']:.4f}  val loss {r['val_loss_mean']:.3f}"
              f"  gap {r['gap_mean']:.3f} ± {r['gap_std']:.3f}  rise {r['rise_mean']:.3f} ± {r['rise_std']:.3f}")
    print(f"Saved {RESULTS_DIR}/tune_seed_runs.csv and tune_seed_summary.csv")


if __name__ == "__main__":
    main()
