"""Threshold sweep for one class: how TP / FP / FN / TN, precision, recall and F1
change when the decision threshold moves from 0.01 to 0.99.

Run with:  python -m src.threshold_sweep --cls MI                 (validation fold, default)
           python -m src.threshold_sweep --cls MI --split test    (illustration only)

Nothing is trained here. The script reuses the saved predictions
(results/<run>/val_probs.npy or test_probs.npy) and the thresholds in metrics.json,
which were tuned on the validation fold. The test fold is only described, never used
to pick a threshold.

It also runs the "correlation test" between threshold and FN / FP (Spearman rank
correlation). Note: for a fixed set of predictions this relation is fixed by
construction. Raising the threshold can only turn "yes" answers into "no" answers,
so FN can only go up and FP can only go down. The test confirms the direction; the
interesting part is how fast each one changes and where F1 peaks.
"""

import argparse
import json
import os
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")  # draw figures to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.data import CLASSES, FIG_DIR, RESULTS_DIR, load_cache, split_masks

NAMES = {"cnn": "1D-CNN", "transformer": "Patch Transformer", "hybrid": "Hybrid CNN + Transformer"}
THRESHOLDS = np.round(np.arange(0.01, 1.00, 0.01), 2)
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#757782"


def labels(split):
    """True multi-hot labels of one split, in the same order as the saved probabilities."""
    data = load_cache()
    return data["Y"][split_masks(data["folds"])[split]].astype(bool)


def sweep(y_true, probs):
    """Counts and metrics for every threshold in THRESHOLDS (one class)."""
    rows = []
    for t in THRESHOLDS:
        pred = probs >= t
        tp = int((pred & y_true).sum())
        fp = int((pred & ~y_true).sum())
        fn = int((~pred & y_true).sum())
        tn = int((~pred & ~y_true).sum())
        precision = tp / (tp + fp) if tp + fp else np.nan  # undefined when nothing is predicted
        recall = tp / (tp + fn)
        f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
        rows.append({"threshold": t, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                     "precision": precision, "recall": recall, "f1": f1})
    return pd.DataFrame(rows)


def at(table, t):
    """The row of the sweep closest to threshold t (counts kept as whole numbers)."""
    row = table.iloc[int(np.argmin(np.abs(table["threshold"] - t)))].to_dict()
    for col in ["TP", "FP", "FN", "TN"]:
        row[col] = int(row[col])
    return SimpleNamespace(**row)  # so the values can be read as row.FN, row.f1, ...


def plot(tables, tuned, cls, split):
    runs = list(tables)
    fig, axes = plt.subplots(len(runs), 2, figsize=(12, 3.6 * len(runs)), squeeze=False)
    for r, run in enumerate(runs):
        table, t = tables[run], tuned[run]
        row = at(table, t)

        # Left: the two kinds of mistakes
        ax = axes[r, 0]
        ax.plot(table["threshold"], table["FN"], color=ORANGE, lw=2, label="FN (missed MI)")
        ax.plot(table["threshold"], table["FP"], color=BLUE, lw=2, label="FP (false alarm)")
        ax.axvline(t, color=GREY, ls="--", lw=1)
        ax.annotate(f"tuned {t:.2f}\nFN {row.FN}, FP {row.FP}", (t, max(row.FN, row.FP)),
                    xytext=(8, 10), textcoords="offset points", fontsize=9)
        ax.set_title(f"{NAMES.get(run, run)}: mistakes vs threshold", fontsize=11)
        ax.set_ylabel(f"number of {split} ECGs")
        ax.legend(frameon=False, fontsize=9)

        # Right: what those mistakes do to precision, recall and F1
        ax = axes[r, 1]
        ax.plot(table["threshold"], table["recall"], color=ORANGE, lw=2, label="recall = TP / (TP + FN)")
        ax.plot(table["threshold"], table["precision"], color=BLUE, lw=2, label="precision = TP / (TP + FP)")
        ax.plot(table["threshold"], table["f1"], color=AQUA, lw=2.5, label="F1")
        best = table.loc[table["f1"].idxmax()]
        ax.scatter([best.threshold], [best.f1], color=AQUA, zorder=3, s=30)
        ax.annotate(f"max F1 {best.f1:.3f} at {best.threshold:.2f}", (best.threshold, best.f1),
                    xytext=(8, -16), textcoords="offset points", fontsize=9)
        ax.axvline(t, color=GREY, ls="--", lw=1)
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{NAMES.get(run, run)}: precision, recall, F1", fontsize=11)
        ax.legend(frameon=False, fontsize=9, loc="lower left")

        for ax in axes[r]:
            ax.set_xlim(0, 1)
            ax.grid(alpha=0.3)
            ax.set_xlabel(f"threshold for {cls}")

    note = ("validation fold (fold 9): where the thresholds were tuned" if split == "val"
            else "test fold (fold 10): illustration only, thresholds were chosen on validation")
    fig.suptitle(f"{cls} threshold sweep, {note}", fontsize=13)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, f"threshold_sweep_{cls}_{split}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cls", default="MI", choices=CLASSES)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--runs", nargs="+", default=["cnn", "transformer", "hybrid"])
    args = parser.parse_args()

    i = CLASSES.index(args.cls)
    y = labels(args.split)[:, i]
    print(f"{args.cls} on the {args.split} fold: {y.sum()} ECGs have it, {(~y).sum()} do not\n")

    tables, tuned, all_rows = {}, {}, []
    for run in args.runs:
        probs = np.load(os.path.join(RESULTS_DIR, run, f"{args.split}_probs.npy"))[:, i]
        with open(os.path.join(RESULTS_DIR, run, "metrics.json")) as f:
            tuned[run] = round(json.load(f)["thresholds"][args.cls], 2)
        table = sweep(y, probs)
        tables[run] = table
        all_rows.append(table.assign(run=run))

        # The correlation test. Spearman = correlation of the ranks, so it measures
        # "does FN always move in the same direction as the threshold?" (+1 = always up).
        rho_fn, _ = spearmanr(table["threshold"], table["FN"])
        rho_fp, _ = spearmanr(table["threshold"], table["FP"])
        never_down = bool((np.diff(table["FN"]) >= 0).all())
        never_up = bool((np.diff(table["FP"]) <= 0).all())
        t = tuned[run]
        lo, mid, hi = at(table, t - 0.05), at(table, t), at(table, t + 0.05)
        print(f"== {NAMES.get(run, run)} (tuned threshold {t:.2f})")
        print(f"   Spearman(threshold, FN) = {rho_fn:+.3f}   FN never decreases: {never_down}")
        print(f"   Spearman(threshold, FP) = {rho_fp:+.3f}   FP never increases: {never_up}")
        print(f"   threshold {lo.threshold:.2f}: FN {lo.FN:4d}  FP {lo.FP:4d}  F1 {lo.f1:.3f}")
        print(f"   threshold {mid.threshold:.2f}: FN {mid.FN:4d}  FP {mid.FP:4d}  F1 {mid.f1:.3f}  (tuned)")
        print(f"   threshold {hi.threshold:.2f}: FN {hi.FN:4d}  FP {hi.FP:4d}  F1 {hi.f1:.3f}\n")

    out = os.path.join(RESULTS_DIR, f"threshold_sweep_{args.cls}_{args.split}.csv")
    pd.concat(all_rows).round(4).to_csv(out, index=False)
    path = plot(tables, tuned, args.cls, args.split)
    print(f"Saved {out} and {path}")


if __name__ == "__main__":
    main()
