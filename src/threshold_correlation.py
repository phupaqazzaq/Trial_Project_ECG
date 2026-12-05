"""Correlation analysis: how strongly does the decision threshold drive FN and FP?

Run with:  python -m src.threshold_correlation                 (validation fold, default)
           python -m src.threshold_correlation --split test    (illustration only)

For every disease class and every model, the threshold is swept from 0.01 to 0.99
(the same sweep as src/threshold_sweep.py) and two correlations are computed:

- Spearman rho: do FN and FP always move in one direction? (rank correlation, +1 / -1 = always)
- Pearson r:    is that movement a straight line? (linear correlation)

Spearman is +1 for FN and -1 for FP by construction: raising the threshold can only turn
"yes" answers into "no", so misses can only grow and false alarms can only shrink.
Pearson below 1 shows the change is not even: FN and FP move fast in some threshold
ranges and slowly in others.

FN and FP are drawn as rates so classes of different size can share one axis:
  miss rate        = FN / ECGs that have the class      (= 1 - recall, "1 - sensitivity")
  false-alarm rate = FP / ECGs that do not have it      (= 1 - specificity)
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")  # draw figures to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src.data import CLASSES, FIG_DIR, RESULTS_DIR
from src.threshold_sweep import NAMES, labels, sweep

DISEASES = ["MI", "STTC", "CD", "HYP"]
RUNS = ["cnn", "transformer", "hybrid"]
COLORS = {"cnn": "#2a78d6", "transformer": "#eb6834", "hybrid": "#1baf7a"}


def collect(split):
    """Sweep tables and correlation coefficients for every (class, model) pair."""
    y_all = labels(split)
    sweeps, rows = {}, []
    for cls in DISEASES:
        y = y_all[:, CLASSES.index(cls)]
        for run in RUNS:
            probs = np.load(os.path.join(RESULTS_DIR, run, f"{split}_probs.npy"))[:, CLASSES.index(cls)]
            with open(os.path.join(RESULTS_DIR, run, "metrics.json")) as f:
                tuned = round(json.load(f)["thresholds"][cls], 2)
            table = sweep(y, probs)
            table["miss_rate"] = table["FN"] / y.sum()
            table["false_alarm_rate"] = table["FP"] / (~y).sum()
            sweeps[(cls, run)] = (table, tuned)
            t = table["threshold"]
            rows.append({
                "class": cls, "model": run, "tuned_threshold": tuned,
                "spearman_FN": spearmanr(t, table["FN"])[0],
                "pearson_FN": pearsonr(t, table["FN"])[0],
                "spearman_FP": spearmanr(t, table["FP"])[0],
                "pearson_FP": pearsonr(t, table["FP"])[0],
                "spearman_FN_vs_FP": spearmanr(table["FN"], table["FP"])[0],
            })
    return sweeps, pd.DataFrame(rows)


def plot_curves(sweeps, split):
    """Top row: miss rate vs threshold. Bottom row: false-alarm rate vs threshold.
    One column per disease, one line per model, dot = the model's tuned threshold."""
    fig, axes = plt.subplots(2, len(DISEASES), figsize=(4.2 * len(DISEASES), 7.4), sharex=True, sharey=True)
    for c, cls in enumerate(DISEASES):
        for run in RUNS:
            table, tuned = sweeps[(cls, run)]
            row = table.iloc[int(np.argmin(np.abs(table["threshold"] - tuned)))]
            for r, col in enumerate(["miss_rate", "false_alarm_rate"]):
                ax = axes[r, c]
                ax.plot(table["threshold"], table[col], color=COLORS[run], lw=2, label=NAMES[run])
                ax.scatter([tuned], [row[col]], color=COLORS[run], s=36, zorder=3,
                           edgecolor="white", linewidth=1.5)
        axes[0, c].set_title(cls, fontsize=13, fontweight="bold")
        axes[1, c].set_xlabel("threshold")
    axes[0, 0].set_ylabel("miss rate = FN / has it\n(goes UP with threshold)")
    axes[1, 0].set_ylabel("false-alarm rate = FP / doesn't have it\n(goes DOWN with threshold)")
    for ax in axes.flat:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle(f"Threshold vs mistakes, {split_note(split)}. Dot = tuned threshold.", fontsize=13)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, f"threshold_correlation_curves_{split}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_heatmap(corr, split):
    """Correlation coefficients as a table of coloured cells (blue = positive, red = negative)."""
    cols = ["spearman_FN", "pearson_FN", "spearman_FP", "pearson_FP"]
    heads = ["Spearman\nthreshold vs FN", "Pearson\nthreshold vs FN",
             "Spearman\nthreshold vs FP", "Pearson\nthreshold vs FP"]
    values = corr[cols].to_numpy()
    fig, ax = plt.subplots(figsize=(8.4, 0.5 * len(corr) + 1.6))
    ax.imshow(values, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=10,
                color="white" if abs(v) > 0.6 else "black")
    ax.set_xticks(range(len(cols)), heads, fontsize=9)
    ax.set_yticks(range(len(corr)), [f"{r['class']} · {NAMES[r['model']]}" for _, r in corr.iterrows()],
                  fontsize=9)
    ax.xaxis.tick_top()
    for k in range(1, len(DISEASES)):  # thin lines between the disease groups
        ax.axhline(k * len(RUNS) - 0.5, color="white", lw=3)
    ax.set_title(f"Correlation coefficients, {split_note(split)}", fontsize=12, pad=46)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, f"threshold_correlation_heatmap_{split}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def split_note(split):
    return "validation fold" if split == "val" else "test fold (illustration only)"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val", choices=["val", "test"])
    args = parser.parse_args()

    sweeps, corr = collect(args.split)
    pd.set_option("display.width", 140)
    print(corr.round(3).to_string(index=False))
    out = os.path.join(RESULTS_DIR, f"threshold_correlation_{args.split}.csv")
    corr.round(4).to_csv(out, index=False)
    print(f"\nSaved {out}, {plot_curves(sweeps, args.split)}, {plot_heatmap(corr, args.split)}")


if __name__ == "__main__":
    main()
