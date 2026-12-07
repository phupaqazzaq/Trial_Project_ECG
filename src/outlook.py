"""Outlook figures: would the Transformer overtake the CNN with more data?

Draws two figures for the "Outlook" section of the final report. Every number comes from
result files saved earlier (validation fold only); nothing is trained and the test fold is
not used.

1. figures/outlook_learning_curve_projection.png
   The Step 1 learning curve (results/learning_curve.csv, one seed per point) with a
   straight line fitted to each model on a log2(training ECGs) axis, extended to 1M ECGs.
   To show how unsure the crossing point is, the fit is repeated leaving out one of the
   4 points at a time ("leave-one-out"), which gives a range instead of one number.
2. figures/outlook_closing_the_gap.png
   Plan Step 4 (results/step4_seed_summary.csv, 5 seeds each): how much of the gap to the
   CNN is closed by giving the Transformer the CNN's built-in assumptions
   (time shift = "position doesn't matter", hybrid = "patterns are local").

Run:
    python -m src.outlook
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import FIG_DIR, RESULTS_DIR

PTBXL_TRAIN = 17084       # folds 1-8
MIMIC_ECG = 800_000       # MIMIC-IV-ECG size, from its PhysioNet page (approximate)
CNN_COLOR, TR_COLOR = "tab:blue", "tab:orange"


def fit_line(n_ecgs, auroc):
    """Least-squares line: AUROC = slope * log2(n) + intercept."""
    slope, intercept = np.polyfit(np.log2(n_ecgs), auroc, 1)
    return slope, intercept


def crossing(cnn_fit, tr_fit):
    """Number of training ECGs where the two fitted lines meet (None if they never do)."""
    (sc, ic), (st, it) = cnn_fit, tr_fit
    if st <= sc:  # the Transformer would have to improve faster to ever catch up
        return None
    return 2 ** ((ic - it) / (st - sc))


def projection_figure(lc):
    cnn = lc[lc["model"] == "cnn"].sort_values("train_ecgs")
    tr = lc[lc["model"] == "transformer"].sort_values("train_ecgs")
    n = cnn["train_ecgs"].to_numpy()
    cnn_fit = fit_line(n, cnn["val_macro_auroc"].to_numpy())
    tr_fit = fit_line(n, tr["val_macro_auroc"].to_numpy())
    cross = crossing(cnn_fit, tr_fit)

    # Leave-one-out: refit without each point in turn, to see how much the crossing moves.
    loo = []
    for drop in range(len(n)):
        keep = np.arange(len(n)) != drop
        c = crossing(fit_line(n[keep], cnn["val_macro_auroc"].to_numpy()[keep]),
                     fit_line(n[keep], tr["val_macro_auroc"].to_numpy()[keep]))
        if c is not None:
            loo.append(c)

    fig, (ax, ax_gap) = plt.subplots(1, 2, figsize=(14, 5.2))
    x_line = np.logspace(np.log2(n.min()), np.log2(1e6), 200, base=2)

    # Left: measured points, fit over the measured range (solid), projection (dashed).
    for df, fit, color, label in [(cnn, cnn_fit, CNN_COLOR, "1D-CNN"),
                                  (tr, tr_fit, TR_COLOR, "Patch Transformer")]:
        slope, intercept = fit
        y = slope * np.log2(x_line) + intercept
        measured = x_line <= n.max()
        ax.plot(x_line[measured], y[measured], color=color, lw=1.5)
        ax.plot(x_line[~measured], y[~measured], color=color, lw=1.5, ls="--")
        ax.scatter(df["train_ecgs"], df["val_macro_auroc"], color=color, s=45, zorder=3,
                   label=f"{label}: measured (+{slope:.4f} per doubling)")
    if loo:
        ax.axvspan(min(loo), max(loo), color="grey", alpha=0.15,
                   label=f"crossing range, leave-one-out fits ({min(loo)/1e3:.0f}k-{max(loo)/1e3:.0f}k)")
    if cross:
        ax.axvline(cross, color="grey", ls=":", lw=1.2)
        ax.annotate(f"lines cross at ~{cross/1e3:.0f}k ECGs\n(~{cross/PTBXL_TRAIN:.0f}x PTB-XL)",
                    xy=(cross, 0.905), xytext=(-150, -60), textcoords="offset points",
                    arrowprops=dict(arrowstyle="->", color="grey"), fontsize=9)
    ax.axvline(PTBXL_TRAIN, color="black", lw=0.8)
    ax.text(PTBXL_TRAIN * 1.08, 0.858, "PTB-XL train\n(17k)", fontsize=8)
    ax.axvline(MIMIC_ECG, color="black", lw=0.8)
    ax.text(MIMIC_ECG * 0.6, 0.858, "MIMIC-IV-ECG\n(~800k)", fontsize=8, ha="right")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Training ECGs (log scale)")
    ax.set_ylabel("Validation macro AUROC")
    ax.set_title("Measured learning curve (solid) and straight-line projection (dashed)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)

    # Right: the gap (CNN minus Transformer) at each measured size, and its projection.
    gap = cnn["val_macro_auroc"].to_numpy() - tr["val_macro_auroc"].to_numpy()
    gap_line = (cnn_fit[0] - tr_fit[0]) * np.log2(x_line) + (cnn_fit[1] - tr_fit[1])
    ax_gap.bar(n, gap, width=n * 0.35, color="grey", label="measured gap")
    for xi, gi in zip(n, gap):
        ax_gap.text(xi, gi + 0.001, f"{gi:.3f}", ha="center", fontsize=8)
    ax_gap.plot(x_line, gap_line, color="black", ls="--", lw=1.2, label="fitted trend")
    ax_gap.axhline(0, color="black", lw=0.8)
    ax_gap.set_xscale("log", base=2)
    ax_gap.set_ylim(-0.01, 0.065)
    ax_gap.set_xlabel("Training ECGs (log scale)")
    ax_gap.set_ylabel("Gap: CNN minus Transformer (val macro AUROC)")
    ax_gap.set_title("The gap shrinks as data grows")
    ax_gap.legend(fontsize=8)
    ax_gap.grid(alpha=0.3)

    fig.suptitle("Would the Transformer overtake the CNN with more data? "
                 "(validation fold, one seed per point; projection, not a measurement)", fontsize=11)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "outlook_learning_curve_projection.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Slopes per doubling: CNN {cnn_fit[0]:.4f}, Transformer {tr_fit[0]:.4f}")
    print(f"Crossing: {cross:,.0f} ECGs; leave-one-out range {min(loo):,.0f}-{max(loo):,.0f}")
    print(f"AUROC the CNN line predicts at the crossing: {cnn_fit[0]*np.log2(cross)+cnn_fit[1]:.3f}")
    print(f"Saved {path}")


def closing_gap_figure(seeds):
    # Order: plain Transformer -> + "position doesn't matter" -> + "patterns are local" -> CNN.
    rows = [("transformer", "Patch Transformer\n(original)"),
            ("aug_transformer_shift", "Transformer\n+ random time shift"),
            ("hybrid", "Hybrid\n(CNN front-end + Transformer)"),
            ("cnn", "1D-CNN")]
    s = seeds.set_index("model")
    means = [s.loc[m, "mean"] for m, _ in rows]
    stds = [s.loc[m, "std"] for m, _ in rows]
    colors = [TR_COLOR, TR_COLOR, "tab:green", CNN_COLOR]
    alphas = [0.55, 0.85, 0.85, 0.85]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(rows))
    for xi, m, sd, c, a in zip(x, means, stds, colors, alphas):
        ax.bar(xi, m, yerr=sd, color=c, alpha=a, capsize=5, width=0.6)
        ax.text(xi, m + sd + 0.0012, f"{m:.4f}", ha="center", fontsize=9)
    total_gap = means[-1] - means[0]
    for i in (1, 2):  # share of the original gap closed by each step
        closed = (means[i] - means[0]) / total_gap
        ax.text(x[i], means[0] + 0.004, f"{closed:.0%} of the\ngap closed", ha="center",
                fontsize=8, color="white")
    ax.set_xticks(x, [label for _, label in rows], fontsize=9)
    ax.set_ylim(0.88, 0.94)
    ax.set_ylabel("Validation macro AUROC (mean ± std, 5 seeds)")
    ax.set_title("Giving the Transformer the CNN's built-in assumptions closes most of the gap\n"
                 "(plan Step 4, validation fold)", fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "outlook_closing_the_gap.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    lc = pd.read_csv(os.path.join(RESULTS_DIR, "learning_curve.csv"))
    seeds = pd.read_csv(os.path.join(RESULTS_DIR, "step4_seed_summary.csv"))
    projection_figure(lc)
    closing_gap_figure(seeds)


if __name__ == "__main__":
    main()
