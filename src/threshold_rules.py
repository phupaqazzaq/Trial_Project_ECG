"""Plan Step 3: thresholds that put misses first (validation fold only).

Compares three ways of choosing each class's threshold:
  F1             best F1, the original rule
  F2             best F2, recall counts twice as much as precision
  recall >= 0.90 highest threshold that still finds 90 % of the positives
each with a single argmax and with the bootstrap median (200 resamples).

Fair comparison without touching the test fold: fold 9 is split into two halves BY PATIENT.
Thresholds are tuned on half A and scored on half B, then the other way round, and the
two scored halves are pooled. So no ECG is scored with a threshold that was tuned on it.
The gap between the half-A and half-B thresholds shows how stable a rule is.

No model is run: it reads each run's saved validation probabilities (val_probs.npy).
    python -m src.threshold_rules
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import CACHE_DIR, CLASSES, FIG_DIR, RESULTS_DIR, VAL_FOLD, load_metadata
from src.evaluate import tune_thresholds
from src.utils import SEED

RUNS = ["cnn", "transformer", "hybrid", "aug_transformer_shift"]
RULES = {"F1": "f1", "F2": "f2", "recall>=0.90": "recall_target"}
METHODS = {"argmax": 0, "bootstrap median": 200}  # value = number of bootstrap resamples
DISEASES = ["MI", "STTC", "CD", "HYP"]  # for NORM a "miss" is a healthy ECG not called normal


def load_validation():
    """True labels and patient ids of the validation ECGs, in the same order as val_probs.npy."""
    folds = np.load(os.path.join(CACHE_DIR, "folds.npy"))
    labels = np.load(os.path.join(CACHE_DIR, "Y.npy"))[folds == VAL_FOLD]
    meta = load_metadata()  # same ECG order as the cache
    patients = meta["patient_id"].to_numpy()[folds == VAL_FOLD]
    return labels, patients


def patient_halves(patients, seed=SEED):
    """Boolean mask of half A; every ECG of a patient lands in the same half."""
    unique = np.unique(patients)
    rng = np.random.default_rng(seed)
    half_a = rng.permutation(unique)[: len(unique) // 2]
    return np.isin(patients, half_a)


def counts(y, pred):
    y = y.astype(bool)
    return {"tp": int((pred & y).sum()), "fp": int((pred & ~y).sum()),
            "fn": int((~pred & y).sum()), "tn": int((~pred & ~y).sum())}


def cross_fit(labels, probs, in_a, rule, n_boot):
    """Tune on one half, score on the other, both ways. Returns one row per class."""
    t_a = tune_thresholds(labels[in_a], probs[in_a], rule=rule, n_boot=n_boot)
    t_b = tune_thresholds(labels[~in_a], probs[~in_a], rule=rule, n_boot=n_boot)
    rows = []
    for i, name in enumerate(CLASSES):
        pred = np.zeros(len(labels), dtype=bool)
        pred[~in_a] = probs[~in_a, i] >= t_a[name]  # half B scored with half A's threshold
        pred[in_a] = probs[in_a, i] >= t_b[name]    # half A scored with half B's threshold
        c = counts(labels[:, i], pred)
        sens = c["tp"] / max(c["tp"] + c["fn"], 1)
        prec = c["tp"] / max(c["tp"] + c["fp"], 1)
        rows.append({
            "class": name, **c,
            "sensitivity": sens,
            "specificity": c["tn"] / max(c["tn"] + c["fp"], 1),
            "precision": prec,
            "f1": 2 * prec * sens / max(prec + sens, 1e-12),
            "threshold_A": t_a[name], "threshold_B": t_b[name],
            "threshold_gap": abs(t_a[name] - t_b[name]),  # small gap = stable rule
        })
    return rows


def plot(table, run="cnn"):
    """Sensitivity and specificity per class for each rule (one model, bootstrap median)."""
    part = table[(table["run"] == run) & (table["method"] == "bootstrap median")]
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(16, 3.8), sharey=True)
    x = np.arange(len(RULES))
    for ax, name in zip(axes, CLASSES):
        rows = part[part["class"] == name].set_index("rule").loc[list(RULES)]
        ax.bar(x - 0.2, rows["sensitivity"], 0.4, label="sensitivity (positives found)", color="#2a6fdb")
        ax.bar(x + 0.2, rows["specificity"], 0.4, label="specificity (negatives left alone)", color="#e8833a")
        for xi, (s, sp) in enumerate(zip(rows["sensitivity"], rows["specificity"])):
            ax.text(xi - 0.2, s + 0.01, f"{s:.2f}", ha="center", fontsize=7)
            ax.text(xi + 0.2, sp + 0.01, f"{sp:.2f}", ha="center", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(list(RULES), fontsize=8)
        ax.set_title(name)
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("share")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"Step 3: threshold rules for the {run.upper()} (validation fold, tuned on one "
                 "half of the patients, scored on the other; bootstrap-median thresholds)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "step3_threshold_rules.png"), dpi=150)
    plt.close(fig)


def main():
    labels, patients = load_validation()
    in_a = patient_halves(patients)
    print(f"Validation fold: {len(labels)} ECGs, half A {in_a.sum()} / half B {(~in_a).sum()} ECGs")

    rows = []
    final_thresholds = {}
    for run in RUNS:
        probs = np.load(os.path.join(RESULTS_DIR, run, "val_probs.npy"))
        final_thresholds[run] = {}
        for rule_name, rule in RULES.items():
            for method, n_boot in METHODS.items():
                for r in cross_fit(labels, probs, in_a, rule, n_boot):
                    rows.append({"run": run, "rule": rule_name, "method": method, **r})
            # Candidate thresholds for Step 5: bootstrap median on the WHOLE fold 9.
            t = tune_thresholds(labels, probs, rule=rule, n_boot=200)
            final_thresholds[run][rule_name] = {c: round(v, 3) for c, v in t.items()}
    table = pd.DataFrame(rows)
    table.round(4).to_csv(os.path.join(RESULTS_DIR, "step3_threshold_rules.csv"), index=False)
    with open(os.path.join(RESULTS_DIR, "step3_thresholds.json"), "w") as f:
        json.dump(final_thresholds, f, indent=2)

    # Short summary: the four disease classes added up.
    dis = table[table["class"].isin(DISEASES)]
    summary = dis.groupby(["run", "rule", "method"], sort=False).agg(
        misses=("fn", "sum"), false_alarms=("fp", "sum"),
        mean_sensitivity=("sensitivity", "mean"), mean_specificity=("specificity", "mean"),
        mean_f1=("f1", "mean"), mean_threshold_gap=("threshold_gap", "mean")).reset_index()
    summary.round(3).to_csv(os.path.join(RESULTS_DIR, "step3_summary.csv"), index=False)
    print(summary.round(3).to_string(index=False))
    plot(table)
    print(f"Saved {RESULTS_DIR}/step3_threshold_rules.csv, step3_summary.csv, step3_thresholds.json "
          f"and {FIG_DIR}/step3_threshold_rules.png")


if __name__ == "__main__":
    main()
