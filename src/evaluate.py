"""Milestone 3: metrics, threshold tuning and result tables.

Run with:  python -m src.evaluate --run cnn
(train.py calls this automatically at the end of a training run)
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from src.data import CLASSES, RESULTS_DIR
from src.dataset import get_dataloaders
from src.models import build_model
from src.utils import SEED, get_device

SUMMARY_FILE = os.path.join(RESULTS_DIR, "summary.csv")


@torch.no_grad()
def predict(model, loader, device):
    """Run the model on a whole split. Returns probabilities and true labels, both (N, 5)."""
    model.eval()
    all_probs, all_labels = [], []
    for x, y in loader:
        logits = model(x.to(device))
        all_probs.append(torch.sigmoid(logits).float().cpu().numpy())  # sigmoid: each class independent
        all_labels.append(y.numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)


def auroc_scores(labels, probs):
    """AUROC for each class and their plain average (macro AUROC)."""
    per_class = roc_auc_score(labels, probs, average=None)
    return float(per_class.mean()), {c: float(v) for c, v in zip(CLASSES, per_class)}


THRESHOLD_GRID = np.arange(0.05, 0.96, 0.01)  # candidate cut-offs 0.05, 0.06, ..., 0.95


def counts_per_threshold(y, p, grid=THRESHOLD_GRID):
    """TP, FP, FN, TN of ONE class for every threshold in the grid at once.

    y: (N,) true 0/1 labels, p: (N,) predicted probabilities.
    Each output has one value per threshold.
    """
    pred = p[:, None] >= grid[None, :]  # (N, thresholds): predicted positive?
    pos = y[:, None].astype(bool)       # (N, 1): really positive?
    tp = (pred & pos).sum(axis=0)
    fp = (pred & ~pos).sum(axis=0)
    fn = (~pred & pos).sum(axis=0)
    tn = (~pred & ~pos).sum(axis=0)
    return tp, fp, fn, tn


def best_threshold(y, p, rule="f1", recall_target=0.90):
    """Pick one class's threshold by a rule.

    f1:            best F1 (precision and recall count the same) -> the original choice.
    f2:            best F2 (recall counts twice as much as precision) -> fewer misses.
    recall_target: the HIGHEST threshold that still finds >= recall_target of the positives.
                   Recall only falls as the threshold rises, so the highest such threshold
                   reaches the target with the fewest false alarms.
    """
    tp, fp, fn, tn = counts_per_threshold(y, p)
    if rule in ("f1", "f2"):
        b2 = 1 if rule == "f1" else 4  # beta squared: beta = 1 for F1, beta = 2 for F2
        # F-beta = (1 + b2) TP / ((1 + b2) TP + b2 FN + FP); 0 when there is nothing to count
        denom = (1 + b2) * tp + b2 * fn + fp
        score = np.where(denom > 0, (1 + b2) * tp / np.maximum(denom, 1), 0.0)
        return float(THRESHOLD_GRID[int(np.argmax(score))])
    if rule == "recall_target":
        recall = tp / np.maximum(tp + fn, 1)
        ok = np.flatnonzero(recall >= recall_target)
        # if even the lowest threshold misses the target, use the lowest threshold
        return float(THRESHOLD_GRID[ok.max()]) if len(ok) else float(THRESHOLD_GRID[0])
    raise ValueError(f"unknown threshold rule: {rule}")


def tune_thresholds(val_labels, val_probs, rule="f1", recall_target=0.90, n_boot=0, seed=SEED):
    """For each class, choose the probability cut-off on VALIDATION with the given rule.

    n_boot = 0:  one choice on the whole validation set (the original method).
    n_boot > 0:  bootstrap median. Resample the validation ECGs with replacement n_boot
                 times, pick the best threshold in each resample, and keep the median.
                 One argmax can jump around because of a few ECGs near the cut-off;
                 the median over many resamples is more stable.
    """
    rng = np.random.default_rng(seed)
    thresholds = {}
    for i, name in enumerate(CLASSES):
        y, p = val_labels[:, i], val_probs[:, i]
        if n_boot == 0:
            thresholds[name] = best_threshold(y, p, rule, recall_target)
        else:
            picks = []
            for _ in range(n_boot):
                idx = rng.integers(0, len(y), len(y))  # same size, drawn with replacement
                picks.append(best_threshold(y[idx], p[idx], rule, recall_target))
            thresholds[name] = float(np.median(picks))
    return thresholds


def classification_metrics(labels, probs, thresholds):
    """Per-class F1 / precision / recall (= sensitivity) / specificity after thresholding."""
    out = {}
    for i, name in enumerate(CLASSES):
        y = labels[:, i].astype(bool)
        pred = probs[:, i] >= thresholds[name]
        tn = int((~pred & ~y).sum())
        fp = int((pred & ~y).sum())
        out[name] = {
            "f1": float(f1_score(y, pred, zero_division=0)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),  # = sensitivity
            # specificity = share of ECGs WITHOUT the class that are correctly left unflagged
            "specificity": tn / max(tn + fp, 1),
        }
    return out


def update_summary(row):
    """Add (or replace) one row per run in results/summary.csv."""
    new = pd.DataFrame([row])
    if os.path.exists(SUMMARY_FILE):
        old = pd.read_csv(SUMMARY_FILE)
        old = old[old["run"] != row["run"]]  # re-running a model replaces its old row
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(SUMMARY_FILE, index=False)


def evaluate_run(run_name, use_test=True):
    """Load the best checkpoint of a run and compute all metrics.

    use_test=False is for quick experiments: only validation numbers are computed,
    so the test fold is never used to choose between variants.
    """
    run_dir = os.path.join(RESULTS_DIR, run_name)
    with open(os.path.join(run_dir, "config.yaml")) as f:
        config = yaml.safe_load(f)
    with open(os.path.join(run_dir, "train_info.json")) as f:
        train_info = json.load(f)

    device = get_device()
    model = build_model(config).to(device)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location=device))
    loaders, _ = get_dataloaders(config["batch_size"])

    # 1) Validation: AUROC and threshold tuning.
    val_probs, val_labels = predict(model, loaders["val"], device)
    val_macro, val_per_class = auroc_scores(val_labels, val_probs)
    # Threshold rule from the config; runs without these keys keep the original F1 rule.
    rule = config.get("threshold_rule", "f1")
    thresholds = tune_thresholds(val_labels, val_probs, rule=rule,
                                 recall_target=config.get("recall_target", 0.90),
                                 n_boot=config.get("threshold_bootstrap", 0))
    np.save(os.path.join(run_dir, "val_probs.npy"), val_probs)

    metrics = {
        "run": run_name,
        "model": config["model"],
        **train_info,
        "val_macro_auroc": val_macro,
        "val_auroc_per_class": val_per_class,
        "threshold_rule": rule,
        "thresholds": thresholds,
    }
    row = {"run": run_name, "model": config["model"], "params": train_info["params"],
           "train_time_s": train_info["train_time_s"], "best_epoch": train_info["best_epoch"],
           "val_macro_auroc": round(val_macro, 4)}
    print(f"[{run_name}] val macro AUROC: {val_macro:.4f}")

    # 2) Test: thresholds from validation are applied unchanged.
    if use_test:
        test_probs, test_labels = predict(model, loaders["test"], device)
        test_macro, test_per_class = auroc_scores(test_labels, test_probs)
        per_class = classification_metrics(test_labels, test_probs, thresholds)
        macro_f1 = float(np.mean([m["f1"] for m in per_class.values()]))
        np.save(os.path.join(run_dir, "test_probs.npy"), test_probs)

        metrics.update({"test_macro_auroc": test_macro, "test_auroc_per_class": test_per_class,
                        "test_macro_f1": macro_f1, "test_per_class": per_class})
        row["test_macro_auroc"] = round(test_macro, 4)
        for name in CLASSES:
            row[f"test_auroc_{name}"] = round(test_per_class[name], 4)
        row["test_macro_f1"] = round(macro_f1, 4)

        print(f"[{run_name}] TEST macro AUROC: {test_macro:.4f}, macro F1: {macro_f1:.4f}")
        for name in CLASSES:
            m = per_class[name]
            print(f"  {name:5s} AUROC {test_per_class[name]:.4f}  F1 {m['f1']:.3f}  "
                  f"precision {m['precision']:.3f}  sensitivity {m['recall']:.3f}  "
                  f"specificity {m['specificity']:.3f}  (threshold {thresholds[name]:.2f})")

    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    update_summary(row)
    return metrics


def write_final_table(runs):
    """Clean markdown table of the v1 models -> results/final_table_v1.md.

    v1 history only (one seed-42 run per model). The final table, results/final_table.md,
    is written by src.final_eval (plan Step 5); a separate file name keeps it from being overwritten.
    """
    names = {"cnn": "1D-CNN (baseline)", "transformer": "Patch Transformer",
             "hybrid": "Hybrid CNN + Transformer"}
    lines = ["# Final results on the PTB-XL test fold (fold 10)", "",
             "| Model | Parameters | Train time | Macro AUROC | "
             + " | ".join(f"AUROC {c}" for c in CLASSES) + " | Macro F1 |",
             "|---|---|---|---|" + "---|" * len(CLASSES) + "---|"]
    for run in runs:
        with open(os.path.join(RESULTS_DIR, run, "metrics.json")) as f:
            m = json.load(f)
        per_class = " | ".join(f"{m['test_auroc_per_class'][c]:.3f}" for c in CLASSES)
        lines.append(f"| {names.get(run, run)} | {m['params']:,} | {m['train_time_s']:.0f} s | "
                     f"**{m['test_macro_auroc']:.4f}** | {per_class} | {m['test_macro_f1']:.3f} |")
    lines += ["", "- Test fold = official PTB-XL fold 10 (2,158 ECGs), used once per model.",
              "- Thresholds for F1 were tuned per class on the validation fold (fold 9).",
              "- Train time: one run on an NVIDIA RTX 4050 laptop GPU, seed 42, with early stopping.",
              "- Published deep models reach about 0.93 macro AUROC on this task."]
    with open(os.path.join(RESULTS_DIR, "final_table_v1.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="run name to evaluate, e.g. cnn")
    parser.add_argument("--no-test", action="store_true", help="validation metrics only")
    parser.add_argument("--final-table", nargs="+", help="v1 runs to put in results/final_table_v1.md")
    args = parser.parse_args()
    if args.run:
        evaluate_run(args.run, use_test=not args.no_test)
    if args.final_table:
        write_final_table(args.final_table)
