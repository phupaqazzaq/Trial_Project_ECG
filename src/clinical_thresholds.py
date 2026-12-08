"""Choosing TP / FP / FN / TN trade-offs the way a hospital would.

F1 treats a missed disease (FN) and a false alarm (FP) as equally bad. In medicine they are
not: a missed heart attack can kill, a false alarm costs a cardiologist a few minutes.
This script looks at three ways to build that into the thresholds. Every threshold is
chosen on the VALIDATION fold (fold 9). The test fold (fold 10) is only scored afterwards
with those frozen thresholds, as a check; nothing is picked by looking at it.

1. Cost-weighted thresholds (per disease class).
   Say one missed case costs r times as much as one false alarm. The best threshold is the
   one with the lowest total cost  r * FN + 1 * FP  on validation. Decision theory says that
   for well-calibrated probabilities this threshold is 1 / (1 + r) (r = 5 -> 0.17).
2. The patient-level "all clear" check.
   A doctor reads one answer per ECG, not five. The ECG is reported "no disease found" when
   all four disease classes (MI, STTC, CD, HYP) are below their thresholds. The worst error
   in a hospital is a sick patient reported "all clear", so that FN count is the key number.
3. Three-zone triage (rule-out / refer / rule-in).
   Instead of one cut-off, use two. Low score -> "very likely normal", high score -> "very
   likely abnormal", and everything in between goes to a cardiologist. The model handles
   the easy cases and a human checks the uncertain ones.

Model: the 1D-CNN 5-seed ensemble (the best test macro AUROC in plan Step 5). The saved
probabilities in results/ensemble_cnn/ are reused; nothing is trained.

Run:
    python -m src.clinical_thresholds
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import CLASSES, FIG_DIR, RESULTS_DIR, load_cache, split_masks

RUN = "ensemble_cnn"
DISEASES = ["MI", "STTC", "CD", "HYP"]           # NORM is not a disease to "miss"
GRID = np.round(np.arange(0.005, 1.0, 0.005), 3)  # candidate thresholds
COST_RATIOS = [1, 2, 3, 5, 10, 20]                # cost of one miss / cost of one false alarm
MAIN_RATIO = 5                                    # the ratio used for the main comparison
RULE_OUT_SENSITIVITY = 0.99  # triage: the "all clear" zone may contain at most 1 % of the sick
RULE_IN_PRECISION = 0.98     # triage: at least 98 % of the "abnormal" zone must truly be sick


def counts(y, pred):
    """TP, FP, FN, TN for boolean truth y and boolean prediction pred."""
    return (int((pred & y).sum()), int((pred & ~y).sum()),
            int((~pred & y).sum()), int((~pred & ~y).sum()))


def cost_threshold(y, p, ratio):
    """Threshold with the lowest  ratio * FN + FP  (ties -> the higher threshold)."""
    costs = [ratio * counts(y, p >= t)[2] + counts(y, p >= t)[1] for t in GRID]
    best = min(costs)
    return float(max(t for t, c in zip(GRID, costs) if c == best))


def load_split(split):
    """True labels (bool) and the ensemble's probabilities for one split."""
    data = load_cache()
    y = data["Y"][split_masks(data["folds"])[split]].astype(bool)
    p = np.load(os.path.join(RESULTS_DIR, RUN, f"{split}_probs.npy"))
    return y, p


def patient_counts(y, p, thresholds):
    """Patient-level 2x2: is the ECG abnormal (any disease), and did the model flag it?"""
    truth = y[:, 1:].any(axis=1)  # columns 1-4 are MI, STTC, CD, HYP
    flagged = np.zeros(len(y), dtype=bool)
    for name in DISEASES:
        i = CLASSES.index(name)
        flagged |= p[:, i] >= thresholds[name]
    tp, fp, fn, tn = counts(truth, flagged)
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            # NPV: of the ECGs reported "all clear", how many really are normal?
            "NPV": tn / (tn + fn) if tn + fn else float("nan"),
            "PPV": tp / (tp + fp) if tp + fp else float("nan")}


def cost_sweep(yv, pv):
    """Part 1: for each class and cost ratio, the validation-chosen threshold and its counts."""
    rows = []
    for name in DISEASES:
        i = CLASSES.index(name)
        for r in COST_RATIOS:
            t = cost_threshold(yv[:, i], pv[:, i], r)
            tp, fp, fn, tn = counts(yv[:, i], pv[:, i] >= t)
            rows.append({"class": name, "cost_ratio": r, "threshold": t,
                         "theory_threshold": round(1 / (1 + r), 3),
                         "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                         "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp)})
    return pd.DataFrame(rows)


def tradeoff_figure(yv, pv, sweep, f1_thr):
    """Missed cases vs false alarms for every threshold, with the chosen points marked."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, name in zip(axes, DISEASES):
        i = CLASSES.index(name)
        fn = [counts(yv[:, i], pv[:, i] >= t)[2] for t in GRID]
        fp = [counts(yv[:, i], pv[:, i] >= t)[1] for t in GRID]
        ax.plot(fp, fn, color="grey", lw=1.2, label="every threshold")
        part = sweep[sweep["class"] == name]
        for r, marker in [(1, "o"), (MAIN_RATIO, "s"), (10, "^")]:
            row = part[part["cost_ratio"] == r].iloc[0]
            ax.scatter(row["FP"], row["FN"], marker=marker, s=60, zorder=3,
                       label=f"miss = {r}x alarm (t={row['threshold']:.2f})")
        tp, fpp, fnn, tn = counts(yv[:, i], pv[:, i] >= f1_thr[name])
        ax.scatter(fpp, fnn, marker="x", color="black", s=60, zorder=4,
                   label=f"F1 rule (t={f1_thr[name]:.2f})")
        ax.set_title(f"{name} ({int(yv[:, i].sum())} cases in validation)")
        ax.set_xlabel("False alarms (FP)")
        ax.set_ylabel("Missed cases (FN)")
        ax.set_xlim(0, 900)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Missed cases vs false alarms on the validation fold (1D-CNN ensemble): "
                 "higher miss cost moves the threshold down the curve", fontsize=11)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "clinical_cost_tradeoff.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def patient_figure(patient):
    """Sick ECGs reported 'all clear' (FN) and healthy ECGs flagged (FP) for each rule."""
    rules = list(dict.fromkeys(patient["rule"]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, col, title, color in [(axes[0], "FN", "Sick ECGs reported 'all clear' (FN)", "tab:red"),
                                  (axes[1], "FP", "Normal ECGs flagged for review (FP)", "tab:grey")]:
        x = np.arange(len(rules))
        for shift, split, alpha in [(-0.2, "validation", 0.5), (0.2, "test", 0.9)]:
            vals = [patient[(patient["rule"] == r) & (patient["split"] == split)][col].iloc[0]
                    for r in rules]
            ax.bar(x + shift, vals, width=0.4, color=color, alpha=alpha, label=split)
            for xi, v in zip(x + shift, vals):
                ax.text(xi, v + 4, str(v), ha="center", fontsize=8)
        ax.set_xticks(x, rules, fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("ECGs")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Patient-level errors for each threshold rule (1D-CNN ensemble; thresholds "
                 "chosen on validation)", fontsize=11)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "clinical_patient_level.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def triage(y, p, t_low, t_high):
    """Part 3: put each ECG in a zone using its highest disease probability."""
    truth = y[:, 1:].any(axis=1)
    score = p[:, 1:].max(axis=1)
    zones = np.where(score < t_low, "all clear", np.where(score >= t_high, "abnormal", "refer"))
    rows = []
    for z in ["all clear", "refer", "abnormal"]:
        inside = zones == z
        rows.append({"zone": z, "ECGs": int(inside.sum()), "share": inside.mean(),
                     "truly_normal": int((inside & ~truth).sum()),
                     "truly_abnormal": int((inside & truth).sum())})
    return pd.DataFrame(rows)


def triage_thresholds(yv, pv):
    """Pick the two triage cut-offs on validation."""
    truth = yv[:, 1:].any(axis=1)
    score = pv[:, 1:].max(axis=1)
    # t_low: the HIGHEST cut-off that still keeps >= 99 % of sick ECGs above it.
    ok = [t for t in GRID if (score[truth] >= t).mean() >= RULE_OUT_SENSITIVITY]
    t_low = float(max(ok))
    # t_high: the LOWEST cut-off where >= 98 % of the ECGs above it are truly sick.
    ok = [t for t in GRID if (score >= t).sum() and truth[score >= t].mean() >= RULE_IN_PRECISION]
    t_high = float(min(ok))
    return t_low, t_high


def triage_figure(tables):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels, normal, sick = [], [], []
    for split, tab in tables.items():
        for _, row in tab.iterrows():
            labels.append(f"{split}\n{row['zone']}")
            normal.append(row["truly_normal"])
            sick.append(row["truly_abnormal"])
    x = np.arange(len(labels))
    ax.bar(x, normal, color="tab:green", label="truly normal")
    ax.bar(x, sick, bottom=normal, color="tab:red", label="truly abnormal (any disease)")
    for xi, n, s in zip(x, normal, sick):
        ax.text(xi, n + s + 15, f"{n + s}\n({s} sick)", ha="center", fontsize=8)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("ECGs")
    ax.set_ylim(0, max(n + s for n, s in zip(normal, sick)) * 1.2)
    ax.set_title("Three-zone triage (cut-offs chosen on validation, then frozen for test)",
                 fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "clinical_triage_zones.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    yv, pv = load_split("val")
    yt, pt = load_split("test")
    with open(os.path.join(RESULTS_DIR, RUN, "metrics.json")) as f:
        saved = json.load(f)

    # Part 1: cost-weighted thresholds per class (validation only).
    sweep = cost_sweep(yv, pv)
    sweep.to_csv(os.path.join(RESULTS_DIR, "clinical_cost_sweep_val.csv"), index=False)
    print(sweep[sweep["cost_ratio"].isin([1, MAIN_RATIO, 10])].to_string(index=False))
    tradeoff_figure(yv, pv, sweep, saved["thresholds"])

    # Part 2: patient-level "all clear" check for each threshold rule.
    rules = {"F1": saved["thresholds"], "recall>=0.90": saved["thresholds_recall90"]}
    for r in [MAIN_RATIO, 10]:
        rules[f"cost {r}:1"] = {n: float(sweep[(sweep["class"] == n) & (sweep["cost_ratio"] == r)]
                                        ["threshold"].iloc[0]) for n in DISEASES}
    rows = []
    for rule, thr in rules.items():
        for split, (y, p) in {"validation": (yv, pv), "test": (yt, pt)}.items():
            rows.append({"rule": rule, "split": split, **patient_counts(y, p, thr),
                         **{f"thr_{n}": thr[n] for n in DISEASES}})
    patient = pd.DataFrame(rows)
    patient.to_csv(os.path.join(RESULTS_DIR, "clinical_patient_level.csv"), index=False)
    print(patient.round(3).to_string(index=False))
    patient_figure(patient)

    # Part 3: three-zone triage.
    t_low, t_high = triage_thresholds(yv, pv)
    print(f"Triage cut-offs from validation: all clear < {t_low:.3f} <= refer < {t_high:.3f} "
          f"<= abnormal")
    tables = {"validation": triage(yv, pv, t_low, t_high), "test": triage(yt, pt, t_low, t_high)}
    for split, tab in tables.items():
        tab.insert(0, "split", split)
        print(tab.round(3).to_string(index=False))
    pd.concat(tables.values()).assign(t_low=t_low, t_high=t_high).to_csv(
        os.path.join(RESULTS_DIR, "clinical_triage.csv"), index=False)
    triage_figure(tables)


if __name__ == "__main__":
    main()
