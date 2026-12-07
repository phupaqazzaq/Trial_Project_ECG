"""Two ways to raise the score WITHOUT training (validation fold only).

1. Shift averaging (test-time augmentation): run each validation ECG through the model
   5 times, shifted in time by -0.5, -0.25, 0, +0.25, +0.5 s, and average the 5 answers.
   An ECG has no fixed start, so every shifted copy is an equally valid view of the same
   heart. Averaging smooths out answers that depend on where a beat happens to land.
   The shifts are circular and within +-50 steps, the same as the time shift in training.

2. Model mixing: average the predicted probabilities of different models
   (CNN, hybrid, Transformer). They are built differently, so they make partly
   different mistakes, and the average can be better than each one.

All settings (the 5 shifts, equal weights) are fixed in advance, not tuned, so the
validation score stays an honest estimate. The test fold is not loaded.

Run with:  python -m src.combine
"""

import os

import numpy as np
import pandas as pd
import torch
import yaml

from src.data import RESULTS_DIR
from src.dataset import load_splits
from src.evaluate import auroc_scores
from src.models import build_model
from src.seeds import SEEDS, run_name
from src.utils import get_device

# The best version of each model (from the 5-seed check in results/tuning_summary.md).
VERSIONS = {
    "tune_cnn_ema": "CNN + EMA",
    "tune_hybrid_shift_ema": "Hybrid + time shift + EMA",
    "tune_transformer_shift_ema_e100": "Transformer + time shift + EMA",
}
SHIFTS = [-50, -25, 0, 25, 50]  # in steps; 100 steps = 1 s
MIXES = {  # model mixes to score, each as a list of versions
    "CNN + hybrid": ["tune_cnn_ema", "tune_hybrid_shift_ema"],
    "CNN + hybrid + Transformer": list(VERSIONS),
}
OUT_DIR = os.path.join(RESULTS_DIR, "combine")


def load_model(run, device):
    """Rebuild a trained model from its saved config and best checkpoint."""
    with open(os.path.join(RESULTS_DIR, run, "config.yaml")) as f:
        config = yaml.safe_load(f)
    model = build_model(config).to(device)
    model.load_state_dict(torch.load(os.path.join(RESULTS_DIR, run, "best.pt"), map_location=device))
    model.eval()
    return model


@torch.no_grad()
def predict_shifted(model, x, shift, device, batch_size=256):
    """Probabilities (N, 5) for all ECGs in x (N, 12, 1000), shifted in time by `shift` steps."""
    probs = []
    for i in range(0, len(x), batch_size):
        batch = torch.roll(x[i:i + batch_size], shift, dims=-1).to(device)
        probs.append(torch.sigmoid(model(batch)).float().cpu().numpy())
    return np.concatenate(probs)


def all_predictions(x, device):
    """For every run: plain probabilities (shift 0) and shift-averaged probabilities.

    Saved to results/combine/ so the scoring below can be rerun without the models.
    """
    os.makedirs(OUT_DIR, exist_ok=True)
    preds = {}
    for version in VERSIONS:
        for seed in SEEDS:
            run = run_name(version, seed)
            file = os.path.join(OUT_DIR, f"{run}_val_shift_probs.npy")
            if not os.path.exists(file):
                model = load_model(run, device)
                shifted = np.stack([predict_shifted(model, x, s, device) for s in SHIFTS])
                np.save(file, shifted)  # (5 shifts, N, 5 classes)
            shifted = np.load(file)
            preds[run] = {"plain": shifted[SHIFTS.index(0)], "shift_avg": shifted.mean(axis=0)}
    return preds


def score(labels, probs_list):
    """Macro AUROC of the plain average of several runs' probabilities."""
    return auroc_scores(labels, np.mean(probs_list, axis=0))[0]


def main():
    device = get_device()
    val = load_splits()["val"]  # validation fold only
    x = torch.from_numpy(np.ascontiguousarray(val["x"].transpose(0, 2, 1)))  # (N, 12, 1000)
    labels = val["y"]
    preds = all_predictions(x, device)

    rows = []
    for kind in ["plain", "shift_avg"]:
        # One run at a time (mean +- std over the 5 seeds), then the 5-seed ensemble.
        for version, label in VERSIONS.items():
            singles = [score(labels, [preds[run_name(version, s)][kind]]) for s in SEEDS]
            ensemble = score(labels, [preds[run_name(version, s)][kind] for s in SEEDS])
            rows.append({"predictions": kind, "what": label, "runs": 5,
                         "single_mean": np.mean(singles), "single_std": np.std(singles, ddof=1),
                         "ensemble": ensemble})
        # Model mixes: one run of each model with the same seed (mean +- std over the
        # 5 seeds), then all seeds of all the models in the mix together.
        for mix, versions in MIXES.items():
            per_seed = [score(labels, [preds[run_name(v, s)][kind] for v in versions])
                        for s in SEEDS]
            everything = score(labels, [preds[run_name(v, s)][kind]
                                        for v in versions for s in SEEDS])
            rows.append({"predictions": kind, "what": mix, "runs": 5 * len(versions),
                         "single_mean": np.mean(per_seed), "single_std": np.std(per_seed, ddof=1),
                         "ensemble": everything})

    table = pd.DataFrame(rows)
    table.round(4).to_csv(os.path.join(RESULTS_DIR, "combine_summary.csv"), index=False)
    print("Validation macro AUROC. 'single' = one run (or one run of each model in a mix),")
    print("mean +- std over 5 seeds; 'ensemble' = all 5 seeds averaged.")
    for _, r in table.iterrows():
        print(f"  {r['predictions']:<9} {r['what']:<32} single {r['single_mean']:.4f} "
              f"± {r['single_std']:.4f}   ensemble ({r['runs']:>2} runs) {r['ensemble']:.4f}")
    print(f"Saved {RESULTS_DIR}/combine_summary.csv")


if __name__ == "__main__":
    main()
