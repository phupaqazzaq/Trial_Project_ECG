# Plan: next steps on the RTX 4050

Written on 18 November 2026 at the end of a session on the Mac. It records what was found, which problems are open, and the plan to continue at home on the RTX 4050 laptop.

All numbers below come from the original GPU runs (seed 42) that are committed in `results/`, unless a line says otherwise.

---

## 0. First thing at home: sync the repo

The home laptop has a local commit that was never pushed: `3371308`, the mock questions (`docs/mock_questions.md` plus two small fixes in `docs/qa_prep.md` and `docs/explanations.md`). Meanwhile GitHub `main` moved on (`cbcc799`, the confusion matrices). The two histories have split, so a plain push will be rejected.

```bash
git pull --rebase origin main
```

```bash
git push origin main
```

Then check that `docs/mock_questions.md`, `src/confusion.py` and this file are all there.

Windows commands in this plan use `.venv\Scripts\python.exe`. On the Mac it was `.venv/bin/python`.

---

## 1. What was done in this session

| Done | Where |
|---|---|
| Ran the whole project on the Mac (data download, cache, filter, hybrid retrain, website) | local only |
| Confusion matrices (TP/FP/FN/TN) for all 3 models, tag `v1-confusion-matrix`, merged into `main` | `src/confusion.py`, `results/confusion_matrix.md`, `figures/confusion_matrices.png` |
| Threshold sweep per class (TP/FP/FN/TN, precision, recall, F1 vs threshold) | `src/threshold_sweep.py`, `figures/threshold_sweep_*_val.png` |
| Correlation analysis: threshold vs FN and FP, all 4 diseases × 3 models | `src/threshold_correlation.py`, `figures/threshold_correlation_*_val.png` |
| Interactive study guide (simple and CS-level explanations, real data) | `docs/project_guide.html` |
| Found the exact dataset copy on Kaggle (v1.0.3) | see section 6 |

The Mac retrain of the hybrid (test macro AUROC 0.9195 vs 0.9235 on the 4050) was **not** committed. The repo keeps the original 4050 numbers.

---

## 2. Current problems

### 2.1 Confusion matrices: too many missed cases (FN)

Test fold, 2,158 ECGs, thresholds tuned on validation to maximise F1:

| Class | Has it | CNN missed (FN) | Transformer missed | Hybrid missed | Worst false alarms (FP) |
|---|---|---|---|---|---|
| MI | 550 | 122 | 167 | 160 | Transformer 243 |
| STTC | 521 | 86 | 120 | 89 | Transformer 189 |
| CD | 496 | 117 | **203** | 151 | CNN 125 |
| HYP | 262 | 104 | 105 | **132** (recall 0.50) | Transformer 142 |

- **HYP is the weak spot for every model.** The CNN misses 40 % of HYP cases; the hybrid misses half.
- **The thresholds were chosen to maximise F1, not to avoid misses.** For disease detection a missed case is usually worse than a false alarm, so F1 is the wrong goal for screening.

### 2.2 Overfitting

Every training graph (`figures/training_curves_*.png`) shows training loss falling while validation loss rises after the best epoch:

| Model | Train loss (start → end) | Validation loss (lowest → end) | Best epoch / epochs run |
|---|---|---|---|
| CNN | 0.34 → 0.20 | 0.271 (epoch 11) → 0.294 | 12 / 20 |
| **Transformer** | 0.43 → 0.19 | 0.320 (epochs 6 and 11) → **0.369** | 11 / 19 |
| Hybrid | 0.37 → 0.16 | 0.282 (epoch 12) → 0.338 | 12 / 20 |

The Transformer overfits the most. Early stopping saved the best checkpoint, so the reported numbers come from before the damage, but the models stop improving early.

### 2.3 Validation loss

- Validation loss bottoms out early (epochs 6–12) and then climbs. That's the same overfitting as above.
- Early stopping watches validation **AUROC**, not validation loss. The two can disagree: AUROC only cares about ranking, while loss also punishes over-confident probabilities. A rising validation loss with flat AUROC means the model is becoming over-confident (badly calibrated), not necessarily worse at ranking.

### 2.4 AUROC

Say this precisely, because the professor will check:

| Model | Test macro AUROC | Verdict |
|---|---|---|
| CNN | 0.927 | Close to published models on this task (~0.93). Not a problem. |
| Hybrid | 0.924 | Same level as the CNN. |
| **Transformer** | **0.890** | The real AUROC problem: below the CNN on every class, worst on MI (0.857). |

- Per class, **HYP is lowest** for every model (0.906 / 0.881 / 0.902).
- The CNN vs hybrid gap (0.004) is **not meaningful**: retraining the same hybrid on the Mac changed its score by 0.004 too. One seed per model is not enough to rank them.

### 2.5 Thresholds are unstable

- Each threshold is tuned on fold 9 only. Fold 9 has just 268 HYP ECGs.
- Bootstrapping fold 9 (200 resamples) moves the best hybrid HYP threshold anywhere between **0.21 and 0.57**.
- The chosen 0.50 gave test recall 0.50.

### 2.6 What the threshold analysis showed

- For every class and every model, a **higher threshold means more FN and fewer FP**. Spearman correlation is +1.000 for FN and −1.000 for FP. This is guaranteed by how thresholds work, so it confirms the direction rather than discovering anything.
- Pearson shows the trade-off is uneven: false alarms drop fast between 0 and about 0.2, then flatten. Misses keep rising steadily.
- **Thresholds cannot be compared across models.** Each model's probabilities have their own scale. Example: the Transformer has the lowest CD threshold (0.53) but the most CD misses (203), because it is the weaker model.

What a recall-first threshold would cost, chosen to catch at least 90 % of cases. CNN, validation fold only:

| Class | Threshold | FN | FP | F1 | Cost |
|---|---|---|---|---|---|
| STTC | 0.25 → 0.17 | 89 → 51 | 181 → 247 | 0.765 → 0.762 | almost free |
| MI | 0.35 → 0.15 | 118 → 51 | 166 → 346 | 0.748 → 0.711 | moderate |
| CD | 0.56 → 0.21 | 92 → 47 | 125 → 364 | 0.788 → 0.685 | expensive |
| HYP | 0.17 → 0.02 | 92 → 21 | 110 → 550 | 0.635 → 0.464 | very expensive (precision 0.31) |

---

## 3. Hypothesis to test first: is the training data sufficient?

The overfitting suggests the models, especially the Transformer, may need more data than 17,084 training ECGs (HYP has only 2,119). But overfitting can also mean the model is too big or under-regularised. The graphs alone cannot tell these apart.

**The test is a learning curve.** Train on 10 %, 25 %, 50 % and 100 % of the training ECGs, keeping everything else the same, and plot validation macro AUROC against the number of training ECGs.

| What the curve does | Meaning | Next move |
|---|---|---|
| Still rising steeply at 100 % | More data would help: hypothesis confirmed | Augmentation (fake "more data"), pretraining |
| Flat from 50 % to 100 % | Data is not the bottleneck | Change the model or regularisation instead |
| Transformer rising, CNN flat | The Transformer is data-hungry, the CNN is not | Strong evidence for the CNN-vs-Transformer explanation |

---

## 4. The plan, in order

Rules for every step (from CLAUDE.md):
- Never use fold 10 (test) to choose anything. Run experiments with `--no-test`.
- Seed 42.
- Stop after each step: write the note in `docs/explanations.md` and decide before moving on.

Expected run times on the 4050: CNN about 30 s, Transformer about 50 s, hybrid about 100 s per training run.

### Step 1: Learning curve (data sufficiency)

1. Add a `train_fraction` option (default 1.0) so a config can train on part of folds 1–8. Keep the official split and the training-set normalisation stats unchanged. In `get_dataloaders` in `src/dataset.py`, keep a seeded random subset of the training rows only:
   ```python
   if train_fraction < 1.0:
       rng = np.random.default_rng(seed)
       keep = rng.choice(len(train_x), int(train_fraction * len(train_x)), replace=False)
       train_x, train_y = train_x[keep], train_y[keep]
   ```
   Validation and test stay complete.
2. Configs: `configs/lc_cnn_{10,25,50}.yaml` and `configs/lc_transformer_{10,25,50}.yaml`. 100 % is the existing run.
3. Run each with `--no-test`, for example:
   ```bash
   .venv\Scripts\python.exe -m src.train --config configs/lc_cnn_25.yaml --no-test
   ```
4. Plot validation macro AUROC (and HYP AUROC) against the number of training ECGs, one line per model → `figures/learning_curve.png`.
5. Decide with the table in section 3.

Watch out: `update_summary` adds a row to `results/summary.csv` per run. Either give these runs clear names (`lc_...`) or skip the summary for them.

### Step 2: Reduce overfitting

Try one change at a time, validation only:
1. **Data augmentation, training set only:** random amplitude scaling (×0.9–1.1), small Gaussian noise, random time shift. CLAUDE.md lists scaling and noise as the allowed first options.
2. **Random 2.5 s crops** during training, averaging the predictions over crops at evaluation (the method of the PTB-XL benchmark paper by Strodthoff et al.).
3. **Transformer only:** more dropout (0.2), more weight decay, or 2 layers instead of 4.

Success means validation loss stays flat for longer and validation AUROC rises.

### Step 3: Thresholds that put misses first

1. Add a threshold rule option in `src/evaluate.py`: `f1` (current), `f2` (weights recall twice as much), or `recall_target` (for example ≥ 0.90). Always chosen on validation.
2. Make thresholds more stable: take the median best threshold over bootstrap resamples of fold 9 instead of one argmax.
3. Report **sensitivity** (= recall) and **specificity** (= TN / (TN + FP)) per class next to F1. These are what doctors expect.

### Step 4: Several seeds

Train each final model with 3–5 seeds and report mean ± standard deviation. This answers "is the CNN really better than the hybrid?" and gives the confidence intervals the project is missing. Averaging the seeds' predictions also gives an ensemble. Averaging CNN + hybrid alone gave only a small gain on validation (0.9337 vs 0.9327).

### Step 5: Final evaluation, once

1. Freeze the chosen setup.
2. Run the test fold **once**.
3. Then rerun `python -m src.confusion`, `python -m src.evaluate --final-table ...` and the threshold graphs.
4. Update `README.md`, `docs/explanations.md`, `docs/qa_prep.md` and `docs/mock_questions.md` with the new numbers.

---

## 5. Things to say carefully to the professor

- "Higher threshold → more misses, fewer false alarms" is true for every class and model. Spearman ±1 is guaranteed by how thresholds work, so present it as confirming the trade-off, not as a discovery.
- The CNN's AUROC (0.927) is near published results. The AUROC problem is the Transformer and the HYP class, not the project as a whole.
- One seed per model: differences under about 0.005 AUROC are not meaningful.
- The thresholds maximise F1. For screening, a recall-first rule is the better choice, and it lowers F1 on purpose.

---

## 6. Data source

- Official: PTB-XL **v1.0.3**, PhysioNet: https://physionet.org/content/ptb-xl/1.0.3/ (cite this one).
- Fast mirror used on the Mac: `https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3/` (only `records100/` and the two CSV files are needed, about 600 MB).
- Same version on Kaggle (community upload, checked: 21,799 ECGs, 18,869 patients, v1.0.3 changelog, identical CSV sizes): https://www.kaggle.com/datasets/garethwmch/ptb-xl-1-0-3
- Not the same version: the PhysioNet upload on Kaggle is v1.0.1 (21,837 ECGs), so it would not reproduce the numbers.

---

## 7. Useful commands

```bash
.venv\Scripts\python.exe -m src.confusion
```

```bash
.venv\Scripts\python.exe -m src.threshold_sweep --cls MI
```

```bash
.venv\Scripts\python.exe -m src.threshold_correlation
```

```bash
.venv\Scripts\python.exe -m src.app
```
