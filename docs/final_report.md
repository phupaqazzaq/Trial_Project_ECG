# ECG Disease Prediction on PTB-XL: Final Report

**Project:** Patch Transformer + LLM report (individual trial project for Aj. Tipajin's senior project)
**Author:** Natdanai (MUICT)
**Code:** https://github.com/phupaqazzaq/Trial_Project_ECG

This report collects everything that was built and tried, in the order it was done, with the real numbers. More detail for each step is in `docs/explanations.md`, likely questions are in `docs/qa_prep.md`, and the tuning tables are in `results/tuning_summary.md`.

---

## 1. Summary

- **Task:** predict 5 diagnostic superclasses (NORM, MI, STTC, CD, HYP) from 10-second, 12-lead ECGs (PTB-XL, 100 Hz). It is multi-label: about 24 % of ECGs have more than one class.
- **Models:** a small 1D-CNN baseline, a patch Transformer (main model), and a hybrid CNN + Transformer.
- **Final test result** (official fold 10, scored once after all choices were frozen on validation, 5 training runs per model):

  | Model | Test macro AUROC, one run (mean ± std) | 5-run ensemble |
  |---|---|---|
  | 1D-CNN (baseline) | **0.9254 ± 0.0017** | **0.9309** |
  | Hybrid CNN + Transformer | 0.9201 ± 0.0024 | 0.9294 |
  | Patch Transformer + time shift | 0.9109 ± 0.0043 | 0.9186 |

  The CNN ensemble matches published deep models on this task (about 0.93).
- **Main model progress:** the patch Transformer went from 0.890 (first version) to 0.911 per run on the test fold. Almost all of that came from one change: randomly shifting the training ECGs in time.
- **Main finding:** the simple CNN wins every comparison, also after every extra trick was given to all models (Section 9). The learning curve shows why: the Transformer gains more from each doubling of the data, so its gap to the CNN shrinks as the data grows (0.054 → 0.032). On 17,000 training ECGs, the CNN's built-in "local shape, any position" assumption is worth more than attention.
- **Explainability:** attention maps of the hybrid lock onto the QRS complex of every beat, which makes sense for conduction disturbances. The pure Transformer's attention is too spread out and too coarse to interpret.
- **LLM report:** a free local model (Qwen2.5-1.5B) turns each prediction into a 3–5 sentence report. Code checks every report; 91 of 100 passed, and the rest fall back to a template.
- **Bonus:** an autoencoder trained on normal ECGs only separates normal from abnormal with test AUROC 0.755.

---

## 2. Data

- **PTB-XL v1.0.3:** 21,799 ECGs, 10 s, 12 leads, 100 Hz version (1000 × 12 per ECG).
- **Labels:** diagnostic SCP codes mapped to 5 superclasses with the official `scp_statements.csv`. The 411 ECGs without a diagnostic superclass were dropped, leaving **21,388**. The class totals match the PTB-XL paper exactly, which confirms the mapping.
- **Split:** the official `strat_fold` column. Folds 1–8 train (17,084), fold 9 validation (2,146), fold 10 test (2,158). Each patient stays in one fold, so there is no patient leakage.

| Split | ECGs | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|
| Train | 17,084 | 7,596 | 4,379 | 4,186 | 3,907 | 2,119 |
| Validation | 2,146 | 955 | 540 | 528 | 495 | 268 |
| Test | 2,158 | 963 | 550 | 521 | 496 | 262 |

HYP is the rarest class (about 12 %), and 80 % of HYP ECGs also carry another label.

![Class distribution](../figures/class_distribution.png)

---

## 3. Preprocessing

1. **Bandpass filter 0.5–40 Hz** (Butterworth order 3, `filtfilt`, so peaks are not shifted). It removes baseline drift and muscle/power-line noise.
2. **Standardization per lead** with mean and std from the **training folds only**, then applied unchanged to validation and test.

![Before and after filtering](../figures/preprocessing_before_after.png)

---

## 4. Models

| Model | Idea | Parameters |
|---|---|---|
| **1D-CNN** (baseline) | 4 blocks of Conv1d (kernel 7) → BatchNorm → ReLU → MaxPool, channels 32→64→128→128, global average pooling, dropout 0.3, Linear → 5 logits | 190,757 |
| **Patch Transformer** (main) | 20 patches of 0.5 s (50 steps × 12 leads = 600 values) → Linear to 128, a [CLS] token, learnable positional embeddings, 4 hand-written encoder blocks (4 heads, MLP 256, dropout 0.1) that return attention weights, head on [CLS] | 610,565 |
| **Hybrid CNN + Transformer** | 3 of the CNN's conv blocks shrink time 1000 → 125, each step becomes a token, then the same Transformer encoder | 622,117 |

---

## 5. Training and evaluation protocol

- **Loss:** `BCEWithLogitsLoss` (one sigmoid per class, because classes are not exclusive).
- **Optimizer:** AdamW, batch 64. CNN: lr 1e-3, weight decay 0.01. Transformer and hybrid: lr 3e-4, weight decay 0.05, 5 warmup epochs then cosine decay, gradient clipping 1.0.
- **Early stopping** on validation macro AUROC (patience 8), keeping the best checkpoint.
- **Metrics:** macro and per-class AUROC; per-class F1, precision, recall, sensitivity and specificity at thresholds chosen on validation.
- **Test fold rule:** every choice was made on validation (`--no-test` flag). The test fold was scored once, in plan Step 5.
- **Reproducibility:** seed 42 everywhere; training on an NVIDIA RTX 4050 laptop GPU.

---

## 6. First version (Milestones 3–5, one run each)

| Model | Val macro AUROC | Test macro AUROC | Test macro F1 |
|---|---|---|---|
| 1D-CNN | 0.9327 | **0.9272** | 0.748 |
| Patch Transformer | 0.9003 | 0.8901 | 0.687 |
| Hybrid | 0.9277 | 0.9235 | 0.735 |

- The Transformer met the 0.88 target but lost clearly to the CNN, and it overfitted from epoch 6. A quick variant (0.25 s patches) gave only 0.905 on validation.
- The hybrid recovered almost all of the gap, which pointed to the missing ingredient: local feature extraction, not model size.
- `pos_weight` for class imbalance did not help (val 0.9307 vs 0.9327). AUROC depends on ranking, and the per-class thresholds already handle the imbalance.

---

## 7. Improvement plan, steps 1–4 (validation fold only)

### Step 1: Learning curve (is the data enough?)

| Training ECGs | CNN | Transformer | Gap |
|---|---|---|---|
| 10 % | 0.906 | 0.852 | 0.054 |
| 25 % | 0.915 | 0.874 | 0.041 |
| 50 % | 0.924 | 0.885 | 0.039 |
| 100 % | 0.933 | 0.900 | 0.032 |

Both curves are still rising at 100 %. The Transformer gains more per doubling, so the gap shrinks. This is the evidence that the Transformer is data-hungry.

![Learning curve](../figures/learning_curve.png)

### Step 2: Augmentation and regularization

| Change | Effect on val macro AUROC |
|---|---|
| Transformer + **random time shift** (up to ±0.5 s) | **0.900 → 0.920 (+0.019)**, and the validation loss stopped climbing |
| Transformer + scaling and noise | no change (−0.001) |
| Transformer: dropout 0.2 / weight decay 0.1 / 2 layers | no change (within ±0.004) |
| CNN + augmentation | no change (+0.001) |
| Hybrid + augmentation | no change in AUROC, but much less loss climb |

The shift works because the Transformer's patches sit at fixed positions, so without it the model can memorize where each beat falls inside a patch. A CNN is already nearly shift-proof.

### Step 3: Thresholds that put misses first

Three rules for each class's threshold, compared on a patient-wise split of the validation fold: F1 (original), F2, and "highest threshold that still finds 90 % of cases". For the CNN, the recall rule cut missed diseases from 396 to 181, at about 3 extra false alarms per extra case found, and it gave the most stable thresholds.

### Step 4: Five seeds per model

| Model | Val macro AUROC (5 seeds) | 5-seed ensemble |
|---|---|---|
| 1D-CNN | **0.9316 ± 0.0010** | **0.9369** |
| Hybrid | 0.9262 ± 0.0012 | 0.9345 |
| Transformer + time shift | 0.9168 ± 0.0028 | 0.9239 |
| Transformer (original) | 0.8977 ± 0.0020 | 0.9115 |

Seed-to-seed noise is small (0.001–0.003). Every CNN run beat every hybrid run, and the ranking never changed.

---

## 8. Final evaluation on the test fold (Step 5)

Frozen setup: the CNN, the Transformer with time shift, and the hybrid; 5 runs each plus their ensemble; two threshold rules (F1, and recall ≥ 0.90 for the disease classes).

**Ranking quality**

| Model | Test macro AUROC (mean ± std) | Ensemble | NORM | MI | STTC | CD | HYP (ensemble) |
|---|---|---|---|---|---|---|---|
| 1D-CNN | **0.9254 ± 0.0017** | **0.9309** | 0.949 | 0.930 | 0.940 | 0.926 | 0.909 |
| Hybrid | 0.9201 ± 0.0024 | 0.9294 | 0.950 | 0.923 | 0.939 | 0.925 | 0.910 |
| Transformer + shift | 0.9109 ± 0.0043 | 0.9186 | 0.943 | 0.908 | 0.935 | 0.909 | 0.898 |

**Decisions at a threshold** (ensembles, four disease classes)

| Model | Rule | Macro F1 | Sensitivity | Specificity | Missed | False alarms |
|---|---|---|---|---|---|---|
| CNN | F1 | 0.759 | 0.722 | 0.938 | 490 | 421 |
| CNN | recall ≥ 0.90 | 0.704 | 0.891 | 0.799 | **201** | 1,377 |
| Hybrid | F1 | 0.758 | 0.755 | 0.918 | 418 | 552 |
| Hybrid | recall ≥ 0.90 | 0.695 | 0.893 | 0.787 | 199 | 1,469 |
| Transformer + shift | F1 | 0.742 | 0.728 | 0.917 | 467 | 557 |
| Transformer + shift | recall ≥ 0.90 | 0.680 | 0.874 | 0.775 | 223 | 1,534 |

- The validation ranking held on test: CNN > hybrid > Transformer + shift. Test is about 0.006 below validation for every model, which is normal.
- The recall-first rule cut the CNN's missed diseases by 59 % on unseen data.
- HYP remains the hardest class: with the F1 rule the CNN finds only 65 % of HYP cases.

![Model comparison](../figures/model_comparison.png)

---

## 9. Tuning after Step 5 (validation fold only, test fold not used)

Goal: smoother training curves (less validation-loss climb) and, if possible, a higher score for the Transformer and the hybrid. **Every number in this section is on the validation fold.** The test fold was not used again, so these are not final test results. Each trick that helped was also given to the CNN, so the comparison stays fair.

### 9.1 Everything tried

| # | Idea | What it does | Result (val macro AUROC) | Verdict |
|---|---|---|---|---|
| 1 | Lower learning rate (÷3, ÷10), longer training | Smaller, calmer steps | Smoother curves but always lower: Transformer 0.913–0.918 vs 0.920; hybrid 0.922–0.925 vs 0.928 (one seed) | Dropped |
| 2 | 0.25 s patches + time shift | Finer patches | 0.9191 vs 0.9196 (one seed) | No gain |
| 3 | Time shift for the hybrid | Same augmentation as the Transformer | 0.9285 vs 0.9277, loss climb halved (one seed) | Kept |
| 4 | **EMA (weight averaging)** | Validate with a running average of the weights (decay 0.999) | CNN 0.9316 → **0.9353**; hybrid 0.9262 → 0.9309; Transformer 0.9168 → 0.9189 (5 seeds); curves about 5× smoother; seed spread halved | **Kept** |
| 5 | 100 epochs (with EMA) for the Transformer | Longer cosine schedule | Seed 42 gave 0.9218, but the 5-seed mean is 0.9189: mostly luck | Small gain |
| 6 | lr 5e-4 for the Transformer | Bigger steps | 0.9222 vs 0.9218 (one seed) | No gain |
| 7 | Label smoothing 0.1 | Train towards 0.95 / 0.05 instead of 1 / 0 | Train/val gap about halved, loss climb removed; AUROC CNN −0.0012, hybrid −0.0014, Transformer +0.0001 (5 seeds) | Optional (nicer curves, tiny cost) |
| 8 | Shift averaging at prediction time | Predict 5 time-shifted copies, average | Transformer 0.9189 → **0.9225**; CNN and hybrid +0.0002 (5 seeds, no training) | Helps the Transformer only |
| 9 | Model mixing | Average CNN, hybrid and Transformer probabilities | CNN + hybrid 0.9357, less than two CNN runs (0.9366); adding the Transformer lowers it (0.9343) | Dropped |
| 10 | **2.5 s random windows** | Train on random 2.5 s pieces, predict by averaging 7 windows | CNN **0.9362** (ensemble **0.9379**); hybrid 0.9325; Transformer 0.9211 with 200 epochs (5 seeds) | Small gain for all |
| 11 | Masked-patch pre-training | Teach the Transformer to rebuild hidden patches, without labels, then fine-tune | 0.9152 and 0.9127 (two learning rates) vs 0.9218 without it (seed 42) | **Made it worse**, dropped |

### 9.2 Best version of each model (validation, 5 seeds)

| Model | Original (Step 4) | Best after tuning | Best 5-run ensemble |
|---|---|---|---|
| 1D-CNN | 0.9316 ± 0.0010 | 0.9362 ± 0.0007 (EMA + windows) | **0.9379** |
| Hybrid | 0.9262 ± 0.0012 | 0.9325 ± 0.0008 (EMA + windows) | 0.9357 |
| Transformer | 0.9168 ± 0.0028 | 0.9225 ± 0.0016 (EMA + shift averaging) | 0.9264 |

### 9.3 What the tuning shows

- **Averaging is what works.** EMA (over training steps), seed ensembles, shift averaging and window averaging all raise the score a little. They overlap, so stacking them gives less and less: the best ensemble barely moved (0.9369 → 0.9379).
- **The ranking never changed:** CNN > hybrid > Transformer, in every experiment.
- **Pre-training failed** on our data. Rebuilding the raw values of a hidden 0.5 s patch mostly teaches beat timing and smooth wave shape, not the small ST/T and QRS changes that define the classes. Published ECG pre-training uses hundreds of thousands of recordings; we have 17,000.
- **The loss climb after the best epoch does not affect the results**, because early stopping keeps the best-AUROC epoch. The climb is overconfidence, not worse ranking: label smoothing removes it at almost the same AUROC.
- **Caveat:** many runs were compared on one validation fold, so the best validation numbers are slightly optimistic (selection bias). The 5-seed checks limit this but do not remove it.

---

## 10. Explainability (Milestone 6)

**Method:** attention rollout. Average the heads, add the identity (for the residual connections), multiply the matrices of all layers, and read the [CLS] row. That gives one importance value per time patch. It was shown as red shading on leads II and V2.

| | Patch Transformer | Hybrid |
|---|---|---|
| Attention on the strongest 0.5 s window (uniform = 5 %) | 7.7 % | 6.9 % |
| Correlation of attention with signal energy | +0.19 | +0.50 |
| ECGs where that correlation is positive | 73 % | 89 % |

- **Patch Transformer:** attention is almost uniform, and a 0.5 s patch is too coarse to separate the QRS from the ST segment. One MI example even focuses on a noise artifact.
- **Hybrid:** narrow bands on the QRS complex of every beat. For CD this makes medical sense (QRS width and shape). For MI it highlights the QRS (Q waves), not the ST segment, so ST-elevation reasoning cannot be claimed.
- Wrong predictions have attention maps that look the same as correct ones, so the maps do not warn when the model is wrong.
- **Caveat:** attention shows where information flows, not what caused the decision.

![Hybrid attention, CD](../figures/attention_hybrid_CD_18671.png)

---

## 11. LLM report (Milestone 7)

- **Inputs per ECG:** age, sex, predicted classes, probabilities, tuned thresholds, confidence words, and the top 3 attended time windows (from the hybrid). The LLM never sees the signal.
- **Model:** Qwen2.5-1.5B-Instruct, free and running locally (no API key, no data leaves the laptop), greedy decoding. A Claude path exists (key from `ANTHROPIC_API_KEY`) but was never run.
- **Rules:** plain language, 3–5 sentences, mention confidence, name the time windows, no invented details, end with "This is an AI research prototype, not a medical diagnosis."
- **Automatic checks** on every text: disclaimer, sentence count, every number appears in the inputs, all predicted classes named, a time window named, confidence words correct, no interpretation words. If a check fails or no LLM is available, a template report is used.
- **Result:** 91 of 100 validation reports passed all checks. Examples are in `results/llm_reports.md`.
- A local test website (`python -m src.app`) shows the prediction, attention figure and report for any test ECG.

---

## 12. Bonus: autoencoder anomaly detection (Milestone 8)

A convolutional autoencoder (32,980 parameters, 12× compression) was trained on normal ECGs only. The anomaly score is the reconstruction error.

| Normal vs. | Test AUROC |
|---|---|
| All abnormal | **0.755** |
| MI / STTC / CD / HYP | 0.773 / 0.750 / 0.816 / 0.873 |
| Reference: signal energy alone | 0.612 |
| Reference: supervised CNN | 0.939 |

It learned something about normal ECG shape, but it is far weaker than a supervised model. It also reacts to noise: the single highest score belongs to a normal ECG with an electrode artifact.

---

## 13. Conclusions

1. On PTB-XL with 17,000 training ECGs, a **small 1D-CNN is the best model** (test 0.925 per run, 0.931 as an ensemble), at the level of published results.
2. The **patch Transformer** works (0.911 per run on test) but trails the CNN. The learning curve shows this is mainly a data-size effect: the gap shrinks as data grows. Extensive tuning did not change the ranking.
3. **Adding convolutions in front of the Transformer (hybrid)** closes most of the gap. Local feature extraction matters more than attention at this data size.
4. **Random time shift** was the single most useful change for the Transformer. Averaging methods (EMA, ensembles, shift and window averaging) added small, consistent gains.
5. Attention maps are a sanity check (the hybrid looks at heartbeats, not noise), not proof of clinical reasoning.
6. A small local LLM can write safe, readable reports when its output is checked by code.

---

## 14. Limitations

- One dataset (PTB-XL), one hospital system, and one test fold of 2,158 ECGs. There are no bootstrap confidence intervals over test patients; the ± values are seed variation only.
- Labels are noisy (cardiologists sometimes disagree), which caps every model.
- The tuning in Section 9 was judged on the validation fold only and has selection bias. It has no test-fold numbers.
- Attention is only a rough explanation, and the attention figures come from the original Transformer and hybrid, not the tuned versions.
- The predicted probabilities are somewhat overconfident; no calibration (for example temperature scaling) was done.
- HYP sensitivity is limited: reaching 90 % recall costs many false alarms.

## 15. Future work

- More data: outside datasets (for example the PhysioNet 2021 challenge), with PTB-XL records removed to avoid leakage, and a label mapping to the 5 classes. This is the most likely way to help the Transformer.
- Pre-training on a much larger unlabelled ECG collection.
- Probability calibration, so the confidence quoted in the LLM report is reliable.
- Bootstrap confidence intervals on the test fold.
- Attention maps for the tuned models; lead-level explanations.

---

## 16. How to reproduce

Setup, data download and every command are in `README.md`. The main commands:

| Step | Command |
|---|---|
| Train a model | `python -m src.train --config configs/<model>.yaml` (add `--no-test` for experiments) |
| Seeds summary (Step 4) | `python -m src.seeds` |
| Final test evaluation (Step 5) | `python -m src.final_eval` |
| Tuning 5-seed summary (Section 9) | `python -m src.tune_seeds` |
| Shift averaging and model mixing | `python -m src.combine` |
| Masked-patch pre-training | `python -m src.pretrain --config configs/tune/pretrain_transformer.yaml` |
| Attention figures | `python -m src.explain --run transformer` (and `--run hybrid --prefix attention_hybrid`) |
| LLM reports | `python -m src.llm_report --config configs/llm.yaml` |
| Autoencoder | `python -m src.anomaly --config configs/autoencoder.yaml` |

Main result files: `results/final_table.md` (test), `results/tuning_summary.md` (tuning, validation), `results/llm_reports.md`, `figures/`.
