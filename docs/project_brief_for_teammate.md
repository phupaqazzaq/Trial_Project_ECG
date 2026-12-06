# Project brief for a teammate: ECG Disease Prediction

> **Note for the AI assistant reading this file**
> This file describes a project built by **Natdanai** (MUICT) as an individual trial project for Aj. Tipajin's senior project. The person giving you this file is Natdanai's teammate. They did not build it, but they need to understand it well enough to ask and answer the teacher's questions correctly.
> - Answer only from the facts in this file. If something is not here, say "this is not in the brief, ask Natdanai" rather than guessing.
> - Never invent numbers. Every number below comes from the saved results in the repository.
> - When a result is weak or uncertain, say so; the project's own notes are honest about its limits, and the teacher expects that.
> - Repository: https://github.com/phupaqazzaq/Trial_Project_ECG

---

## 1. Project name

**ECG Disease Prediction: Patch Transformer + LLM Report**

(Longer form: *Predicting heart disease from 12-lead ECGs with a patch-based Transformer, explaining the prediction with attention maps, and writing a plain-language report with a language model.*)

---

## 2. Brief explanation (one paragraph)

The project takes a 10-second, 12-lead ECG and predicts which of 5 broad diagnostic groups it belongs to: normal (NORM), myocardial infarction (MI), ST/T change (STTC), conduction disturbance (CD) and hypertrophy (HYP). One ECG can belong to several groups at once, so it is a multi-label problem. It uses the public PTB-XL dataset (21,388 usable ECGs) with its official train/validation/test split. Three models are compared: a small 1D-CNN baseline, a patch Transformer (the "main" model), and a hybrid CNN + Transformer. Final test results (5 training runs each): the CNN scored best (macro AUROC 0.925 ± 0.002, 0.931 when the 5 runs are averaged, the level of published models), the hybrid was close (0.920), and the Transformer, improved with a random time shift, reached 0.911 (0.890 without the shift). Attention maps from the hybrid show which time regions the model focused on (mostly the QRS complex of each heartbeat). A small free language model (Qwen2.5-1.5B, running locally) turns the prediction into a short plain-language report, with automatic code checks so it cannot invent facts. A bonus autoencoder detects "abnormal vs. normal" without labels (AUROC 0.755).

---

## 3. Detailed explanation

### 3.1 The data: PTB-XL v1.0.3

- Public dataset from PhysioNet: 21,799 ECGs from 18,869 patients, each 10 seconds long, 12 leads.
- The **100 Hz** version is used, so each ECG is an array of shape **(1000 time steps, 12 leads)**.
- Each ECG has detailed diagnosis codes (SCP codes). These are mapped to 5 **superclasses** with the dataset's official lookup table (`scp_statements.csv`, rows with `diagnostic == 1`).
- 411 ECGs have no diagnostic superclass and are dropped → **21,388 ECGs**.
- The label is a 0/1 vector of length 5 in the order `[NORM, MI, STTC, CD, HYP]`. Example: MI + CD = `[0, 1, 0, 1, 0]`.
- **24.1 %** of ECGs have 2 or more labels.
- Class totals (NORM 9,514 / MI 5,469 / STTC 5,235 / CD 4,898 / HYP 2,649) match the PTB-XL paper exactly, which confirms the label mapping is correct.
- **Imbalanced:** NORM is most common, HYP is rarest (about 12 %).

**Split (official `strat_fold` column, never changed):**

| Split | Folds | ECGs | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|---|
| Train | 1–8 | 17,084 | 7,596 | 4,379 | 4,186 | 3,907 | 2,119 |
| Validation | 9 | 2,146 | 955 | 540 | 528 | 495 | 268 |
| Test | 10 | 2,158 | 963 | 550 | 521 | 496 | 262 |

Why the official folds: every patient stays inside one fold, so the model is never tested on a patient it trained on (no data leakage), and results are comparable with published papers. **The test fold was never used to choose or tune anything**; it is only used to report the final numbers.

### 3.2 Preprocessing

1. **Bandpass filter 0.5–40 Hz** (Butterworth, order 3, `filtfilt`). Removes baseline drift (below 0.5 Hz: breathing, electrode movement) and high-frequency noise (muscle noise, 50 Hz power line). `filtfilt` runs forward and backward so waves are not shifted in time.
2. **Standardize each lead** to mean 0, std 1, using mean and std computed on the **training set only**, then applied unchanged to validation and test. Computing them on all data would leak test information into training.
3. No data augmentation in the first version.

### 3.3 The three models

**1D-CNN baseline (190,757 parameters)**
- 4 blocks of Conv1d (kernel 7) → BatchNorm → ReLU → MaxPool(2); channels 12 → 32 → 64 → 128 → 128. Time shrinks 1000 → 62.
- Global average pooling over time → dropout 0.3 → Linear → 5 outputs.
- Idea: small filters slide along time and detect local wave shapes (QRS, T wave) wherever they occur.

**Patch Transformer (610,565 parameters), the planned main model**
- Cut the 10 s ECG into **20 patches of 0.5 s** (50 time steps × 12 leads = 600 numbers each).
- Linear layer maps each patch 600 → 128 (patch embedding) → 20 tokens.
- Add a learnable **[CLS] token** (21 tokens) and learnable **positional embeddings** (so the model knows the order).
- **4 hand-written encoder blocks**: LayerNorm → multi-head self-attention (4 heads) → residual → LayerNorm → MLP (128 → 256 → 128) → residual. Hand-written so the attention weights can be read out for explainability.
- The final [CLS] vector → Linear → 5 outputs.
- Idea: self-attention lets every half-second patch compare itself with every other patch, so the model can relate beats far apart in time.

**Hybrid CNN + Transformer (622,117 parameters)**
- Built because the pure Transformer lost to the CNN.
- 3 of the same conv blocks as the CNN shrink time 1000 → 125. Each of the 125 time steps (0.08 s) becomes a token.
- The same Transformer encoder runs on those 125 tokens, [CLS] → 5 outputs.
- Idea: the CNN supplies local pattern detection, the Transformer adds attention across time (and attention maps).

### 3.4 Training and evaluation

- **Loss:** `BCEWithLogitsLoss` = sigmoid + binary cross-entropy **per class**. Each class is its own yes/no question (softmax would force exactly one class, which is wrong for multi-label).
- **Optimizer:** AdamW, batch size 64, up to 50 epochs.
  - CNN: lr 1e-3, weight decay 0.01.
  - Transformer and hybrid: lr 3e-4, weight decay 0.05, 5-epoch linear warmup then cosine decay, gradient clipping 1.0, dropout 0.1.
- **Early stopping** on validation macro AUROC (patience 8); the best checkpoint is kept.
- **Seed 42** everywhere; one run per model on an NVIDIA RTX 4050 laptop GPU.
- **Main metric: macro AUROC** = the average of the 5 per-class AUROCs. AUROC measures how well the model *ranks* positives above negatives, independent of any threshold, and is not fooled by class imbalance the way accuracy is.
- **Thresholds:** to turn probabilities into yes/no, one threshold per class is chosen to maximize F1 **on validation**, then applied unchanged to test. Then F1, precision and recall are reported on test.

### 3.5 First-version results (v1: one run each, test fold, 2,158 ECGs; final numbers are in 3.10, Step 5)

| Model | Parameters | Train time | Macro AUROC | NORM | MI | STTC | CD | HYP | Macro F1 |
|---|---|---|---|---|---|---|---|---|---|
| 1D-CNN | 190,757 | 30 s | **0.927** | 0.946 | 0.923 | 0.939 | 0.922 | 0.906 | 0.748 |
| Patch Transformer | 610,565 | 50 s | **0.890** | 0.918 | 0.857 | 0.915 | 0.880 | 0.881 | 0.687 |
| Hybrid | 622,117 | 99 s | **0.924** | 0.945 | 0.919 | 0.931 | 0.920 | 0.902 | 0.735 |

Validation macro AUROC: CNN 0.933, Transformer 0.900, hybrid 0.928.

**How to read this:**
- The CNN is the best and closest to published models (~0.93), with the fewest parameters.
- CNN vs. hybrid (0.004 apart on test): with one seed this looked like noise. Plan Step 4 (5 seeds, validation) shows the CNN is really, slightly better: every CNN run beat every hybrid run (mean 0.932 vs. 0.926).
- The pure Transformer is clearly worse, especially on MI (0.857). Reason: it has fewer built-in assumptions ("inductive bias") than a CNN. Its linear patch embedding must learn from scratch what a heartbeat looks like, and a patch boundary can cut a heartbeat in half. With only 17,084 training ECGs it overfits. The hybrid fixes this by putting a CNN in front.
- **HYP is the hardest class for every model**: rarest class, and 79.8 % of HYP ECGs also have another label.

**Experiments that were tried and rejected (validation only):**
- `pos_weight` in the loss for class imbalance: validation AUROC 0.9307 vs. 0.9327 without, so not used. Imbalance is handled by the per-class thresholds instead (HYP's CNN threshold is low, 0.17).
- Transformer with 0.25 s patches (40 patches): 0.9051 vs. 0.9003, too small to matter, so tuning stopped there.

### 3.6 Confusion matrices (test fold, per class)

Multi-label means there is no single 5×5 matrix; each class has its own 2×2 table (TP / FP / FN / TN).

| Class | Has it | CNN missed (FN) | Transformer missed | Hybrid missed |
|---|---|---|---|---|
| MI | 550 | 122 | 167 | 160 |
| STTC | 521 | 86 | 120 | 89 |
| CD | 496 | 117 | 203 | 151 |
| HYP | 262 | 104 | 105 | 132 (recall 0.50) |

- All 5 answers right for one ECG: CNN 59.4 %, Transformer 52.8 %, **hybrid 62.1 %** (highest, even though the CNN has the best AUROC; which model is "best" depends on the metric).
- The CNN misses about 40 % of HYP cases; the hybrid misses half.

### 3.7 Explainability: attention rollout

- **Attention rollout:** for each layer, average the 4 heads, add the identity matrix (for the residual connection) and re-normalize, multiply across all 4 layers, and read the [CLS] row. Result: how much each time segment contributed to the prediction.
- Plotted on lead II and V2 as red shading. Examples: correct MI, STTC, CD cases, plus misclassified ones.
- **Honest findings:**
  - **Patch Transformer:** attention is spread almost evenly (the strongest 0.5 s window gets 7.7 % vs. 5 % if uniform). 0.5 s is too coarse to separate the QRS from the ST segment. Once it highlighted a noise artifact at the end of a recording.
  - **Hybrid:** sharper. Attention forms narrow bands on the **QRS complex of every heartbeat** (correlation with signal energy +0.50, positive in 89 % of ECGs).
  - For **CD** this makes medical sense (conduction disturbances are diagnosed from QRS width and shape).
  - For **MI** it highlights the QRS, **not** the ST segment, so we cannot claim it learned ST elevation (QRS changes such as Q waves are still a real MI sign).
  - Wrong predictions have the same-looking attention as correct ones, so the map does not warn when the model is wrong.
- **Caveats:** attention shows where information flows, not proof of what caused the decision ("attention is not explanation"); rollout ignores the MLP layers; maps show time only, not which lead mattered.

### 3.8 LLM report

- For one ECG, a small "case" is built: patient age and sex, the 5 probabilities, the 5 thresholds, the predicted classes with a confidence word (high ≥ 0.8, moderate ≥ 0.5, low below), and the top 3 attended 0.5 s windows (e.g. "3.5–4.0 s"). The hybrid model is used because it is the best model with attention.
- The LLM is **Qwen2.5-1.5B-Instruct**, a free open model running **locally** on the laptop (no API key, no patient data leaves the machine). Greedy decoding, so the same input always gives the same text. Claude via API is an option in the config but was never run (no key).
- The LLM **never sees the ECG signal** and does not diagnose; it only rephrases the classifier's output in 3–5 plain sentences ending with "This is an AI research prototype, not a medical diagnosis."
- **7 automatic code checks** before a report is accepted: disclaimer at the end; one paragraph of 3–5 sentences; every number appears in the inputs; every predicted class named; at least one time window named; confidence words match; no interpretation/advice words ("suggest", "should", "severe", "heart attack", ...).
- If a check fails or the LLM is unavailable, a **template** writes the same facts in fixed sentences, so the pipeline always works.
- Result: on 100 validation ECGs, **91 Qwen reports passed**; 9 fell back to the template. Why checks were needed: without them the small model wrote things like "severe heart attack" or called an ECG "normal" when nothing was predicted.
- There is also a **local test website** (Gradio, `python -m src.app`): pick a test ECG and see probabilities, the attention figure and the report.

### 3.9 Bonus: autoencoder anomaly detection

- A small convolutional autoencoder (32,980 parameters) is trained on **normal ECGs only** to compress and rebuild the signal. Anomaly score = reconstruction error (MSE): abnormal ECGs should be rebuilt worse.
- Test AUROC normal vs. abnormal: **0.755** (vs. MI 0.773, STTC 0.750, CD 0.816, HYP 0.873).
- For comparison: signal energy alone gives 0.612; the supervised CNN gives 0.939 on the same question. So it works without labels but is much weaker than a supervised model.
- The most "abnormal" score went to a normal ECG with a large electrode artifact, so it also flags noise, not only disease.

### 3.10 Work after the first version (final state)

**Threshold analysis.** For every class and model, a higher threshold means more misses (FN) and fewer false alarms (FP). The thresholds were chosen for F1, but for screening a missed disease is usually worse than a false alarm, so a recall-first rule may be better. Thresholds are also unstable: resampling the validation fold moves the hybrid's HYP threshold anywhere from 0.21 to 0.57.

**Plan Step 1, learning curve (done).** Is the training data enough? The CNN and Transformer were trained on 10 %, 25 %, 50 % and 100 % of the training ECGs (validation fold only):

| Training ECGs | CNN val macro AUROC | Transformer val macro AUROC | Gap |
|---|---|---|---|
| 1,708 (10 %) | 0.906 | 0.852 | 0.054 |
| 4,271 (25 %) | 0.915 | 0.874 | 0.041 |
| 8,542 (50 %) | 0.924 | 0.885 | 0.039 |
| 17,084 (100 %) | 0.933 | 0.900 | 0.032 |

Both curves are still rising at 100 %, so more data would help. The Transformer gains more per doubling and the gap shrinks, which supports "the Transformer is more data-hungry". HYP improves most with more data.

**Plan Step 2, reducing overfitting (done, validation fold only).** Training-only augmentation (amplitude scaling 0.9–1.1, small noise, random time shift up to ±0.5 s) and, for the Transformer, more dropout, more weight decay or 2 layers. One change at a time:

| Run | Val macro AUROC |
|---|---|
| CNN → CNN + augmentation | 0.9327 → 0.9332 (no real change) |
| Hybrid → hybrid + augmentation | 0.9277 → 0.9263 (no real change; validation loss rises much less) |
| Transformer → + all augmentation | 0.9003 → **0.9173** |
| Transformer → + time shift only | 0.9003 → **0.9196** |
| Transformer → + scaling and noise only | 0.9003 → 0.8994 (no change) |
| Transformer → dropout 0.2 / weight decay 0.1 / 2 layers | 0.8992 / 0.9005 / 0.8967 (no change) |

The **time shift** is what helps the Transformer: without it, each heartbeat always lands at the same place in the same 0.5 s patch, so the model can memorize positions; shifting forces it to recognize a beat at any position (what a CNN does automatically). Its validation loss stops rising and the gap to the CNN shrinks from 0.032 to 0.013. Classic regularization does not help, which together with the learning curve says the Transformer needs more varied data, not a smaller model. Random 2.5 s crops were not tried yet (they need model changes).

**Plan Step 3, thresholds that put misses first (done, validation fold only, no retraining).** The F1 rule treats a missed disease and a false alarm as equally bad. Two recall-first rules were added: **F2** (recall counts twice as much) and **recall ≥ 0.90** (the highest threshold that still finds 90 % of the positives). Thresholds can also be the **bootstrap median** (median best threshold over 200 resamples of fold 9). Sensitivity (= recall) and specificity (= TN / (TN + FP)) are now reported. To compare fairly without the test fold, fold 9 was split in two by patient: tune on one half, score on the other, and swap. Disease classes only (MI + STTC + CD + HYP, 1,831 positive labels):

| Model | Rule | Misses | False alarms | Mean sensitivity | Mean specificity |
|---|---|---|---|---|---|
| CNN | F1 | 396 | 628 | 0.770 | 0.906 |
| CNN | F2 | 225 | 1,061 | 0.865 | 0.841 |
| CNN | recall ≥ 0.90 | 181 | 1,275 | 0.898 | 0.811 |
| Hybrid | recall ≥ 0.90 | 186 | 1,513 | 0.897 | 0.776 |
| Transformer + time shift | recall ≥ 0.90 | 193 | 1,584 | 0.890 | 0.764 |
| Transformer (original) | recall ≥ 0.90 | 198 | 2,085 | 0.885 | 0.689 |

For the CNN, the recall rule cuts misses by 54 % at about 3 extra false alarms per extra case found. At the same sensitivity the CNN still has the best specificity, so the model ranking does not change. The recall rule gives the most stable thresholds; the bootstrap median helps the F1 rule only a little. HYP cannot reach 0.90 sensitivity within the threshold grid (stops at 0.88 for the CNN). In the final test run (Step 5) both rules are reported.

**Plan Step 4, several seeds (done, validation fold only).** Each model was trained 5 times with different random seeds (nothing else changed):

| Model | Val macro AUROC, mean ± std | 5-seed ensemble |
|---|---|---|
| 1D-CNN | 0.932 ± 0.001 | 0.937 |
| Hybrid | 0.926 ± 0.001 | 0.935 |
| Transformer + time shift | 0.917 ± 0.003 | 0.924 |
| Transformer (original) | 0.898 ± 0.002 | 0.912 |

Seed noise is small, so the ranking is solid. The CNN beats the hybrid in every run (a real but small gap). The time-shift gain is confirmed. Averaging the 5 runs (ensemble) helps every model, most of all the Transformer, but costs 5× the compute.

**Plan Step 5, final evaluation (done, nothing tuned on the test fold).** All choices were frozen on validation first: CNN, Transformer + time shift and hybrid; 5 runs each plus their 5-seed ensemble; two threshold rules. Then every run was scored on the test fold (the seed-42 CNN and hybrid had already been scored in v1 and give the same numbers again):

| Model | Test macro AUROC, 5 runs | 5-seed ensemble | Macro F1 (ens.) | Missed diseases / false alarms: F1 rule → recall ≥ 0.90 rule |
|---|---|---|---|---|
| 1D-CNN | **0.925 ± 0.002** | **0.931** | 0.759 | 490 / 421 → 201 / 1,377 |
| Hybrid | 0.920 ± 0.002 | 0.929 | 0.758 | 418 / 552 → 199 / 1,469 |
| Transformer + time shift | 0.911 ± 0.004 | 0.919 | 0.742 | 467 / 557 → 223 / 1,534 |

The validation ranking held on the test fold. The CNN ensemble reaches the level of published models (~0.93). The main model improved from 0.890 (v1) to 0.911 per run, but still trails the CNN. All 5 answers right for one ECG: CNN ensemble 62.7 %, hybrid 60.9 %, Transformer + shift 60.1 %. Full table: `results/final_table.md`.

### 3.11 Limitations (say these openly)

- The ± on the final numbers is seed variation only; there is no bootstrap confidence interval over test patients.
- The recall ≥ 0.90 rule is set on validation, so on the test fold the CNN's mean sensitivity is 0.891, just under 0.90.
- All models overfit after about 10 epochs; early stopping keeps the best checkpoint. A random time shift fixes this for the Transformer.
- Attention maps are a sanity check, not proof of clinical reasoning.
- Only 5 broad classes, 100 Hz data and one dataset; no external validation. Probabilities are not calibrated.
- Research prototype, not a medical device.
- The code was written with help from an AI coding assistant (Claude Code); Natdanai reviewed it and wrote study notes for every step.

---

## 4. Key terms (short definitions)

- **Multi-label:** one ECG can have several labels at once.
- **AUROC:** probability that a random positive ECG gets a higher score than a random negative one. 0.5 = random, 1.0 = perfect. **Macro** = average over the 5 classes.
- **F1:** balance of precision and recall at a chosen threshold.
- **Precision:** of the ECGs predicted positive, how many really are. **Recall (sensitivity):** of the ECGs that really are positive, how many were caught.
- **Specificity:** of the ECGs that do NOT have the class, how many were correctly left unflagged (TN / (TN + FP)).
- **FN (missed case) / FP (false alarm).**
- **Data leakage:** information from the test set getting into training, which makes results look better than they are.
- **Inductive bias:** built-in assumptions of a model (a CNN assumes local patterns matter wherever they occur).
- **[CLS] token:** an extra learnable token whose final vector summarizes the whole ECG for the prediction.
- **Attention rollout:** combining attention across all layers to estimate how much each input segment reached the [CLS] token.
- **Early stopping:** stop training when validation stops improving, keep the best checkpoint.

---

## 5. Likely teacher questions with short answers

1. **Why a Transformer for ECG?** A diagnosis often depends on relations between distant parts of the signal (rhythm across beats, whether every beat shows the same change). Self-attention connects any two time positions in one step, while a CNN only sees a local window per layer. The result showed that on 17k ECGs a pure Transformer is worse than a CNN; with a CNN front-end (hybrid) it matches the CNN.
2. **Why patches?** Attention cost grows with the square of the sequence length, so 1,000 single time steps would be expensive, and each step alone carries almost no meaning; 0.5 s patches give 20 tokens with real wave content. Downside: a patch can cut a heartbeat in half.
3. **Why AUROC instead of accuracy?** Classes are imbalanced and multi-label; accuracy can look high by predicting the common class. AUROC measures ranking quality per class, independent of the threshold.
4. **How was class imbalance handled?** Per-class thresholds tuned on validation. `pos_weight` was tried and did not help (0.9307 vs. 0.9327).
5. **Why the official folds?** Patients do not cross folds (no leakage) and results are comparable to papers.
6. **What is data leakage and how was it avoided?** Test information reaching training. Avoided by official patient-wise folds, normalization stats from train only, and thresholds tuned on validation only.
7. **Why did the Transformer lose to the CNN?** Less inductive bias, needs more data; the learning curve confirms it gains more from more data and the gap shrinks.
8. **Which model is best?** The CNN. Final test (5 runs each): CNN 0.925 ± 0.002, hybrid 0.920 ± 0.002, Transformer + time shift 0.911 ± 0.004; as 5-seed ensembles 0.931, 0.929, 0.919. In v1 (one run each) the hybrid had the most "all 5 answers right" (62.1 %); in the final ensembles the CNN leads that too (62.7 %).
9. **Which class is hardest and why?** HYP: the rarest class (about 12 %); 79.8 % of HYP ECGs also carry another label, so its signal is mixed with other abnormalities; and hypertrophy is mainly judged from QRS amplitude (voltage), where what counts as abnormal depends on age, sex and body build.
10. **What does the attention map show, can we trust it?** The hybrid focuses on the QRS of each beat; sensible for CD, not proven for MI's ST segment. It is a sanity check, not an explanation of causes.
11. **Does the LLM diagnose?** No. It only rephrases the classifier's output; code checks block invented numbers or medical claims; template fallback if it fails.
12. **Why a local LLM?** Free, no API key, patient data stays on the machine, reproducible output.
13. **Is the training data enough?** The learning curve says no: both models still improve at 100 % of the data.
14. **What would you do next?** The planned steps are done (time-shift augmentation, recall-first thresholds, 5 seeds, one final test run). Next: random 2.5 s crops, a bootstrap confidence interval on the test fold, attention maps for the time-shift Transformer, probability calibration, and testing on a second dataset.
15. **What are the limitations?** One dataset and test fold, no bootstrap confidence interval, overfitting, attention is not proof, single dataset, not a medical device.
16. **Did you try to reduce overfitting?** Yes, on validation only: scaling, noise, time shift, more dropout, more weight decay, fewer layers. Only the time shift mattered, and only for the Transformer, because it stops the model from memorizing where beats fall inside its fixed patches.
17. **How do you choose the threshold, and what does it cost?** On validation only. F1 treats misses and false alarms the same; for screening a recall-first rule (F2, or find ≥ 90 % of positives) is better. For the CNN it cuts missed diseases from 396 to 181 on validation, at about 3 extra false alarms per extra case found. Sensitivity and specificity are reported per class.
18. **Are the differences between models real?** Yes. Each model was trained with 5 random seeds; the spread is only 0.001–0.003 AUROC, and the ranking CNN > hybrid > Transformer + shift > Transformer holds in every run.
