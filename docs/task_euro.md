# Task for Saharut (Euro): LSTM vs. CNN baseline for ECG disease detection

**Goal:** build a model that reads the ECG step by step in time order (an LSTM) to detect 5 heart conditions, compare it fairly with a standard CNN, and show which part of the ECG the model used.

**Question your project answers:** does reading the ECG in time order (LSTM) work better than scanning it for shapes (CNN)?

**Team setup:** Natdanai (Transformer vs. CNN), Kantaphat (ResNet vs. CNN) and you (LSTM vs. CNN) use the same data, the same split, the same CNN baseline and the same scores, so all results can be compared in one table.

---

## Part 1: Data

1. Download only what is needed (about 600 MB) from the fast mirror `https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3/`: the `records100/` folder, `ptbxl_database.csv` and `scp_statements.csv`.
2. Save everything to **Google Drive** (Colab forgets files when it disconnects).
3. Load each ECG at 100 Hz with `wfdb.rdsamp()`: 1,000 time steps × 12 leads.
4. Labels: map to 5 classes (NORM, MI, STTC, CD, HYP) using only codes with `diagnostic == 1`. Drop ECGs with no class. One ECG can have several labels.
5. Split with `strat_fold`: train = folds 1–8, validation = fold 9, test = fold 10.
6. Cache the signals and labels as `.npy` files on Drive so later sessions load in seconds.
7. **Check the counts:** 21,388 ECGs; train 17,084 / val 2,146 / test 2,158. Different numbers mean a bug.

## Part 2: Preprocessing

1. Bandpass filter 0.5–40 Hz (Butterworth, order 3, `filtfilt`). It removes baseline drift and noise.
2. Standardize each lead using mean and std from the **training set only**, then apply them to all three splits.
3. Plot one ECG before and after filtering.

## Part 3: Models

1. **CNN baseline** (the same one as Natdanai and Kantaphat): 4 blocks of Conv1d (kernel 7) → BatchNorm → ReLU → MaxPool(2), channels 32 → 64 → 128 → 128, global average pooling, dropout 0.3, final layer with 5 outputs.
2. **LSTM:** 2 layers, hidden size 128, reading 12 values per time step; average and max over time; dropout 0.3; final layer with 5 outputs.
3. *(Optional extra)* **Bidirectional LSTM** (reads forwards and backwards).

## Part 4: Training (same settings for every model)

- Loss: BCEWithLogitsLoss. Optimizer: AdamW, lr 1e-3, weight decay 0.01. Batch size 64. Seed 42.
- Up to 50 epochs, early stopping on validation macro AUROC (patience 8). Save the best model to Drive.
- LSTM only: clip gradients at 1.0.
- Log every epoch: train loss, val loss, val macro AUROC, time.
- **Sanity check:** the CNN should reach roughly 0.92–0.93 validation macro AUROC (Natdanai's CNN gets 0.933). Far lower means something is wrong.

## Part 5: Evaluation

1. For each class, pick the threshold with the best F1 on **fold 9**.
2. Test **once** on fold 10: macro AUROC, AUROC per class, F1 / precision / recall per class, parameters, training time.
3. Results table: CNN vs. LSTM (vs. bidirectional LSTM if done).

## Part 6: Occlusion maps (which part of the ECG mattered)

1. Split the 10 s ECG into twenty 0.5 s windows.
2. Hide one window at a time (set it to 0, which equals the average after standardization) and measure how much each disease's probability drops.
3. Plot the drop as a coloured overlay on lead II and one chest lead.
4. Do this for 2 correctly predicted test ECGs each for MI, STTC and CD, plus 1–2 wrong predictions.
5. Check: for MI, does it highlight the part right after the big spike (the ST segment)? Say honestly if it doesn't.

## What to hand in

- Colab notebook(s) with code that runs from start to end.
- Results table (CNN vs. LSTM).
- Figures: class counts, before/after filtering, training curves, ROC curves, occlusion maps.
- Short notes explaining each part in your own words, so you can answer Aj.'s questions.

## Rules

- Never tune anything on fold 10. Use it once, at the end.
- Normalization stats come from training data only.
- Never make a random split; always use the official folds.
- Seed 42 everywhere.

## Fallbacks

- LSTM too slow or unstable → use a GRU.
- Out of memory → batch size 32.

---

## Starter prompt (copy into Claude; build one part at a time)

```
I'm an undergraduate ICT student doing an individual ML trial project: detect heart disease from ECG time-series data. Act as my tutor and pair programmer. Work ONE step at a time: explain what the step does and why, give the code for that step only, then wait for me to run it and confirm before moving on. I must be able to explain every step to my professor, so explain in simple terms.

Environment:
- Google Colab, free T4 GPU, Python, PyTorch. Random seed 42 everywhere.
- Mount Google Drive and keep data, cached .npy arrays and model checkpoints there, so nothing is lost when Colab disconnects.

Data:
- PTB-XL v1.0.3. Download only records100/, ptbxl_database.csv and scp_statements.csv (about 600 MB) from the mirror https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3/
- Load the 100 Hz signals (filename_lr column) with wfdb.rdsamp(). Each ECG = 1000 time steps x 12 leads. Cache signals and labels as .npy after the first load.
- Labels: parse scp_codes with ast.literal_eval, map to the 5 diagnostic superclasses [NORM, MI, STTC, CD, HYP] using scp_statements.csv rows where diagnostic == 1. Drop ECGs with no superclass. Multi-label (multi-hot vector of 5).
- Split by strat_fold: train folds 1-8, validation fold 9, test fold 10. Never tune on fold 10.
- Expected counts: 21,388 ECGs; train 17,084 / val 2,146 / test 2,158.

Preprocessing:
- Butterworth bandpass 0.5-40 Hz, order 3, filtfilt, fs = 100.
- Standardize each lead with mean and std from the TRAINING set only.

Models (both trained on the raw ECG signal):
1. CNN baseline: 4 blocks of Conv1d(kernel 7) -> BatchNorm -> ReLU -> MaxPool(2), channels 32->64->128->128, global average pooling, dropout 0.3, Linear -> 5 logits. Input (batch, 12, 1000).
2. LSTM: input (batch, 1000, 12), 2 layers, hidden 128, mean + max pooling over time (concatenated), dropout 0.3, Linear -> 5 logits.
3. Optional: bidirectional LSTM.

Training (same for all models):
- BCEWithLogitsLoss, AdamW lr 1e-3, weight decay 0.01, batch 64, up to 50 epochs, early stopping on validation macro AUROC (patience 8), save best checkpoint to Drive. Gradient clipping 1.0 for the LSTM.
- Log per epoch: train loss, val loss, val macro AUROC, time. Plot training curves.
- Sanity check: the CNN should reach about 0.92-0.93 validation macro AUROC.

Evaluation:
- Per-class threshold that maximizes F1 on fold 9, applied unchanged to fold 10.
- Report on fold 10 (once): macro AUROC, per-class AUROC, per-class F1 / precision / recall, parameter count, training time. Make a results table CNN vs. LSTM and ROC curves.

Explainability (occlusion):
- Split the ECG into 20 windows of 0.5 s. Set one window to 0 at a time, measure the drop in each class's probability, plot as a coloured overlay on lead II and one chest lead.
- Do it for 2 correctly predicted test ECGs each for MI, STTC and CD, plus 1-2 misclassified ones. Check whether MI examples highlight the ST segment (just after the QRS spike).

Start with step 1: mounting Drive and downloading the data. Explain first, then give the code.
```
