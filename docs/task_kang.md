# Task for Kantaphat (Kang): ResNet vs. CNN baseline for ECG disease detection

**Goal:** build a deeper CNN with shortcut connections (a ResNet) to detect 5 heart conditions, compare it fairly with a standard CNN, and show which part of the ECG the model used (Grad-CAM).

**Question your project answers:** does a deeper CNN (ResNet) find heart disease better than a simple CNN?

**Team setup:** Natdanai (Transformer vs. CNN), Saharut (LSTM vs. CNN) and you (ResNet vs. CNN) use the same data, the same split, the same CNN baseline and the same scores, so all results can be compared in one table.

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

1. **CNN baseline** (the same one as Natdanai and Saharut): 4 blocks of Conv1d (kernel 7) → BatchNorm → ReLU → MaxPool(2), channels 32 → 64 → 128 → 128, global average pooling, dropout 0.3, final layer with 5 outputs.
2. **ResNet1D:**
   - Start: Conv1d (12 → 64 channels, kernel 15) → BatchNorm → ReLU.
   - 4 residual blocks, channels 64 → 64 → 128 → 128. Each block: Conv1d (kernel 7) → BatchNorm → ReLU → Conv1d (kernel 7) → BatchNorm, then **add the block's input back** (the shortcut; use a 1×1 Conv1d when the number of channels changes), ReLU, then MaxPool(2).
   - Global average pooling, dropout 0.3, final layer with 5 outputs.
   - Why the shortcut: it lets the signal and the training feedback skip layers, so a deeper network still trains well.

## Part 4: Training (same settings for every model)

- Loss: BCEWithLogitsLoss. Optimizer: AdamW, lr 1e-3, weight decay 0.01. Batch size 64. Seed 42.
- Up to 50 epochs, early stopping on validation macro AUROC (patience 8). Save the best model to Drive.
- Log every epoch: train loss, val loss, val macro AUROC, time.
- **Sanity check:** the CNN should reach roughly 0.92–0.93 validation macro AUROC (Natdanai's CNN gets 0.933). Far lower means something is wrong.

## Part 5: Evaluation

1. For each class, pick the threshold with the best F1 on **fold 9**.
2. Test **once** on fold 10: macro AUROC, AUROC per class, F1 / precision / recall per class, parameters, training time.
3. Results table: CNN vs. ResNet.

## Part 6: Grad-CAM (which part of the ECG mattered)

1. Take the last convolution layer of the model. For one disease, compute how much each of its time steps raised that disease's score (gradient × activation, averaged over channels, negative values set to 0).
2. Stretch the result back to 1,000 time steps and plot it as a coloured overlay on lead II and one chest lead.
3. Do this for 2 correctly predicted test ECGs each for MI, STTC and CD, plus 1–2 wrong predictions.
4. Check: for MI, does it highlight the part right after the big spike (the ST segment)? Say honestly if it doesn't.
5. *(Optional extra)* Compare the Grad-CAM maps of the CNN and the ResNet for the same ECG.

## What to hand in

- Colab notebook(s) with code that runs from start to end.
- Results table (CNN vs. ResNet).
- Figures: class counts, before/after filtering, training curves, ROC curves, Grad-CAM overlays.
- Short notes explaining each part in your own words, so you can answer Aj.'s questions.

## Rules

- Never tune anything on fold 10. Use it once, at the end.
- Normalization stats come from training data only.
- Never make a random split; always use the official folds.
- Seed 42 everywhere.

## Fallbacks

- ResNet gives trouble → use 2 residual blocks instead of 4, or present the simple CNN with Grad-CAM alone.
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

Models (both trained on the raw ECG signal, input (batch, 12, 1000)):
1. CNN baseline: 4 blocks of Conv1d(kernel 7) -> BatchNorm -> ReLU -> MaxPool(2), channels 32->64->128->128, global average pooling, dropout 0.3, Linear -> 5 logits.
2. ResNet1D: stem Conv1d(12->64, kernel 15) -> BatchNorm -> ReLU; 4 residual blocks with channels 64, 64, 128, 128, each = Conv1d(k7) -> BN -> ReLU -> Conv1d(k7) -> BN, plus a skip connection (1x1 Conv1d when channels change), ReLU, MaxPool(2); global average pooling, dropout 0.3, Linear -> 5 logits.

Training (same for both models):
- BCEWithLogitsLoss, AdamW lr 1e-3, weight decay 0.01, batch 64, up to 50 epochs, early stopping on validation macro AUROC (patience 8), save best checkpoint to Drive.
- Log per epoch: train loss, val loss, val macro AUROC, time. Plot training curves.
- Sanity check: the CNN should reach about 0.92-0.93 validation macro AUROC.

Evaluation:
- Per-class threshold that maximizes F1 on fold 9, applied unchanged to fold 10.
- Report on fold 10 (once): macro AUROC, per-class AUROC, per-class F1 / precision / recall, parameter count, training time. Make a results table CNN vs. ResNet and ROC curves.

Explainability (Grad-CAM):
- On the last conv layer: gradients of one class's logit with respect to the feature maps, averaged over time to weight each channel, weighted sum of the feature maps, ReLU, upsample to 1000 steps. Plot as a coloured overlay on lead II and one chest lead.
- Do it for 2 correctly predicted test ECGs each for MI, STTC and CD, plus 1-2 misclassified ones. Check whether MI examples highlight the ST segment (just after the QRS spike).

Start with step 1: mounting Drive and downloading the data. Explain first, then give the code.
```
