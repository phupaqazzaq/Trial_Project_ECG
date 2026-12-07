# Tuning after Step 5 (validation fold only)

Every run: seed 42, validation fold 9 only (`--no-test`). The test fold was not used.
Configs: `configs/tune/`. Training curves: `figures/training_curves_<run>.png`.

Columns:
- **Val AUROC**: best validation macro AUROC (the epoch that is kept).
- **Train / val loss**: at that best epoch, both against the real 0/1 labels.
- **Gap**: val loss minus train loss at the best epoch (smaller = less memorisation).
- **Climb**: how much the val loss rose from its lowest point to the last epoch (overfitting after the best epoch).
- **Wobble**: average change in val loss from one epoch to the next, from epoch 4 on (smaller = smoother curve).

## Transformer + time shift

| Run | What changed | Epochs run | Best epoch | Val AUROC | Train loss | Val loss | Gap | Climb | Wobble |
|---|---|---|---|---|---|---|---|---|---|
| `aug_transformer_shift` | original (lr 0.0003, 50 epochs) | 50 | 44 | 0.9196 | 0.241 | 0.295 | 0.053 | 0.006 | 0.0057 |
| `tune_transformer_shift_lr3e-5_e150` | lr ÷10, 150 epochs | 80 | 72 | 0.9131 | 0.271 | 0.302 | 0.031 | 0.005 | 0.0044 |
| `tune_transformer_shift_lr3e-5_e150_p20` | lr ÷10, 150 epochs, patience 20 | 128 | 108 | 0.9137 | 0.262 | 0.304 | 0.043 | 0.005 | 0.0033 |
| `tune_transformer_shift_lr1e-4_e150_p15` | lr ÷3, 150 epochs, patience 15 | 91 | 76 | 0.9179 | 0.241 | 0.309 | 0.067 | 0.013 | 0.0058 |
| `tune_transformer_shift_patch25` | 25-step patches | 46 | 38 | 0.9191 | 0.216 | 0.303 | 0.087 | 0.021 | 0.0056 |
| `tune_transformer_shift_ema` | EMA | 50 | 47 | 0.9194 | 0.239 | 0.296 | 0.057 | 0.000 | 0.0010 |
| `tune_transformer_shift_ema_e100` | EMA, 100 epochs | 69 | 61 | 0.9218 | 0.231 | 0.295 | 0.064 | 0.002 | 0.0008 |
| `tune_transformer_shift_ema_e100_lr5e-4` | EMA, 100 epochs, lr 0.0005 | 61 | 53 | **0.9222** | 0.237 | 0.296 | 0.059 | 0.002 | 0.0008 |
| `tune_transformer_shift_ema_e100_ls01` | EMA, 100 epochs, label smoothing 0.1 | 70 | 62 | 0.9219 | 0.251 | **0.291** | 0.040 | 0.000 | 0.0008 |

## Hybrid CNN + Transformer

| Run | What changed | Epochs run | Best epoch | Val AUROC | Train loss | Val loss | Gap | Climb | Wobble |
|---|---|---|---|---|---|---|---|---|---|
| `hybrid` | original (lr 0.0003, no augmentation) | 20 | 12 | 0.9277 | 0.215 | 0.282 | 0.067 | 0.056 | 0.0123 |
| `aug_hybrid` | scaling + noise + time shift (Step 2) | 20 | 12 | 0.9263 | 0.229 | 0.284 | 0.054 | 0.013 | 0.0095 |
| `tune_hybrid_lr3e-5_e150` | lr ÷10, 150 epochs | 32 | 24 | 0.9219 | 0.233 | 0.288 | 0.055 | 0.023 | 0.0057 |
| `tune_hybrid_lr1e-4_e150_p15` | lr ÷3, 150 epochs, patience 15 | 25 | 10 | 0.9243 | 0.246 | 0.286 | 0.039 | 0.045 | 0.0083 |
| `tune_hybrid_shift_lr3e-5_e150_p20` | time shift, lr ÷10, 150 epochs, patience 20 | 63 | 43 | 0.9246 | 0.210 | 0.292 | 0.082 | 0.035 | 0.0049 |
| `tune_hybrid_shift` | time shift only | 20 | 12 | 0.9285 | 0.227 | 0.278 | 0.051 | 0.024 | 0.0103 |
| `tune_hybrid_shift_ema_bncopy` | time shift + EMA, first version (BatchNorm stats copied, not averaged) | 21 | 13 | 0.9317 | 0.222 | 0.275 | 0.053 | 0.026 | 0.0142 |
| `tune_hybrid_shift_ema` | time shift + EMA | 21 | 13 | **0.9313** | 0.222 | **0.278** | 0.056 | 0.017 | 0.0021 |
| `tune_hybrid_shift_ema_ls01` | time shift + EMA + label smoothing 0.1 | 21 | 13 | 0.9300 | 0.245 | 0.281 | **0.035** | **0.005** | **0.0015** |

Reference: the CNN baseline (`cnn`) reaches 0.9327 (train loss 0.227, val loss 0.277, gap 0.050, climb 0.023, wobble 0.0081).

## What it shows

- A lower learning rate (÷3, ÷10) gives smoother curves but always a lower AUROC, even with longer patience.
- 25-step patches did not help the Transformer.
- Time shift alone helps the hybrid a little (0.9285) and halves its validation loss climb.
- EMA (weight averaging) makes the curves 5× smoother without losing AUROC; for the hybrid it gives the best score (0.9313).
- With EMA, the Transformer gains from 100 epochs (0.9218); lr 0.0005 adds nothing beyond noise.
- Label smoothing keeps AUROC, shrinks the train/val gap by about a third and removes the climb.
- Caveat: one seed each. Seed-to-seed spread is about 0.001 (hybrid) and 0.003 (Transformer), so differences of that size are not real yet. A 5-seed check (and a CNN with the same tricks) is still to do.

## 5-seed check (seeds 42, 1, 2, 3, 4; validation only)

Made with `python -m src.tune_seeds` (numbers in `results/tune_seed_summary.csv`, every run in `results/tune_seed_runs.csv`). Original versions: the Step 4 runs. CNN + EMA was added so every model gets the same tricks.

| Version | Val AUROC (mean ± std) | 5-seed ensemble | Val loss | Gap | Rise after lowest point |
|---|---|---|---|---|---|
| CNN (original) | 0.9316 ± 0.0010 | 0.9369 | 0.275 | 0.045 ± 0.012 | 0.022 ± 0.014 |
| CNN + EMA | **0.9353 ± 0.0004** | **0.9373** | **0.265** | 0.050 ± 0.012 | 0.012 ± 0.004 |
| CNN + EMA + label smoothing | 0.9341 ± 0.0004 | 0.9360 | 0.274 | **0.024 ± 0.004** | **0.001 ± 0.000** |
| Hybrid (original) | 0.9262 ± 0.0012 | 0.9345 | 0.283 | 0.049 ± 0.018 | 0.044 ± 0.015 |
| Hybrid + time shift + EMA | **0.9309 ± 0.0005** | **0.9346** | **0.277** | 0.050 ± 0.006 | 0.018 ± 0.003 |
| Hybrid + time shift + EMA + label smoothing | 0.9295 ± 0.0008 | 0.9338 | 0.281 | **0.030 ± 0.005** | **0.004 ± 0.002** |
| Transformer + time shift (original) | 0.9168 ± 0.0028 | 0.9239 | 0.298 | 0.044 ± 0.015 | 0.005 ± 0.002 |
| Transformer + time shift + EMA, 100 epochs | 0.9189 ± 0.0018 | 0.9249 | 0.299 | 0.057 ± 0.005 | 0.002 ± 0.001 |
| Transformer + time shift + EMA, 100 epochs + label smoothing | **0.9190 ± 0.0019** | **0.9254** | **0.296** | **0.035 ± 0.006** | **0.000 ± 0.000** |

What the seeds show:
- EMA raises single-run AUROC for every model (CNN +0.004, hybrid +0.005 with time shift, Transformer +0.002 with 100 epochs; the Transformer gain is within its seed spread) and makes runs much more alike (std about 2× smaller).
- With EMA for all, the CNN is still best (0.9353 vs. 0.9309 hybrid vs. 0.9189 Transformer). The hybrid did not catch up: the gap stays about 0.004.
- The 5-seed ensembles barely change (≤ 0.001). EMA and ensembling are both averaging, so EMA mostly gives a single run what the ensemble already had.
- Label smoothing halves the train/val gap and removes the rise for all three models. It costs a small but consistent AUROC drop for the CNN (−0.0012) and hybrid (−0.0014), not for the Transformer.
- The seed-42 Transformer + EMA run (0.9218) was the luckiest of its five; the 100-epoch gain is smaller than that single run suggested.

## No-training tricks: shift averaging and model mixing (validation only)

Made with `python -m src.combine` (numbers in `results/combine_summary.csv`). Uses the saved best checkpoints of the 5-seed runs above; nothing is trained. The settings were fixed before looking at the scores (5 shifts of -0.5, -0.25, 0, +0.25, +0.5 s, equal weights), so nothing was tuned on validation.

- **Shift averaging**: each ECG is run through the model 5 times, shifted in time, and the 5 answers are averaged.
- **Model mixing**: average the probabilities of different models. "One of each" = one run per model with the same seed (mean ± std over 5 seeds); "all runs" = every seed of every model in the mix.

| What | Plain: one run / one of each | Plain: all runs | Shift-averaged: one run / one of each | Shift-averaged: all runs |
|---|---|---|---|---|
| CNN + EMA | 0.9353 ± 0.0004 | 0.9373 (5) | 0.9355 ± 0.0004 | **0.9375** (5) |
| Hybrid + time shift + EMA | 0.9309 ± 0.0005 | 0.9346 (5) | 0.9311 ± 0.0008 | 0.9346 (5) |
| Transformer + time shift + EMA | 0.9189 ± 0.0018 | 0.9249 (5) | **0.9225 ± 0.0016** | 0.9264 (5) |
| CNN + hybrid | 0.9357 ± 0.0003 | 0.9373 (10) | 0.9359 ± 0.0003 | 0.9374 (10) |
| CNN + hybrid + Transformer | 0.9343 ± 0.0006 | 0.9358 (15) | 0.9348 ± 0.0005 | 0.9360 (15) |

Fair check for mixing: two CNN runs (different seeds) averaged give 0.9366 ± 0.0004, more than one CNN + one hybrid (0.9357).

What it shows:
- Shift averaging clearly helps the Transformer (+0.0036, about 2× its seed spread; every class improves, MI the most: 0.908 → 0.913). It barely changes the CNN and hybrid (+0.0002). This fits the design: the Transformer cuts the signal into fixed 0.5 s patches at fixed positions, so its answer depends on where the beats land; the CNN's convolutions and average pooling already make it nearly shift-proof.
- Model mixing does not help. Adding the hybrid to the CNN gives less than adding a second CNN run, and adding the Transformer lowers the score, because it is the weakest model and equal weights give it a full third of the vote.
- The best validation number stays about 0.9375 (5 CNN + EMA runs, shift-averaged). Averaging of any kind (EMA, seeds, shifts, models) has reached its limit here.

## Idea 3: train on random 2.5 s windows (validation only, 5 seeds)

Each training ECG gives one random 2.5 s piece per epoch (`crop: 250` in `src/augment.py`). To predict a full 10 s ECG, the model scores 7 overlapping 2.5 s windows (starting every 1.25 s) and averages them (`window: 250`, `src/models/window.py`). This is the trick behind the strongest published PTB-XL results. Configs: `configs/tune/*_crop*.yaml`; numbers from `python -m src.tune_seeds`.

| Version | Val AUROC (mean ± std) | 5-seed ensemble | Before (same model, no windows) |
|---|---|---|---|
| CNN + EMA + 2.5 s windows | **0.9362 ± 0.0007** | **0.9379** | 0.9353 ± 0.0004 |
| Hybrid + EMA + 2.5 s windows | 0.9325 ± 0.0008 | 0.9357 | 0.9309 ± 0.0005 |
| Transformer + EMA + 2.5 s windows, 200 epochs | 0.9211 ± 0.0011 | 0.9221 | 0.9189 ± 0.0018 (0.9225 ± 0.0016 shift-averaged) |

- Windows help all three models a little: CNN +0.0009, hybrid +0.0016, Transformer +0.0022. The CNN + EMA + windows ensemble (0.9379) is the best validation number so far.
- The Transformer needed 200 epochs (at 100 epochs it was still improving at the last epoch: 0.9177). Even so, free shift averaging of the old Transformer (0.9225) does as well, with half the training time.
- The ranking does not change: CNN > hybrid > Transformer.
- Note: with windows, the train loss is measured on 2.5 s pieces and the validation loss on the averaged full ECG, so the gap is not comparable with the other rows.

## Idea 4: masked-patch pre-training of the Transformer (validation only)

`python -m src.pretrain --config configs/tune/pretrain_transformer.yaml`: hide 8 of the 20 patches of each training ECG and teach the Transformer to rebuild them (no labels; training folds only, 100 epochs, 333 s). The rebuild error fell from 0.99 (no better than guessing 0) to 0.63 on the validation signals; it only started falling around epoch 17 (`figures/pretraining_pretrain_transformer.png`). The pre-trained weights were then fine-tuned with the usual Transformer + time shift + EMA settings.

| Run (seed 42) | Val AUROC |
|---|---|
| No pre-training (`tune_transformer_shift_ema_e100`) | 0.9218 |
| Pre-trained, fine-tune lr 0.0003 (`tune_transformer_shift_ema_e100_pre`) | 0.9152 |
| Pre-trained, fine-tune lr 0.0001 (`tune_transformer_shift_ema_e100_pre_lr1e-4`) | 0.9127 |

- Pre-training made the Transformer worse (−0.007 to −0.009, several times the seed spread), so it was not pursued further.
- Likely reason: rebuilding the exact signal values of a hidden 0.5 s piece mostly teaches the model about beat timing and smooth waveform shape, not about the small ST/T or QRS changes that separate the classes. And 17,000 ECGs is small for pre-training; published ECG pre-training uses hundreds of thousands of unlabelled recordings.
