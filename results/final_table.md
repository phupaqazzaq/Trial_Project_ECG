# Final results on the PTB-XL test fold (fold 10)

Each model was trained 5 times (seeds 42, 1, 2, 3, 4) and every run was scored on the test fold. Every choice was made on the validation fold; nothing was chosen or tuned on the test fold. The seed-42 CNN and hybrid runs had already been scored on it in v1 (same numbers again).

## 1. Ranking quality (AUROC)

| Model | Parameters | Train time per run | Macro AUROC, mean ± std (5 runs) | 5-seed ensemble | NORM (ens.) | MI (ens.) | STTC (ens.) | CD (ens.) | HYP (ens.) |
|---|---|---|---|---|---|---|---|---|---|
| 1D-CNN (baseline) | 190,757 | 28 s | 0.9254 ± 0.0017 | **0.9309** | 0.949 | 0.930 | 0.940 | 0.926 | 0.909 |
| Patch Transformer + time shift | 610,565 | 114 s | 0.9109 ± 0.0043 | **0.9186** | 0.943 | 0.908 | 0.935 | 0.909 | 0.898 |
| Hybrid CNN + Transformer | 622,117 | 90 s | 0.9201 ± 0.0024 | **0.9294** | 0.950 | 0.923 | 0.939 | 0.925 | 0.910 |
| *Patch Transformer, original (v1, seed 42 only)* | 610,565 | 50 s | 0.8901 (one run) | |  |  |  |  |  |

## 2. Decisions at a threshold (5-seed ensembles)

Thresholds chosen on the validation fold. Misses and false alarms are counted over the four disease classes (MI, STTC, CD, HYP).

| Model | Threshold rule | Macro F1 | Mean sensitivity | Mean specificity | Missed diseases | False alarms |
|---|---|---|---|---|---|---|
| 1D-CNN (baseline) | F1 | 0.759 | 0.722 | 0.938 | 490 | 421 |
| 1D-CNN (baseline) | recall>=0.90 | 0.704 | 0.891 | 0.799 | 201 | 1,377 |
| Patch Transformer + time shift | F1 | 0.742 | 0.728 | 0.917 | 467 | 557 |
| Patch Transformer + time shift | recall>=0.90 | 0.680 | 0.874 | 0.775 | 223 | 1,534 |
| Hybrid CNN + Transformer | F1 | 0.758 | 0.755 | 0.918 | 418 | 552 |
| Hybrid CNN + Transformer | recall>=0.90 | 0.695 | 0.893 | 0.787 | 199 | 1,469 |

## 3. Single runs (macro F1 with the F1 rule, mean ± std over 5 runs)

| Model | Macro F1 | Mean sensitivity (diseases) | Mean specificity (diseases) |
|---|---|---|---|
| 1D-CNN (baseline) | 0.7486 ± 0.0049 | 0.7349 ± 0.0267 | 0.9202 ± 0.0089 |
| Patch Transformer + time shift | 0.7225 ± 0.0062 | 0.7162 ± 0.0106 | 0.9061 ± 0.0107 |
| Hybrid CNN + Transformer | 0.7360 ± 0.0033 | 0.7264 ± 0.0298 | 0.9146 ± 0.0140 |

- Test fold = official PTB-XL fold 10 (2,158 ECGs).
- recall>=0.90 rule: NORM keeps its F1 threshold; HYP cannot always reach 0.90 within the threshold grid (lowest threshold 0.05).
- Train time: one run on an NVIDIA RTX 4050 laptop GPU, with early stopping. An ensemble costs 5 runs.
- Published deep models reach about 0.93 macro AUROC on this task.
