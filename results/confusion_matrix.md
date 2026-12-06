# Confusion matrices on the PTB-XL test fold (fold 10)

2,158 test ECGs. Each class uses the threshold tuned on the validation fold.
TP = has it, predicted yes. FP = does not have it, predicted yes (false alarm).
FN = has it, predicted no (missed). TN = does not have it, predicted no.

## 1D-CNN (baseline), 5-seed ensemble

| Class | Threshold | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| NORM | 0.36 | 911 | 226 | 52 | 969 | 0.801 | 0.946 | 0.868 |
| MI | 0.49 | 389 | 111 | 161 | 1,497 | 0.778 | 0.707 | 0.741 |
| STTC | 0.46 | 418 | 127 | 103 | 1,510 | 0.767 | 0.802 | 0.784 |
| CD | 0.37 | 363 | 74 | 133 | 1,588 | 0.831 | 0.732 | 0.778 |
| HYP | 0.23 | 169 | 109 | 93 | 1,787 | 0.608 | 0.645 | 0.626 |

Macro F1 0.759. All 5 answers right for 1,354 of 2,158 ECGs (62.7 %).

## Patch Transformer + time shift, 5-seed ensemble

| Class | Threshold | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| NORM | 0.54 | 891 | 216 | 72 | 979 | 0.805 | 0.925 | 0.861 |
| MI | 0.32 | 405 | 167 | 145 | 1,441 | 0.708 | 0.736 | 0.722 |
| STTC | 0.25 | 446 | 196 | 75 | 1,441 | 0.695 | 0.856 | 0.767 |
| CD | 0.36 | 351 | 98 | 145 | 1,564 | 0.782 | 0.708 | 0.743 |
| HYP | 0.25 | 160 | 96 | 102 | 1,800 | 0.625 | 0.611 | 0.618 |

Macro F1 0.742. All 5 answers right for 1,296 of 2,158 ECGs (60.1 %).

## Hybrid CNN + Transformer, 5-seed ensemble

| Class | Threshold | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| NORM | 0.41 | 906 | 217 | 57 | 978 | 0.807 | 0.941 | 0.869 |
| MI | 0.26 | 441 | 202 | 109 | 1,406 | 0.686 | 0.802 | 0.739 |
| STTC | 0.40 | 427 | 139 | 94 | 1,498 | 0.754 | 0.820 | 0.786 |
| CD | 0.41 | 374 | 101 | 122 | 1,561 | 0.787 | 0.754 | 0.770 |
| HYP | 0.29 | 169 | 110 | 93 | 1,786 | 0.606 | 0.645 | 0.625 |

Macro F1 0.758. All 5 answers right for 1,314 of 2,158 ECGs (60.9 %).
