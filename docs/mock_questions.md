# Mock oral exam: questions my professor may ask

236 questions with short answers, all based on what I actually built and the numbers in `results/`.
`docs/qa_prep.md` has the 15 most important ones in longer form; this file is the wide net.

**How to practise**
1. Cover the answer, say yours out loud, then compare. Speaking is the test, not reading.
2. Questions marked **(trap)** are ones where the obvious answer is wrong or where I must admit a weakness. Do these first.
3. If asked something not listed here: say what I did, give the number, say what it does *not* prove. That pattern fits almost every question.
4. Part 19 has no fixed answers. Prepare my own before the meeting.

**Numbers I must know by heart**

Final (plan Step 5): 5 training runs per model, every choice made on validation, nothing tuned on the test fold.

| | CNN | Hybrid | Patch Transformer + time shift |
|---|---|---|---|
| Test macro AUROC, 5 runs | 0.925 ± 0.002 | 0.920 ± 0.002 | 0.911 ± 0.004 |
| 5-seed ensemble | 0.931 | 0.929 | 0.919 |
| Validation macro AUROC, 5 runs | 0.932 ± 0.001 | 0.926 ± 0.001 | 0.917 ± 0.003 |
| Macro F1 (ensemble, F1 rule) | 0.759 | 0.758 | 0.742 |
| Missed diseases / false alarms, F1 rule | 490 / 421 | 418 / 552 | 467 / 557 |
| Same, recall ≥ 0.90 rule | 201 / 1,377 | 199 / 1,469 | 223 / 1,534 |

First version (v1, one run each, seed 42); most answers below quote these:

| | CNN | Patch Transformer | Hybrid |
|---|---|---|---|
| Parameters | 190,757 | 610,565 | 622,117 |
| Test macro AUROC | 0.927 | 0.890 | 0.924 |
| Validation macro AUROC | 0.933 | 0.900 | 0.928 |
| Test macro F1 | 0.748 | 0.687 | 0.735 |
| Best epoch / epochs run | 12 / 20 | 11 / 19 | 12 / 20 |
| Training time | 30 s | 50 s | 99 s |

Data: 21,799 ECGs → 21,388 with a label → 17,084 train / 2,146 val / 2,158 test.

---

## Part 1. Big picture

**Q1. Describe your project in 30 seconds.**
I predict 5 groups of heart conditions from 10-second, 12-lead ECGs of the PTB-XL dataset. I compare a 1D-CNN, a patch Transformer and a hybrid of both, explain predictions with attention maps, and turn the output into a short plain-language report with a local language model. As a bonus I tried label-free anomaly detection with an autoencoder.

**Q2. What is the single most important result?**
The simple CNN (0.927 test macro AUROC) beat my main model, the patch Transformer (0.890). Putting a CNN in front of the Transformer (hybrid, 0.924) closes the gap. So on 17,000 training ECGs, local feature extraction matters more than attention. Final version: a random time shift lifted the Transformer to 0.911 ± 0.004 (5 runs), still below the CNN's 0.925 ± 0.002.

**Q3. What was the goal, and did you reach it?**
The target was at least 0.88 macro AUROC for the best model. All three models reach it (0.890 to 0.927), and the best is close to the roughly 0.93 of published deep models.

**Q4. (trap) Your main model lost to the baseline. Is the project a failure?**
No. A negative result with an explanation is a result: I showed *why* it lost (no local inductive bias, overfitting from epoch 6), tested one variant, and showed that the hybrid fixes it. Hiding it or tuning on the test fold until it "won" would have been the failure.

**Q5. What is new in your work?**
Nothing is new scientifically. It is a careful reproduction of a known benchmark plus an end-to-end pipeline (prediction, attention, report, website). The honest evaluation of the attention maps and the code-checked LLM report are the parts I would call my own contribution.

**Q6. Which part took the most thought?**
Deciding what the results do *not* show: that 0.927 vs 0.924 from one run each is not proof (5 runs later showed the CNN slightly but consistently ahead on validation), that attention maps do not prove clinical reasoning, and that the small LLM needed code checks.

**Q7. Why is this a multi-label problem and not multi-class?**
One ECG can show several conditions at once. 24.1 % of my ECGs have two or more labels, so the target is a vector of five 0/1 values, not one class.

**Q8. What is the input and the output of your models, exactly?**
Input: a tensor of shape (batch, 12, 1000), i.e. 12 leads × 1000 time steps (10 s at 100 Hz). Output: 5 logits; a sigmoid turns each into a probability for NORM, MI, STTC, CD, HYP.

**Q9. Who could use something like this?**
At most as a research tool or a pre-screening aid that flags ECGs for a cardiologist. It is not validated for clinical use, and I say so in every report.

**Q10. If you had one more week, what would you do first?**
Train each model with 5 seeds and report mean ± standard deviation, because without that I cannot rank CNN and hybrid.

---

## Part 2. ECG and medical background

**Q11. What does an ECG measure?**
The electrical activity of the heart over time, measured as voltage differences between electrodes on the skin.

**Q12. What are the P wave, QRS complex and T wave?**
P wave: the atria depolarize (contract). QRS complex: the ventricles depolarize; it is the tall, narrow spike. T wave: the ventricles repolarize (recover).

**Q13. What is the ST segment and why does it matter?**
The flat part between the end of the QRS and the start of the T wave. Elevation or depression of it is a classic sign of ischemia or infarction.

**Q14. Why 12 leads? How many electrodes?**
10 electrodes give 12 views of the same heart from different angles: 6 limb leads (I, II, III, aVR, aVL, aVF) and 6 chest leads (V1 to V6).

**Q15. (trap) Are the 12 leads 12 independent signals?**
No. Only 8 are independent. III, aVR, aVL and aVF can be computed from I and II (for example III = II − I). My models still get all 12, which is the usual practice.

**Q16. What is NORM?**
A normal ECG: no diagnostic abnormality was recorded.

**Q17. What is MI and how does it show on an ECG?**
Myocardial infarction (heart attack, acute or old). Typical signs are ST elevation, abnormal (deep, wide) Q waves and T-wave inversion.

**Q18. What is STTC?**
ST/T change: abnormalities of the ST segment or T wave that are not classified as infarction, for example ischemic or non-specific ST-T changes.

**Q19. What is CD?**
Conduction disturbance: the electrical signal travels abnormally, for example bundle branch block (wide QRS, more than 0.12 s) or AV block (long PR interval).

**Q20. What is HYP?**
Hypertrophy: thickened heart muscle or enlarged chambers. On the ECG it mainly shows as unusually large QRS voltages.

**Q21. How long is a heartbeat, and how many are in one of your ECGs?**
At 60 to 100 beats per minute a beat lasts 0.6 to 1 s, so a 10-second ECG contains about 10 to 17 beats.

**Q22. How wide is a normal QRS complex, and how many samples is that in your data?**
About 0.08 to 0.10 s, so 8 to 10 samples at 100 Hz. That is why my convolution kernel of 7 samples (0.07 s) is a sensible size.

**Q23. Why did you plot leads II and V2?**
Lead II is the standard rhythm lead, and V2 is a chest lead that shows ST changes well. The models always use all 12 leads; two are plotted only for readability.

**Q24. (trap) Are you qualified to judge whether an attention map "makes medical sense"?**
No. I compare the maps with textbook criteria (QRS width for CD, ST segment for MI). A cardiologist would have to confirm it. I say this as a limitation.

---

## Part 3. Dataset: PTB-XL

**Q25. What is PTB-XL?**
A public dataset of 21,799 clinical 12-lead ECGs of 10 seconds from 18,869 patients, published on PhysioNet by Wagner et al. (2020). I use version 1.0.3.

**Q26. Where and when was it recorded?**
At the PTB in Germany with Schiller devices. The recording dates in the file run from 1984 to 2001.

**Q27. What does the patient population look like?**
52 % male, 48 % female, median age 62. Ages above 89 are stored as 300 for privacy (293 ECGs in the database); my report writes "over 89" for those.

**Q28. Why the 100 Hz version and not 500 Hz?**
It is 5 times smaller, trains in seconds, fits Colab memory, and the spec asked for it. As far as I know the PTB-XL benchmark paper saw no clear gain from 500 Hz on this task, but I did not compare the two myself. The cost: fine details such as small notches are lost.

**Q29. How are the labels stored originally?**
Each ECG has `scp_codes`, a dictionary of SCP-ECG statement codes with a likelihood. There are 71 statements; 44 of them are diagnostic.

**Q30. How do you get from codes to 5 classes?**
`scp_statements.csv` maps each diagnostic code to a `diagnostic_class`. For each ECG I collect the classes of all its diagnostic codes and make a multi-hot vector in the order [NORM, MI, STTC, CD, HYP].

**Q31. How do you know your label mapping is correct?**
My totals (NORM 9,514, MI 5,469, STTC 5,235, CD 4,898, HYP 2,649) are identical to the numbers in the PTB-XL paper.

**Q32. Why did you drop 411 ECGs?**
They have no diagnostic code at all (only rhythm or form statements), so they have no superclass. 21,799 − 411 = 21,388.

**Q33. (trap) Did you use the likelihood values in `scp_codes`?**
No. Any diagnostic code counts as positive, which is the standard approach. 213 of the 30,721 diagnostic code entries have likelihood 0 and still count. A stricter rule (for example likelihood ≥ 50) would change the labels slightly; I did not test that.

**Q34. How imbalanced are the classes?**
Share of ECGs with each label: NORM 44.5 %, MI 25.6 %, STTC 24.5 %, CD 22.9 %, HYP 12.4 %.

**Q35. How many labels does an ECG have?**
16,244 have one, 4,068 two, 919 three, 157 four. So 24.1 % are multi-label.

**Q36. Can an ECG be NORM and something else at the same time?**
Yes, 445 ECGs (4.7 % of NORM) carry NORM plus another class. 9,069 are NORM only.

**Q37. Which class co-occurs most with others?**
HYP: 79.8 % of HYP ECGs carry another label (CD 65.1 %, STTC 54.2 %, MI 53.7 %).

**Q38. Who made the labels? Are they reliable?**
Cardiologists, partly supported by automatic interpretation. In folds 9 and 10 every ECG was validated by a human; in folds 1 to 8 about 67 %. So training labels are noisier than validation and test labels.

**Q39. Why is that label-quality difference actually good for evaluation?**
The noisiest labels are in training, where the model can average over noise, and the cleanest are where I measure performance.

**Q40. What is a "superclass" versus a "subclass"?**
PTB-XL has a hierarchy: 5 superclasses, 23 subclasses (for example anterior MI, left bundle branch block), and the 44 diagnostic statements. I only predict the 5 superclasses.

**Q41. (trap) Is 5 classes clinically useful?**
Only as a coarse triage. "MI" does not say where or how old the infarct is, and "CD" mixes harmless and dangerous blocks. A real system would need the subclasses.

**Q42. How big is the data in memory?**
21,388 × 1000 × 12 float32 values ≈ 1.0 GB per copy (raw and filtered are both cached), well under Colab's 12 GB.

---

## Part 4. Split and data leakage

**Q43. How did you split the data?**
With the official `strat_fold` column: folds 1 to 8 train, fold 9 validation, fold 10 test.

**Q44. What is data leakage?**
Information from validation or test data reaching the training process, which makes results look better than they will be on new data.

**Q45. Why not a random 80/10/10 split?**
2,111 patients have more than one ECG (up to 10). A random split would put the same patient in train and test, and the model could recognize the patient instead of the disease.

**Q46. How do you know no patient is in two folds?**
I checked the file: 0 of the 18,869 patients appear in more than one fold.

**Q47. What does "stratified" mean here?**
The folds were built so that the label proportions are similar in each fold. My class counts per split confirm it (for example HYP: 12.4 % of train, 12.5 % of validation, 12.1 % of test).

**Q48. What is each split used for?**
Train: learning the weights. Validation: early stopping, threshold tuning, choosing between variants. Test: one final measurement per model.

**Q49. Where else could leakage happen, and how did you prevent it?**
Normalization statistics (computed on train only), thresholds (tuned on validation only), model choices (validation only, with a `--no-test` flag for experiments).

**Q50. (trap) You filtered all ECGs before splitting. Is that leakage?**
No. The filter has fixed coefficients and is applied to each ECG separately; it learns nothing from the data. Standardization does learn statistics, and those come from the training folds only.

**Q51. How can you prove the normalization used train only?**
After standardization the train set has std exactly 1.000 per lead, while validation (0.958 to 1.012) and test (0.981 to 1.022) are close but not exactly 1.

**Q52. (trap) Did you really use the test fold only once?**
Nothing was chosen or tuned on it: every choice between versions used the validation fold, and the plan experiments ran with `--no-test`. Honest details: (1) later scripts read test ECGs to draw attention examples and example reports, without changing any model or threshold; (2) the v1 test numbers (CNN 0.927, Transformer 0.890, hybrid 0.924) were known when I wrote the improvement plan, and that gap is why the plan exists; in Step 5 the seed-42 CNN and hybrid were scored a second time and gave the same numbers; (3) two of the report-text checks were added after I saw flawed example reports on test ECGs. None of this changes a classification metric.

**Q53. Why is the validation score higher than the test score for every model?**
Early stopping picks the epoch that is best on validation, so validation is slightly optimistic (CNN 0.933 vs 0.927). That gap is exactly why a separate test fold is needed.

**Q54. Is 2,158 test ECGs enough?**
Enough to see a gap of 0.03 to 0.04 (Transformer vs CNN). Not enough to separate 0.927 from 0.924 with one run each; for HYP there are only 262 positives. With 5 runs per model the CNN is ahead on average (0.925 vs 0.920), but single test runs still overlap slightly.

---

## Part 5. Preprocessing

**Q55. What preprocessing do you apply?**
A 0.5 to 40 Hz Butterworth bandpass filter (order 3, zero-phase), then per-lead standardization with training statistics.

**Q56. Why remove frequencies below 0.5 Hz?**
That is baseline wander from breathing and electrode movement. In my before/after figure the raw signal drifts from 0 to −1.5 mV; after filtering it is flat.

**Q57. Why remove frequencies above 40 Hz?**
Muscle noise and 50 Hz mains interference. The diagnostic content of P, QRS and T is mostly below 40 Hz.

**Q58. What is the Nyquist frequency of your data?**
50 Hz, half of the 100 Hz sampling rate. Nothing above 50 Hz can be represented, so 40 Hz is a sensible upper cut-off.

**Q59. Why Butterworth?**
It has a flat passband (no ripples), so it does not distort the amplitudes of the waves I keep.

**Q60. What does `filtfilt` do and why use it?**
It runs the filter forwards and then backwards. The phase shifts cancel, so peaks stay at the same time position (zero phase). It also doubles the effective order, from 3 to 6.

**Q61. (trap) Could you use this filter on a live monitor?**
Not as it is. `filtfilt` needs the whole recording including the "future", so it is non-causal. A real-time system needs a causal filter and accepts a delay.

**Q62. (trap) Does a 0.5 Hz high-pass distort the ST segment?**
It is a real concern: a high-pass filter with phase distortion bends the ST segment, which is why the classic clinical recommendation is 0.05 Hz. As far as I know, the guidelines allow up to 0.67 Hz when the filter is zero-phase, which mine is (`filtfilt`), so 0.5 Hz is defensible. I did not test other cut-offs, so I cannot say whether a lower one would help MI and STTC.

**Q63. How do you standardize?**
`(x − mean) / std` with one mean and one std per lead (12 numbers each), computed over all training ECGs and time steps.

**Q64. Why per lead and not one global number?**
Chest leads are larger than limb leads: std 0.315 mV for V2 versus 0.118 mV for aVF. Without per-lead scaling the chest leads would dominate.

**Q65. (trap) Does your standardization remove the voltage information needed for hypertrophy?**
No. The same constants are used for every ECG, so it is a fixed rescaling; a patient with large voltages still has large values. Normalizing *each ECG by its own* std would remove that information, and I do not do that.

**Q66. Why standardize at all?**
Networks train faster and more stably when inputs have similar scale and zero mean; otherwise the first layer's gradients are dominated by the large-amplitude leads.

**Q67. Why is the mean almost 0 before standardization?**
The high-pass filter removes the constant (DC) part of every signal, so the per-lead means are about ±0.0001 mV.

**Q68. Did you use data augmentation?**
No. The spec said none in the first version. It is one of the first things I would add to help the Transformer (random scaling, noise, time shifts).

**Q69. Did you check for bad recordings?**
Not systematically. The autoencoder found one by accident: test ECG 11124 is labelled normal but has an electrode artifact of about 13 mV in lead V6.

**Q70. Why cache to `.npy`?**
Reading 21,388 WFDB records takes minutes; loading a cached array takes seconds, so every later experiment starts fast.

---

## Part 6. Training setup

**Q71. Which loss function and why?**
`BCEWithLogitsLoss`: a sigmoid plus binary cross-entropy for each class separately. Each class is its own yes/no question, which is what multi-label needs.

**Q72. Why not softmax with cross-entropy?**
Softmax forces the 5 probabilities to sum to 1, i.e. exactly one class. That is wrong when 24 % of ECGs have several labels.

**Q73. Why "with logits" instead of applying a sigmoid myself?**
It combines sigmoid and log in one numerically stable formula and avoids log(0).

**Q74. Which optimizer?**
AdamW: Adam with weight decay applied directly to the weights (decoupled), which regularizes more predictably than L2 inside Adam. It is the standard choice for Transformers.

**Q75. What are your learning rates and why are they different?**
CNN: 1e-3, constant. Transformer and hybrid: 3e-4 with warmup and cosine decay. Transformers are less stable early in training and usually need a smaller, scheduled rate.

**Q76. What is warmup and why use it?**
The learning rate rises linearly over the first 5 epochs. At the start the weights are random and the gradients are large and noisy; small first steps prevent the attention layers from diverging.

**Q77. What is cosine decay?**
After warmup the learning rate falls smoothly along half a cosine curve towards 0 at epoch 50, so late updates are small and fine.

**Q78. (trap) Training stopped at epoch 19 or 20, but the cosine schedule was planned for 50. Is that a problem?**
It means the learning rate was still fairly high when early stopping ended the run; the schedule never reached its low-rate phase. A shorter schedule (for example 25 epochs) might have helped the Transformer. I did not try it.

**Q79. What is gradient clipping?**
If the norm of the gradient exceeds 1.0, it is scaled down to 1.0. This prevents one bad batch from causing a huge update. Used for the Transformer and hybrid.

**Q80. What is weight decay and what values did you use?**
A small pull of all weights towards zero at each step, which discourages overly complex solutions. 0.01 for the CNN, 0.05 for the Transformer and hybrid.

**Q81. What is early stopping, exactly as you implemented it?**
After each epoch I compute validation macro AUROC. If it is the best so far I save the weights. If it has not improved for 8 epochs (patience), training stops and the saved best weights are used.

**Q82. Why stop on AUROC and not on validation loss?**
AUROC is the metric I report, and the two can disagree: the loss also punishes over-confident probabilities, which do not change the ranking.

**Q83. What batch size, and how many steps per epoch?**
64, which gives 267 batches per epoch for 17,084 training ECGs.

**Q84. What is mixed precision?**
On a CUDA GPU the forward pass uses 16-bit floats where it is safe (`torch.autocast`), which is faster and saves memory; a `GradScaler` prevents small gradients from underflowing.

**Q85. What is dropout and where do you use it?**
Randomly zeroing activations during training so the network cannot rely on single units. 0.3 before the CNN's final layer; 0.1 inside the Transformer.

**Q86. How do you make runs reproducible?**
Seed 42 for Python, NumPy and PyTorch, a seeded generator for shuffling, and saved configs per run. GPU arithmetic can still differ in the last digits between machines.

**Q87. What did you try for class imbalance in the loss?**
`pos_weight` = negatives/positives per class from the training labels: NORM 1.25, MI 2.90, STTC 3.08, CD 3.37, HYP 7.06.

**Q88. Did it help?**
No: validation macro AUROC 0.9307 with it, 0.9327 without. I left it off.

**Q89. Why didn't it help?**
`pos_weight` mostly shifts the predicted probabilities upward for rare classes. AUROC only depends on ranking, and the per-class thresholds already compensate for the shift.

**Q90. How long does training take, and on what hardware?**
30 s, 50 s and 99 s on an NVIDIA RTX 4050 laptop GPU (6 GB).

**Q91. (trap) You say it runs on Google Colab. Did you test it there?**
No. I designed it for Colab (small memory, automatic device choice) but only ran it on my laptop.

**Q92. Why does the hybrid take twice as long as the Transformer with almost the same parameter count?**
Attention cost grows with the square of the number of tokens: 126 tokens (15,876 pairs) instead of 21 (441 pairs).

---

## Part 7. Metrics and thresholds

**Q93. What is a ROC curve?**
True positive rate (sensitivity) against false positive rate (1 − specificity) for every possible threshold.

**Q94. What is AUROC in one sentence?**
The probability that a randomly chosen positive ECG gets a higher score than a randomly chosen negative one. 0.5 is chance, 1.0 is perfect.

**Q95. Why not accuracy?**
HYP is in 12.4 % of ECGs; always answering "no" gives 87.6 % accuracy and is useless. Accuracy also depends on one chosen threshold.

**Q96. What does "macro" mean?**
Compute the AUROC for each of the 5 classes and take the plain average, so the rare class counts as much as the common one.

**Q97. What would "micro" be, and why not use it?**
Pool all 5 × N decisions into one curve. It is dominated by the frequent classes. Macro is also what PTB-XL papers report.

**Q98. (trap) Is AUROC enough for a rare class?**
Not fully. With few positives, AUROC can look good while precision is poor. That is why I also report F1, precision and recall; the area under the precision-recall curve would be a good addition, and I did not compute it.

**Q99. What are precision, recall and F1?**
Precision: of the predicted positives, how many are right. Recall: of the true positives, how many I found. F1: their harmonic mean.

**Q100. Why do you need thresholds at all?**
AUROC judges scores; a decision ("MI: yes/no") needs a cut-off on the probability.

**Q101. How do you choose the thresholds?**
For each class I try 0.05 to 0.95 in steps of 0.01 and keep the value with the best F1 on the validation fold. Then I apply it unchanged to the test fold.

**Q102. What thresholds did you get for the CNN?**
NORM 0.43, MI 0.35, STTC 0.25, CD 0.56, HYP 0.17.

**Q103. Why is the HYP threshold so low for the CNN?**
HYP is rare, so the model's probabilities for it are generally low; a low cut-off is needed to catch enough positives.

**Q104. (trap) The hybrid's HYP threshold is 0.50 but the CNN's is 0.17. Why so different?**
The models are calibrated differently, and the F1 curve for a rare class is flat and noisy (268 validation positives), so the "best" threshold is unstable. The effect: the hybrid is more cautious on HYP (precision 0.67, recall 0.50) than the CNN (0.60 and 0.60).

**Q105. (trap) Is maximizing F1 the right goal clinically?**
No. F1 treats a missed infarction and a false alarm as equally bad. Clinically I would fix a required sensitivity (say 95 % for MI) and accept the resulting false alarms.

**Q106. What is the per-class result of your best model?**
CNN test AUROC: NORM 0.946, STTC 0.939, MI 0.923, CD 0.922, HYP 0.906. F1: 0.863, 0.770, 0.750, 0.758, 0.602.

**Q107. Which class is easiest and why?**
NORM (0.946). It is the most frequent, and "nothing abnormal" is the clearest pattern.

**Q108. Which is hardest and why?**
HYP for every model (AUROC 0.88 to 0.91, F1 0.56 to 0.60). It is the rarest, co-occurs with other labels in 80 % of cases, and voltage criteria depend on age, sex and body build.

**Q109. Your CNN recall for MI is 0.778. What does that mean in practice?**
At that threshold about 22 % of the ECGs labelled MI are missed. That is far too many for a diagnostic tool, which is one reason this is a prototype.

**Q110. Are your probabilities calibrated?**
I did not check. A predicted 0.8 does not necessarily mean "80 % of such cases are positive". Calibration curves or temperature scaling would be needed before showing probabilities to a doctor.

**Q111. How would you put error bars on 0.927?**
Train several seeds for run-to-run variation: done in plan Step 4/5, CNN 0.925 ± 0.002 over 5 runs. Bootstrapping the test fold (resample ECGs with replacement) would add a confidence interval for the patient sample; I did not do that.

**Q112. What does 0.927 mean in words?**
For a random pair of one positive and one negative ECG, the CNN ranks the positive higher about 93 % of the time, averaged over the five classes.

---

## Part 8. CNN baseline

**Q113. Describe the CNN.**
Four blocks of Conv1d (kernel 7) → BatchNorm → ReLU → MaxPool(2), with channels 12 → 32 → 64 → 128 → 128. Then global average pooling over time, dropout 0.3 and a linear layer to 5 logits.

**Q114. What happens to the time length?**
1000 → 500 → 250 → 125 → 62, halved by each max-pooling layer.

**Q115. What does a 1D convolution do on an ECG?**
It slides a small filter along time and responds wherever the signal matches its pattern. The first layer's filters see all 12 leads over 7 samples (0.07 s).

**Q116. Why kernel size 7?**
At 100 Hz it covers 0.07 s, about the width of a QRS complex. With padding 3 the length is unchanged before pooling.

**Q117. What is the receptive field of the last layer?**
About 106 samples, roughly 1 second, so about one heartbeat. The CNN never sees two distant beats in one feature; the global average then combines them.

**Q118. What does BatchNorm do?**
It normalizes each channel using the batch's mean and variance (and running averages at test time), which stabilizes and speeds up training.

**Q119. Why global average pooling instead of flattening?**
It makes the output independent of *where* in the 10 seconds a pattern occurs and needs no extra parameters. Flattening 128 × 62 values would add many weights and tie features to positions.

**Q120. Where do the 190,757 parameters come from?**
Convolutions: 2,720 + 14,400 + 57,472 + 114,816. BatchNorm: 704. Final linear layer: 645. The last convolution alone is 60 % of the model.

**Q121. What inductive biases does a CNN have?**
Locality (nearby samples belong together) and translation equivariance (a pattern is detected the same way wherever it occurs). Both fit ECGs.

**Q122. Does the CNN overfit?**
Mildly. Training loss falls from 0.34 to 0.20 over 20 epochs while validation AUROC peaks at epoch 12. Early stopping keeps epoch 12.

**Q123. (trap) Why is such a small CNN close to published models with millions of parameters?**
Five broad classes on 100 Hz data is a fairly easy task, so the benchmark is close to saturated around 0.93. The differences between architectures are small compared with label noise.

**Q124. Can the CNN explain its predictions?**
Not with attention. It would need a gradient method such as Grad-CAM, which I did not implement.

---

## Part 9. Patch Transformer

**Q125. Describe the Transformer end to end, with shapes.**
(batch, 12, 1000) → transpose to (batch, 1000, 12) → reshape to (batch, 20, 600) → linear layer to (batch, 20, 128) → prepend [CLS] to get 21 tokens → add positional embeddings → 4 encoder blocks → LayerNorm → take token 0 → linear layer to 5 logits.

**Q126. What is a patch here?**
50 consecutive time steps (0.5 s) of all 12 leads, flattened to 600 numbers. There are 20 non-overlapping patches.

**Q127. Why patches instead of one token per time step?**
Attention cost grows with the square of the token count (1000 tokens would be a million pairs per head), and a single time step has almost no meaning on its own. This is the Vision Transformer idea, also used for time series in PatchTST.

**Q128. What is the patch embedding?**
One linear layer from 600 to 128 numbers, shared by all patches. It is 76,928 of the parameters.

**Q129. Explain self-attention.**
Each token makes a query, a key and a value. The dot product of one token's query with every token's key, after softmax, gives weights; the token's new value is the weighted sum of all values. So every token can pull information from every other token in one step.

**Q130. What is multi-head attention?**
The same mechanism run 4 times in parallel on 32-dimensional pieces (128 / 4), so different heads can attend to different things. The results are concatenated.

**Q131. What is the [CLS] token?**
An extra learnable vector placed in front of the patches. Through attention it collects information from all patches, and its final state is used for classification.

**Q132. Why not average all tokens instead of [CLS]?**
That also works and is common. I used [CLS] because attention rollout from [CLS] gives a direct "which patches fed the decision" reading.

**Q133. Why positional embeddings?**
Attention has no notion of order: shuffling the patches would give the same result. A learnable vector per position (21 of them) is added so the model knows when each patch occurred.

**Q134. Learnable or sinusoidal positions?**
Learnable. The length is fixed at 10 s, so I do not need the extrapolation that sinusoidal encodings offer.

**Q135. What is inside one encoder block?**
`x = x + Attention(LayerNorm(x))`, then `x = x + MLP(LayerNorm(x))`. The MLP is 128 → 256 → 128 with GELU.

**Q136. What does "pre-norm" mean?**
LayerNorm is applied before attention and before the MLP, not after the residual addition. It trains more stably without long warmup. That is also why there is one final LayerNorm before the classification head.

**Q137. Why LayerNorm here but BatchNorm in the CNN?**
LayerNorm normalizes each token on its own, independent of the batch; it is the standard for attention models. BatchNorm works well for convolutions with reasonably large batches.

**Q138. Why residual connections?**
They let the signal and the gradients skip layers, which makes deep stacks trainable. They are also the reason attention rollout adds the identity matrix.

**Q139. Why did you write the encoder block yourself?**
`nn.TransformerEncoderLayer` does not return attention weights. My block calls `nn.MultiheadAttention` with `need_weights=True, average_attn_weights=False` and returns them: shape (batch, 4 heads, 21, 21).

**Q140. Where are the 610,565 parameters?**
Patch embedding 76,928; [CLS] 128; positions 2,688; four blocks of 132,480 each (529,920); final LayerNorm 256; head 645. The encoder blocks are 87 %.

**Q141. How did the Transformer perform?**
Validation 0.900, test 0.890 macro AUROC, macro F1 0.687. It meets the 0.88 target but is clearly below the CNN. With the time-shift augmentation (final version): test 0.911 ± 0.004 over 5 runs, 0.919 as an ensemble.

**Q142. Where does it lose the most?**
MI (0.857 vs 0.923) and CD (0.880 vs 0.922). Both depend on the exact shape of the QRS complex and the ST segment, which is local detail.

**Q143. Why did it lose? Give the mechanism.**
(1) The linear patch embedding must learn every wave shape from scratch for every position inside the patch. (2) Patch boundaries are fixed, so the same beat looks different depending on where it falls. (3) With 17,084 ECGs and no pre-training, 610 k weakly constrained parameters overfit.

**Q144. What is your evidence for overfitting?**
From epoch 6 the training loss keeps falling (0.30 → 0.19) while the validation loss rises (0.32 → 0.37).

**Q145. What did you try to fix it?**
One planned variant: patch size 25 (40 patches of 0.25 s). Validation 0.9051 vs 0.9003, not a meaningful gain, so I moved to the hybrid as the spec said.

**Q146. (trap) One variant is not much tuning. Maybe the Transformer could win with more effort?**
Possibly. I did not tune depth, width, dropout, learning rate or augmentation, and the CNN was not tuned either. My claim is only: with these reasonable default settings and this data size, the CNN is better.

**Q147. What would most likely help the Transformer?**
Self-supervised pre-training (masked patch prediction) on all ECGs, overlapping or smaller patches, data augmentation, or a convolutional stem, which is exactly what the hybrid is.

**Q148. Why do Transformers need more data than CNNs?**
They assume less. A CNN is told that patterns are local and position-independent; a Transformer has to learn that from examples.

**Q149. What is the theoretical advantage of attention for ECGs?**
It can relate distant beats directly, for example irregular rhythm or a change over the recording. My five superclasses are mostly about beat *shape*, so that advantage is not needed much here.

**Q150. Is 20 tokens a long sequence for a Transformer?**
No, it is very short. The model is small and fast (50 s); the problem is the content of each token, not the sequence length.

---

## Part 10. Hybrid CNN + Transformer

**Q151. Describe the hybrid.**
Three of the same conv blocks as the baseline (12 → 32 → 64 → 128 channels) reduce time from 1000 to 125 steps. Each step is a 128-dimensional token. The same Transformer encoder runs on the 125 tokens plus [CLS].

**Q152. How much signal does one hybrid token see?**
A token is spaced 0.08 s from the next, but its receptive field after three conv blocks is about 50 samples, 0.5 s. So neighbouring tokens overlap heavily.

**Q153. How did it perform?**
Test macro AUROC 0.924, macro F1 0.735: +0.033 over the pure Transformer and 0.004 below the CNN. Final version: 0.920 ± 0.002 over 5 runs (CNN 0.925 ± 0.002), 0.929 as an ensemble.

**Q154. What does that tell you?**
The missing ingredient was local feature extraction, not model size: the hybrid has almost the same parameter count as the Transformer (622 k vs 611 k).

**Q155. (trap) So is attention useless here?**
For accuracy on this task, I see no benefit: CNN + global average pooling does as well as CNN + attention. What attention adds is an attention map. On a task that depends on rhythm over time it might add accuracy; I have not tested that.

**Q156. (trap) Is the CNN better than the hybrid?**
I cannot claim it. 0.004 from single runs on 2,158 ECGs is within normal seed-to-seed variation.

**Q157. Why was the hybrid "only if needed" in your plan?**
The plan was to try the pure Transformer first and add complexity only if it underperformed, which it did.

**Q158. If you had to deploy one model, which?**
The CNN if only accuracy and speed matter (3 times fewer parameters). The hybrid if a time-attention map is wanted, with the caveats about its meaning.

---

## Part 11. Explainability

**Q159. What is attention rollout?**
For one ECG: average the 4 heads of each layer, mix with the identity matrix (0.5 each) and renormalize, multiply the matrices of the 4 layers, and read the [CLS] row. The result is one share per patch that sums to 100 %.

**Q160. Why not just plot the last layer's attention?**
Tokens in the last layer are already mixtures of all patches, so last-layer attention does not point to input positions. Rollout traces the flow through all layers.

**Q161. Why add the identity matrix?**
Because of the residual connection, each token keeps its own information in addition to what attention brings in. The identity represents that part.

**Q162. What did the patch Transformer's maps show?**
Almost uniform attention: the strongest 0.5 s window gets 7.7 % on average, against 5 % for perfectly equal attention.

**Q163. Why can't you say it looks at the ST segment?**
A patch is 0.5 s. One patch contains a QRS complex together with its ST segment, so the resolution is too coarse to separate them.

**Q164. What did the hybrid's maps show?**
Narrow bands locked to every heartbeat, on and around the QRS complex. The correlation between attention and signal energy is +0.50 (positive in 89 % of test ECGs), against +0.19 for the patch Transformer.

**Q165. For which class do the maps make medical sense?**
CD: the bands sit on the wide QRS complexes, and conduction disturbances are diagnosed from QRS width and shape.

**Q166. And for MI?**
The bands are also on the QRS, not on the ST segment. Abnormal Q waves are a real sign of old infarction, so it is plausible, but I cannot claim the model learned ST elevation.

**Q167. (trap) Can we trust these maps?**
Only as a sanity check. Attention shows where information flows, not what caused the output; rollout ignores the MLP layers; and wrong predictions have maps that look just like correct ones.

**Q168. Give a concrete failure of the attention map.**
In `attention_MI_11238.png` the most attended window (9.5 to 10.0 s) is a noise artifact at the end of the recording, although the MI prediction (0.99) is correct.

**Q169. Why did you compute statistics over the whole test fold?**
So the conclusion does not rest on a few hand-picked plots. Anyone can find one nice-looking example.

**Q170. Is there a position bias?**
No. Averaged over the test fold, every window position gets about 5 %.

**Q171. What can your maps not tell at all?**
Which *lead* mattered. Tokens mix all 12 leads, so the attention is over time only.

**Q172. How would you test whether the maps are faithful?**
A deletion test: mask the most-attended windows and see whether the prediction drops more than when masking random windows. I did not do this; it would be my first follow-up.

**Q173. What other explanation methods exist?**
Gradient-based ones (Grad-CAM, integrated gradients, saliency maps) and perturbation-based ones (occlusion, SHAP). They work for the CNN too and would be a useful cross-check.

**Q174. Why does the hybrid correlate with signal energy? Is that good?**
QRS complexes are the highest-energy parts, and they carry most of the diagnostic shape information, so some correlation is expected. But it also means the map might partly just be "where the big spikes are".

---

## Part 12. LLM report

**Q175. What does the LLM receive?**
A small JSON: age, sex, the 5 probabilities, the 5 thresholds, the predicted classes with a confidence word, the decision as a sentence, and the top 3 attended 0.5 s windows. It never sees the ECG.

**Q176. Which model, and why?**
Qwen2.5-1.5B-Instruct, an open model from Alibaba. It is free, runs on my laptop GPU (about 3 GB, about 3 s per report) and needs no API key, so no patient data leaves the machine.

**Q177. What is the LLM's job, precisely?**
To rephrase the classifier's output in plain language. It does not diagnose and adds no medical knowledge.

**Q178. What are the prompt rules?**
Plain language, one paragraph of 3 to 5 sentences, state the decision and confidence, name the time windows, use only the given information, end with "This is an AI research prototype, not a medical diagnosis."

**Q179. What is hallucination and did you see it?**
A language model stating things that are not in its input. Yes: early drafts wrote "indicates a severe heart attack", "suggesting possible arrhythmia", and called an ECG with no predicted class "normal".

**Q180. How do you stop it?**
Three things: the decision is spelled out in the input so the model need not infer it; the prompt contains one worked example; and every text is checked by code before it is accepted.

**Q181. What do the code checks test?**
(1) Ends with the disclaimer. (2) One paragraph, 3 to 5 sentences. (3) Every number appears in the inputs. (4) Every predicted class is named. (5) At least one attended window is named. (6) Confidence words match the inputs. (7) No interpretation wording from a short list ("suggest", "should", "severe", "heart attack", "abnormal" …).

**Q182. What happens when a check fails?**
The text is thrown away and a fixed template with the same facts is used. The source ("LLM, passed the checks" or "template, reason …") is stored with every report.

**Q183. How often does the LLM pass?**
91 of 100 random validation ECGs. The 9 failures: too many sentences or a list (5), a number not in the inputs (2), "high" confidence for a moderate prediction (2).

**Q184. (trap) Does passing the checks mean the report is correct?**
No. The checks catch broken rules. A false sentence without numbers or listed words would pass, and accepted text can be clumsy.

**Q185. (trap) If a template is always correct, why use an LLM at all?**
For this narrow task the template is safer and nearly as readable; that is an honest finding. The LLM becomes more useful when the output must adapt, for example other languages, different audiences, or answering follow-up questions. The spec asked for it, and I learned how much guarding it needs.

**Q186. How do "high / moderate / low" confidence get decided?**
By fixed cut-offs on the probability in code (≥ 0.8 high, ≥ 0.5 moderate, below that low), not by the LLM.

**Q187. (trap) Are those cut-offs justified?**
No, they are my arbitrary choice, and the probabilities are not calibrated. "High confidence" is a wording aid, not a statistical statement.

**Q188. Why greedy decoding?**
`do_sample=False` always takes the most likely next token, so the same input gives the same report. Reproducibility matters more than variety here.

**Q189. Did you tune the prompt on the test fold?**
The prompt and checks were developed on validation ECGs. Two checks were added after I saw two flawed reports among the five test examples; no classification metric is affected.

**Q190. Why does the report use the hybrid and not the best model?**
The report needs attended time windows, and the CNN has no attention. The hybrid is practically as accurate.

**Q191. What about the Claude option in the code?**
`provider: anthropic` exists and reads the key from an environment variable, but I have no API key and that path has never been run. I do not claim it works.

**Q192. Would a bigger LLM fix the problems?**
It would follow instructions better, but I would keep the code checks. Rules that code can check should be checked by code.

---

## Part 13. Autoencoder anomaly detection (bonus)

**Q193. What question does the autoencoder answer?**
"Does this ECG look unusual?", without using disease labels. It is a different task from classification.

**Q194. How does it work?**
An encoder compresses the ECG from 12,000 numbers to 1,000 (125 steps × 8 channels); a decoder rebuilds it. It is trained with MSE on the 7,243 normal training ECGs only. The anomaly score is the reconstruction error.

**Q195. Why should abnormal ECGs get a higher error?**
The model only learned to rebuild normal patterns, so shapes it never saw should be rebuilt worse.

**Q196. What is the result?**
Test AUROC 0.755 for normal (912 ECGs) versus abnormal (1,246). By class: HYP 0.873, CD 0.816, MI 0.773, STTC 0.750.

**Q197. Is 0.755 good?**
Moderate. It beats chance and a trivial "signal energy" score (0.612), but the supervised CNN reaches 0.939 on the same question.

**Q198. Why so much weaker than the classifier?**
The classifier saw thousands of labelled abnormal ECGs. The autoencoder also rebuilds abnormal ECGs fairly well, because they consist of the same P, QRS and T waves.

**Q199. (trap) HYP is the hardest class for the classifiers but the easiest here. Why?**
Different tasks. The classifier must tell HYP apart from the diseases it co-occurs with. The autoencoder only needs "not normal", and a squared error grows with large voltages, which is what hypertrophy produces. That is my explanation; I did not test it directly.

**Q200. Why the energy baseline?**
To check that the autoencoder is not just measuring amplitude. Energy alone gives 0.612, the autoencoder 0.755, so it learned something about shape too.

**Q201. What is the bottleneck and how did you choose its size?**
The narrow middle layer that forces compression (12× here). I chose 8 channels in advance and did not tune it. Too wide and it copies everything; too narrow and it cannot rebuild even normal ECGs.

**Q202. Give an example of the detector being "wrong" in an interesting way.**
The highest score on the test fold is ECG 11124, labelled normal, with an electrode artifact of about 13 mV in V6. The detector flags unusual *recordings*, not disease.

**Q203. Where would anomaly detection be useful then?**
As a quality filter for bad recordings, or to flag rare conditions that have too few labels to train a classifier.

**Q204. How did early stopping work without labels?**
On the reconstruction loss of the normal validation ECGs. Training ran all 50 epochs (best epoch 46), so it had not fully converged.

---

## Part 14. Website and engineering

**Q205. What is the test website?**
A local Gradio page (`python -m src.app`). I pick one of the 2,158 test ECGs and it shows the probabilities with thresholds and true labels, the attention figure, the report and its source, and the exact inputs of the report generator.

**Q206. Is it online?**
No, it runs on my laptop only. Nothing is uploaded.

**Q207. Can I upload my own ECG?**
Not yet. It would need the same preprocessing (100 Hz, 12 leads in the same order, filter, standardization with the saved training statistics) and I have not built the upload.

**Q208. How is the code organized?**
One file per step in `src/` (data, preprocess, dataset, models, train, evaluate, explain, llm_report, anomaly, app), one YAML config per run, results in `results/<run>/`, figures in `figures/`. About 2,100 lines of Python.

**Q209. Why config files?**
Every run's settings are in one readable file and are copied into its results folder, so I can always see how a number was produced.

**Q210. Why plain PyTorch and no Lightning or similar?**
So that every line of the training loop is visible and I can explain it.

**Q211. What is saved for each run?**
`config.yaml`, `history.csv` (per epoch), `best.pt` (weights), `metrics.json`, the predicted probabilities, and a row in `results/summary.csv`.

**Q212. What is not in the Git repository and why?**
The data (large, and has its own licence), the model checkpoints, and the virtual environment. Everything can be regenerated with the commands in the README.

**Q213. (trap) Did you write all of this code yourself?**
Answer this honestly, in my own words. The commit history shows that an AI assistant (Claude) co-authored the code. What I can and should show is that I understand every file: be ready to open any of them and explain it line by line.

---

## Part 15. Code walk-through (be ready to open the file)

**Q214. In `dataset.py`, why `x.transpose(0, 2, 1)`?**
The cache stores (N, 1000, 12) = (ECG, time, lead). `Conv1d` expects (batch, channels, length), so the last two axes are swapped to (N, 12, 1000).

**Q215. In `transformer.py`, how does `reshape(batch, 20, -1)` create patches?**
After `transpose(1, 2)` the tensor is (batch, 1000, 12) with time first. Reshaping to 20 groups puts 50 consecutive time steps × 12 leads = 600 values into each group.

**Q216. What would go wrong if you reshaped without the transpose?**
From (batch, 12, 1000), a reshape to (batch, 20, 600) would cut along the lead axis instead of time: each "patch" would be a slice of one or two leads, not a time window. No error would be raised, only bad results. This is the "input shape order" bug the spec warns about.

**Q217. What does `self.cls_token.expand(batch, -1, -1)` do?**
It repeats the single learnable [CLS] vector for every ECG in the batch without copying memory.

**Q218. What does `self.norm(x)[:, 0]` select?**
After the final LayerNorm, token 0 of every ECG, which is the [CLS] token: shape (batch, 128).

**Q219. Why `model.eval()` and `torch.no_grad()` during evaluation?**
`eval()` switches off dropout and makes BatchNorm use its running statistics. `no_grad()` skips gradient bookkeeping, which saves memory and time.

**Q220. In `train.py`, what does `scaler.unscale_(optimizer)` do before clipping?**
With mixed precision the gradients are scaled up. They must be scaled back first so that the clipping threshold of 1.0 applies to the real gradients.

**Q221. Why is `optimizer.zero_grad()` needed?**
PyTorch adds gradients up across `backward()` calls. Without resetting, each step would use the sum of all previous gradients.

**Q222. In `evaluate.py`, what does `roc_auc_score(labels, probs, average=None)` return?**
One AUROC per class (5 values). I average them myself to get the macro AUROC.

**Q223. In `explain.py`, what does `rollout = a @ rollout` do?**
Matrix multiplication: it chains this layer's (residual-adjusted) attention with the product of the earlier layers, accumulating the information flow from input to the current layer.

**Q224. In `preprocess.py`, what does `axis=-2` in `filtfilt` mean?**
Filter along the second-to-last axis, which is time in (…, time, leads).

**Q225. Where exactly is the guarantee that normalization uses train only?**
`compute_norm_stats` is called with the training-fold slice only and saves `norm_stats.npz`; `load_splits` applies those saved numbers to all three splits.

---

## Part 16. Limitations and critical questions

**Q226. List your main limitations.**
One run per model and no confidence intervals; the main model lost to the baseline; attention maps are weak evidence and say nothing about leads; 5 broad classes, 100 Hz, one dataset, no external validation; uncalibrated probabilities and modest F1 on HYP; a small LLM that needs guarding.

**Q227. (trap) Will this work on ECGs from a Thai hospital?**
Unknown, and probably worse. The data is from one German institution, recorded decades ago on specific devices. Different devices, populations and labelling habits cause distribution shift. It would need external validation.

**Q228. What happens to performance on old or young patients, or by sex?**
I did not analyse subgroups. It is an important fairness check, and the metadata (age, sex) to do it is already cached.

**Q229. What about label noise?**
About a third of the training labels were not validated by a human, and cardiologists disagree with each other. That puts a ceiling on achievable AUROC, which is one reason models cluster around 0.93.

**Q230. What are the ethical risks?**
Over-trust in a prototype, missed infarctions (recall 0.70 to 0.78 for MI), plausible-sounding LLM text, and explanations that look convincing but are not verified. Hence the disclaimer and the local-only design.

**Q231. Is PTB-XL data private?**
It is public and anonymized (ages above 89 are masked). I still keep everything local and do not send ECG-derived data to an external API.

**Q232. What is the weakest part of your project?**
Statistical evidence: every comparison rests on one seed. Second weakest: the explainability, which I could only assess by eye and by one correlation.

---

## Part 17. The bigger project

**Q233. What from this trial carries over to a bigger project?**
The pipeline skeleton (cached data, patient-wise splits, config-driven runs, validation-only decisions, saved metrics), and the lessons: start with a strong simple baseline, expect Transformers to need pre-training, and treat explanations and LLM text as things to be tested, not trusted.

**Q234. What would you do differently from day one?**
Run several seeds from the start, add bootstrap confidence intervals to the evaluation script, write the faithfulness test for explanations before drawing conclusions, and keep a notebook of every decision and why.

**Q235. How would you make the Transformer competitive at larger scale?**
Self-supervised pre-training on unlabeled ECGs (masked patch prediction), then fine-tuning; 500 Hz input with a convolutional stem; augmentation; and more labelled data from other datasets (for example Chapman, Georgia, CODE).

**Q236. How would you scale to all 44 diagnostic statements?**
Same multi-label setup with more outputs, but the rare classes need attention: class-balanced sampling or focal loss, per-class evaluation with precision-recall curves, and using the label hierarchy.

---

## Part 18. Rapid-fire definitions (answer each in one sentence)

- **Logit:** the raw model output before the sigmoid.
- **Sigmoid:** squashes a number into (0, 1); used once per class.
- **Epoch:** one full pass over the training set.
- **Batch:** the group of examples used for one weight update (64 here).
- **Overfitting:** training performance keeps improving while validation performance gets worse.
- **Inductive bias:** an assumption built into the architecture (e.g. locality in a CNN).
- **Token:** one element of the sequence a Transformer processes (a patch here).
- **Embedding:** a learned vector that represents an input piece.
- **Receptive field:** how much of the input one output unit can see.
- **Stride:** the step size of a convolution or pooling window.
- **Hyperparameter:** a setting chosen by me, not learned (learning rate, patch size).
- **Checkpoint:** saved model weights (`best.pt`).
- **Sensitivity / recall:** share of true positives that are found.
- **Specificity:** share of true negatives correctly rejected.
- **Calibration:** whether a predicted 0.8 is right about 80 % of the time.
- **Bootstrap:** resampling the data with replacement to estimate uncertainty.
- **Zero-phase filter:** a filter that does not shift features in time.
- **Self-supervised learning:** learning from the data itself without labels (e.g. predicting masked patches).
- **Distribution shift:** test data that differs systematically from training data.
- **Greedy decoding:** always choosing the most likely next token.

---

## Part 19. Questions only I can answer (prepare my own words)

1. Why did you choose this topic, and why do you want to do the bigger project?
2. What did you personally find hardest to understand, and how did you resolve it?
3. Which result surprised you most?
4. What is one thing in your code you would be embarrassed to show, and how would you fix it?
5. How did you use AI tools, and how did you verify what they produced?
6. If your result contradicted a published paper, what would you check first? (Suggested order: label mapping, split, normalization, input shape order.)
7. What do you expect to be the main risk of the bigger project, and how will you reduce it?
8. What would you need from your supervisor (data, compute, medical advice) to do it well?
