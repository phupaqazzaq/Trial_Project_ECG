# ECG Disease Prediction: Patch Transformer + LLM Report

Trial project (Natdanai, MUICT). Predicts 5 diagnostic superclasses from 12-lead ECGs (PTB-XL), compares a 1D-CNN, a patch Transformer and a hybrid CNN + Transformer, explains predictions with attention maps, and writes a short plain-language report.

## Results (official PTB-XL test fold)

Final evaluation (plan Step 5): every choice between versions was made on the validation fold, then each model's 5 training runs (seeds 42, 1, 2, 3, 4) were scored on the test fold. Nothing was tuned on the test fold. To be precise: the seed-42 CNN and hybrid runs had already been scored on it in v1 (they give the same numbers again), and the v1 test gap of the original Transformer is what started the improvement plan.

| Model | Parameters | Macro AUROC, 5 runs (mean ± std) | 5-seed ensemble | Macro F1 (ensemble) |
|---|---|---|---|---|
| 1D-CNN (baseline) | 190,757 | **0.9254 ± 0.0017** | **0.9309** | 0.759 |
| Hybrid CNN + Transformer | 622,117 | 0.9201 ± 0.0024 | 0.9294 | 0.758 |
| Patch Transformer + time shift | 610,565 | 0.9109 ± 0.0043 | 0.9186 | 0.742 |
| *Patch Transformer, original (v1, one run)* | 610,565 | 0.8901 | | 0.687 |

With a recall-first threshold (find ≥ 90 % of each disease on validation), the CNN ensemble misses 201 instead of 490 diseases on the test fold, at 1,377 instead of 421 false alarms. Full table with per-class AUROC, sensitivity and specificity: [results/final_table.md](results/final_table.md). Published deep models reach about 0.93.

![Model comparison](figures/model_comparison.png)

**Bonus: anomaly detection.** A convolutional autoencoder (32,980 parameters) trained on normal ECGs only, with the reconstruction error as anomaly score, separates normal from abnormal test ECGs with AUROC **0.755**. For reference: signal energy alone gives 0.612, and the supervised CNN gives 0.939 on the same question.

![Anomaly scores](figures/anomaly_score_histogram.png)

## Setup

Python 3.10+ is required.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate

# PyTorch: pick the command for your system from https://pytorch.org/get-started/locally/
# Example for an NVIDIA GPU (CUDA 12.6):
pip install torch --index-url https://download.pytorch.org/whl/cu126

pip install numpy pandas scipy scikit-learn wfdb matplotlib tqdm pyyaml jupyter
pip install transformers gradio      # report with the free local Qwen model + test website
pip install anthropic                # only if you want Claude to write the reports instead
```

The device is chosen automatically: CUDA → MPS (Apple) → CPU. On Google Colab, PyTorch is already installed; run only the last `pip install` line.

## Data

PTB-XL v1.0.3 (open access): https://physionet.org/content/ptb-xl/1.0.3/

```bash
wget -r -N -c -np -nH --cut-dirs=3 -P data/ptb-xl https://physionet.org/files/ptb-xl/1.0.3/
```

Or download the zip from the PhysioNet page and unzip it so that these exist:

```
data/ptb-xl/ptbxl_database.csv
data/ptb-xl/scp_statements.csv
data/ptb-xl/records100/
```

Only the 100 Hz records (`records100`) are needed. `data/` is not committed to git.

## How to run each step

Run everything from the project root.

| Step | Command | Main outputs |
|---|---|---|
| 1. Load data, build labels, cache | `python -m src.data` | `data/cache/*.npy`, `figures/class_distribution.png`, `figures/example_ecgs.png`, `results/class_counts.csv` |
| 2. Filter + normalization stats | `python -m src.preprocess` | `data/cache/X_filtered.npy`, `data/cache/norm_stats.npz`, `figures/preprocessing_before_after.png` |
| 2b. Check a batch | `python -m src.dataset` | prints batch shapes |
| 3. Train CNN baseline | `python -m src.train --config configs/cnn.yaml` | `results/cnn/`, `figures/training_curves_cnn.png` |
| 4. Train patch Transformer | `python -m src.train --config configs/transformer.yaml` | `results/transformer/` |
| 5. Train hybrid | `python -m src.train --config configs/hybrid.yaml` | `results/hybrid/` |
| 6. Attention maps | `python -m src.explain --run transformer` | `figures/attention_*.png` |
| 6b. Attention maps for the hybrid | `python -m src.explain --run hybrid --prefix attention_hybrid` | `figures/attention_hybrid_*.png` |
| 7. Reports | `python -m src.llm_report --config configs/llm.yaml` | `results/llm_reports.md` |
| 7b. How often does the LLM text pass the checks? | `python -m src.llm_report --check-val 100` | `results/llm_check.json` |
| 7c. Test website | `python -m src.app` | opens http://127.0.0.1:7860 |
| 8. Final table, ROC curves, comparison chart, confusion matrices | done by step 15 below (plan Step 5) | see step 15 |
| 9. Bonus: autoencoder anomaly detection | `python -m src.anomaly --config configs/autoencoder.yaml` | `results/autoencoder/`, `figures/anomaly_score_histogram.png`, `figures/anomaly_reconstruction_examples.png` |
| 10. Presentation | open `notebooks/presentation.ipynb` | loads saved results, no training |
| 11. Learning curve (plan Step 1) | `python -m src.train --config configs/lc_cnn_10.yaml --no-test` for each `configs/lc_*.yaml`, then `python -m src.learning_curve` | `results/lc_*/`, `results/learning_curve.csv`, `figures/learning_curve.png` |
| 12. Overfitting fixes (plan Step 2) | `python -m src.train --config configs/aug_transformer.yaml --no-test` for each `configs/aug_*.yaml` and `configs/reg_*.yaml`, then `python -m src.compare_variants` | `results/aug_*/`, `results/reg_*/`, `results/step2_comparison.csv`, `figures/step2_val_loss.png` |
| 13. Recall-first thresholds (plan Step 3) | `python -m src.threshold_rules` (reads saved `val_probs.npy`, no training) | `results/step3_threshold_rules.csv`, `results/step3_summary.csv`, `results/step3_thresholds.json`, `figures/step3_threshold_rules.png` |
| 14. Several seeds (plan Step 4) | `python -m src.train --config configs/seeds/cnn_s1.yaml --no-test` for each `configs/seeds/*.yaml`, then `python -m src.seeds` | `results/<model>_s<seed>/`, `results/step4_seed_runs.csv`, `results/step4_seed_summary.csv`, `figures/step4_seeds.png` |
| 15. Final test evaluation (plan Step 5) | `python -m src.final_eval`, then `python -m src.confusion` (its default is the three ensembles) | `results/final_table.md`, `results/final_runs.csv`, `results/final_ensembles.csv`, `results/ensemble_*/`, `figures/model_comparison.png`, `figures/roc_curves.png`, `figures/confusion_matrices.png` |

Notes:
- Each training run writes `results/<run>/`: `config.yaml`, `history.csv`, `best.pt` (not committed), `metrics.json`, and adds a row to `results/summary.csv`.
- Step 9 uses the CNN's saved test predictions for its reference number, so run it after step 3.
- Add `--no-test` to a training command for experiments. It reports validation numbers only, so the test fold (fold 10) is never used to choose between variants. The experiment configs `configs/cnn_posweight.yaml` and `configs/transformer_patch25.yaml` were run this way.
- The seed is 42 everywhere, except the extra runs of plan Step 4 (`configs/seeds/`, seeds 1–4).
- Only step 15 writes the final table and figures. The v1 versions (one seed-42 run per model) can still be made with `python -m src.evaluate --final-table cnn transformer hybrid` (writes `results/final_table_v1.md`) and `python -m src.confusion --runs cnn transformer hybrid`; the second one overwrites the confusion files, so run step 15's confusion command again afterwards.

### LLM report

`configs/llm.yaml` chooses who writes the report (`provider`):

- `qwen` (default): **Qwen2.5-1.5B-Instruct**, a free open model that runs on your own computer. No account and no API key. The first run downloads it once from Hugging Face (about 3 GB); it needs about 3 GB of GPU memory and takes about 3 s per report (it also runs on CPU, more slowly).
- `anthropic`: Claude through the API. Set the environment variable `ANTHROPIC_API_KEY` (never put the key in the code). This path has not been run yet.
- anything else: a fixed template, no LLM.

Every LLM text is checked by code (disclaimer, 3–5 sentences, only numbers from the inputs, predicted classes and a time window named, correct confidence words, no interpretation wording). If the LLM is unavailable or a check fails, the template is used, so the pipeline always runs. On 100 validation ECGs, 91 Qwen reports passed the checks. Of the 5 example reports in this repository, 4 are written by Qwen and 1 by the template.

### Test website

```bash
python -m src.app
```

A local Gradio page (http://127.0.0.1:7860, nothing is uploaded). Pick one of the 2,158 test ECGs or press "Random ECG" to see the probabilities with thresholds and true labels, the attention figure, the report, and the exact inputs the report generator received. Steps 1, 2 and 5 must have been run first, because the page loads the cached data and the trained hybrid model.

## Project structure

```
configs/        one YAML file per training run + llm.yaml
src/
  data.py         loading, label mapping, fold split, caching, exploration figures
  preprocess.py   bandpass filter + standardization (train statistics only)
  dataset.py      PyTorch Dataset / DataLoaders
  models/         cnn.py, transformer.py (own encoder block), hybrid.py, autoencoder.py
  train.py        training loop, early stopping, checkpointing, logging
  evaluate.py     AUROC, threshold tuning on validation, F1, result tables
  confusion.py    TP / FP / FN / TN per class and model on the test fold (from saved predictions)
  explain.py      attention rollout, attention plots, ROC curves, comparison chart
  llm_report.py   plain-language report (local Qwen or Claude API, automatic checks, template fallback)
  app.py          local test website (Gradio)
  anomaly.py      bonus: autoencoder trained on normal ECGs, anomaly scores, figures
  learning_curve.py  validation AUROC vs. number of training ECGs (train_fraction runs)
  augment.py      training-only augmentation: amplitude scaling, noise, time shift
  compare_variants.py  Step 2 runs vs. their baselines (validation only)
  threshold_rules.py  Step 3: F1 / F2 / recall-target thresholds, sensitivity and specificity (validation only)
  seeds.py        Step 4: mean ± std over 5 seeds and seed ensembles (validation only)
  final_eval.py   Step 5: test fold once for all seed runs, ensembles, both threshold rules
  utils.py        seeds, device, parameter count
notebooks/      presentation.ipynb
results/        metrics, tables, example reports
figures/        PNGs for slides
docs/
  explanations.md   study notes, one entry per milestone
  qa_prep.md        15 likely questions with answers
  mock_questions.md 236 mock oral-exam questions with short answers
  plan_next_steps.md  plan after v1 (learning curve, overfitting, thresholds, seeds)
```

## Disclaimer

This is an AI research prototype, not a medical diagnosis tool.
