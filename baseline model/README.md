# Baseline Models — CIS 5190 Project B

This folder contains baseline models for classifying news headlines as **FoxNews** or **NBC**.

The shared evaluator, `eval_project_b.py`, is located two directories above each model folder.

## B1 — TF-IDF + Logistic Regression

**Folder:** `TF-IDF+LR/`

**Files:**
- `preprocess.py` — Converts URLs to headline text and extracts training labels; based on the instructor's preprocessing.
- `model.py` — Defines the classifier and implements inference for the leaderboard.
- `train_b1.py` — Loads data, deduplicates, splits for validation, trains, evaluates, and exports the final model.
- `model.pt` — Trained PyTorch-compatible state dictionary.
- `url_train.csv` — Starter training URLs.

### How to run

Open a terminal in `baseline model/TF-IDF+LR/`.

**Train (generates/overwrites `model.pt`):**

```bash
python train_b1.py
```

**Test using the instructor's evaluator:**

```bash
python ../../eval_project_b.py --model model.py --preprocess preprocess.py --weights model.pt --csv url_train.csv
```

### Current results

- Held-out validation accuracy (80/20 split, seed 42): **76.87%**.
- Full-training-CSV evaluator accuracy: **92.02%** (0.920208).

**Important:** The full-CSV score includes examples used for training and is **not** an unbiased generalization estimate. Use held-out validation results for internal model comparisons.

## Future baselines

When adding another model, create a separate subfolder under `baseline model/`, then document its training command, evaluation command, configuration, and validation results here.

## Leaderboard submission

For each model, submit **`model.py`**, **`preprocess.py`**, and **`model.pt`**. The training script is for local use and is not one of the three leaderboard submission files.
