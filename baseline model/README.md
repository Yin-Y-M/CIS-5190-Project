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
- `model_tuned.pt` — Trained checkpoint with the best Grid Search parameters.
- `b1_errors.csv` — Misclassified validation examples for error analysis.
- `b1_grid_search_results.csv` — Hyperparameter tuning results.
- `url_train.csv` — Starter training URLs.

### How to run

**Training (with Grid Search):**

```bash
python train_b1.py --output model_tuned.pt
```

**Test using the instructor's evaluator:**

```bash
python ../../eval_project_b.py --model model.py --preprocess preprocess.py --weights model_tuned.pt --csv url_train.csv
```

### Results and Experiments

#### Initial Baseline
- TF-IDF: Word Unigrams + Bigrams
- Hyperparameters: `min_df=2`, `C=1.0`
- Training Accuracy: 92.67%
- Held-out Validation Accuracy: 76.87%
- Full-training-CSV evaluator accuracy: 92.02%
  (not an unbiased generalization estimate)

#### Error Analysis
- Generalization Gap: 15.79 percentage points
- 216 misclassified validation headlines
- NBC headlines were more frequently misclassified as FoxNews.

#### Hyperparameter Tuning
- Method: GridSearchCV with 5-fold Stratified Cross-validation
- Search space: `min_df ∈ {1, 2, 3}`,
  `C ∈ {0.1, 0.3, 1, 3, 10}`
- Total: 15 configurations, 75 CV fits
- Best Parameters: `min_df=3`, `C=1.0`
- Best Mean CV Accuracy: 76.98%
- Held-out Validation Accuracy: 76.87%
- Generalization Gap: 13.81 percentage points
- Checkpoint: `model_tuned.pt`
- Full results: `b1_grid_search_results.csv`

#### Conclusion
Hyperparameter tuning reduced model complexity and the training-validation gap, but did not improve held-out validation accuracy. Further improvements may require additional data or alternative models.

**Note:** Full-training-CSV accuracy includes training examples and should not be used for model selection.

## Future baselines

When adding another model, create a separate subfolder under `baseline model/`, then document its training command, evaluation command, configuration, and validation results here.

## Leaderboard submission

For each model, submit **`model.py`**, **`preprocess.py`**, and **`model.pt`**. The training script is for local use and is not one of the three leaderboard submission files.

If submitting the tuned model, rename `model_tuned.pt` to `model.pt` before uploading, while keeping the original checkpoint as a backup.
