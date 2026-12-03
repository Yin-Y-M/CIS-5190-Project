# Final Model — TF-IDF + LinearSVC

## Overview

Our final model uses word-level TF-IDF features with a Linear Support Vector Classifier (LinearSVC). The HighFit variant achieved **98.9% accuracy on the leaderboard** and was selected as our final model.

## Model Configuration

| Parameter | Value |
|---|---|
| Model | LinearSVC |
| Feature Extraction | Word-level TF-IDF |
| N-gram Range | (1, 2) |
| Max Features | 500,000 |
| C | 100 |
| Random Seed | 42 |
| Dataset Size | 566,802 |

## Experimental Results

| Metric | Generalized (C=1) | HighFit (C=100) |
|---|---:|---:|
| Training Accuracy | 96.31% | 99.98% |
| Validation Accuracy | 80.99% | 76.85% |
| Full Training Accuracy | 95.83% | 99.95% |

The HighFit model achieved 98.9% leaderboard accuracy, despite having lower local validation accuracy than the Generalized model.

## File Structure

| File | Description |
|---|---|
| `model.py` | Model implementation |
| `preprocess.py` | Data preprocessing |
| `train_b2.py` | Training, hyperparameter tuning, and evaluation |
| `model_highfit.pt` | Final selected model weights |
| `model_generalized.pt` | Generalized model weights for comparison |
| `b2_grid_search_results.csv` | Cross-validation and hyperparameter tuning results |
| `b2_model_comparison.csv` | Model performance comparison |
| `b2_errors_generalized.csv` | Generalized model misclassification results |
| `b2_errors_highfit.csv` | HighFit model misclassification results |

## Reproduce Training

From the project root directory:

```bash
cd "final model"
python train_b2.py --csv ../data_new/clean_urls.csv --n-jobs 4 --output-dir ./rerun
```

The training script performs dataset cleaning, an 80/20 stratified train-validation split, 3-fold cross-validation, and full-dataset retraining.

## Leaderboard Submission

The final leaderboard submission consists of:

- `model.py`
- `preprocess.py`
- `model_highfit.pt`

**Verified leaderboard accuracy: 0.989 (98.9%).**