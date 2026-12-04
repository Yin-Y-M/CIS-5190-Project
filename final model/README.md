# Final Model — TF-IDF + LinearSVC

## Overview

Our final model uses word-level TF-IDF features with a Linear Support Vector Classifier (LinearSVC). The HighFit variant achieved **98.99% accuracy on the leaderboard** and was selected as our final model.

## Model Configuration

| Parameter | Value |
|---|---|
| Model | LinearSVC |
| Feature Extraction | Word-level TF-IDF |
| N-gram Range | (1, 2) |
| Max Features | 500,000 |
| Actual Vocabulary Size | 479,892 |
| Minimum Document Frequency | 2 |
| C | 100 |
| Random Seed | 42 |
| Dataset Size | 477,392 |
| Training Samples | 381,913 |
| Validation Samples | 95,479 |

## Experimental Results

| Metric | Generalized (C=1) | HighFit (C=100) |
|---|---:|---:|
| Mean Cross-Validation Accuracy | 80.71% | 76.70% |
| Training Accuracy | 96.40% | 99.97% |
| Validation Accuracy | 81.44% | 77.68% |
| Generalization Gap | 14.96 pp | 22.29 pp |
| Full Training Accuracy | 96.39% | 99.97% |
| Full Training Time | 18.47s | 39.93s |
| Model Size | 39.63 MiB | 39.63 MiB |

The HighFit model achieved 98.99% leaderboard accuracy, despite having lower local validation accuracy than the Generalized model.

Full training accuracy is measured on the same dataset used for full-dataset retraining and is not an independent evaluation metric.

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

From the repository root:

```bash
cd "final model"
python train_b2.py --csv ../data_new/clean_urls.csv --n-jobs 4
```

The training script performs dataset cleaning, an 80/20 stratified train-validation split, 3-fold cross-validation, and full-dataset retraining.

**Note:** Running the training script will overwrite the existing model weights and experiment results.

## Leaderboard Submission

The final leaderboard submission consists of:

- `model.py`
- `preprocess.py`
- `model_highfit.pt`

**Verified leaderboard accuracy: 0.9899 (98.99%).**