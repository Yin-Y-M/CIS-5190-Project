# CIS 5190 Project B — News Source Classification

Group project for **CIS 5190: Applied Machine Learning (Fall 2026)** at the University of Pennsylvania.

## Overview

This project aims to classify news headlines as originating from **Fox News** or **NBC News** using only the headline portion of each article URL. Publisher domains, section information, and words containing digits are removed from the evaluation inputs.

Our work includes large-scale data collection, data cleaning and deduplication, feature engineering, model development, hyperparameter tuning, and performance evaluation.

Our final model, **Word TF-IDF + LinearSVC**, achieved **98.99% accuracy on the leaderboard**.

## Final Results

| Metric | Result |
|---|---:|
| Instructor Baseline Leaderboard Accuracy | 75.50% |
| Final Model Leaderboard Accuracy | **98.99%** |
| Absolute Improvement | **+23.49 percentage points** |
| Final Training Dataset Size | 477,392 |
| Full Training Accuracy | 99.97% |

## Repository Structure

```text
CIS-5190-Project/
├── baseline model/       # Baseline and classical ML experiments
├── data/                 # Initial dataset and collected URLs
├── data_analysis/        # Dataset analysis and comparison
├── data_new/             # Expanded dataset and cleaning pipeline
├── data_processing/      # Initial data processing pipeline
├── data_split_check/     # Dataset overlap and split analysis
├── final model/          # Final model, weights, and experiment results
├── scripts/              # Initial data collection scripts
├── scripts_more_data/    # Extended data collection scripts
├── template/             # Instructor-provided templates
├── textcnn/              # TextCNN experiments
├── .gitignore
├── eval_project_b.py     # Instructor-provided evaluation script
└── README.md
```

Additional implementation details and experiment results are available in the corresponding subdirectories.

## Dataset

The training dataset combines the instructor-provided URLs with additional articles collected from Fox News and NBC News.

The data processing pipeline includes URL extraction, headline preprocessing, duplicate removal, and conflicting-label removal.

The final dataset used for model training contains **477,392 unique labeled headlines**:

| News Source | Samples |
|---|---:|
| Fox News | 313,116 |
| NBC News | 164,276 |
| **Total** | **477,392** |

The cleaned dataset used by the final training pipeline is located at `data_new/clean_urls.csv`.

## Model Experiments

We explored multiple approaches to news source classification, including:

- Instructor-provided neural network baseline
- TF-IDF + Logistic Regression
- TF-IDF + LinearSVC
- Character-level TF-IDF + LinearSVC
- TextCNN

Our experiments investigated feature representation, vocabulary size, regularization strength, dataset composition, training performance, and validation performance.

## Final Model

The final model uses word-level TF-IDF features with a Linear Support Vector Classifier (LinearSVC).

| Parameter | Value |
|---|---|
| Feature Extraction | Word-level TF-IDF |
| N-gram Range | (1, 2) |
| Max Features | 500,000 |
| Actual Vocabulary Size | 479,892 |
| Minimum Document Frequency | 2 |
| Classifier | LinearSVC |
| Regularization Parameter (C) | 100 |
| Random Seed | 42 |

Two LinearSVC variants were evaluated:

| Metric | Generalized (C=1) | HighFit (C=100) |
|---|---:|---:|
| Training Accuracy | 96.40% | 99.97% |
| Validation Accuracy | 81.44% | 77.68% |
| Full Training Accuracy | 96.39% | 99.97% |

Although the HighFit variant achieved lower local validation accuracy, it achieved **98.99% leaderboard accuracy** and was selected as our final model.

See [Final Model Documentation](final%20model/README.md) for detailed configurations, experiment results, and file descriptions.

## Getting Started

### Dependencies

Install the dependencies required for training and evaluation:

```bash
pip install numpy pandas torch scikit-learn
```

### Reproduce Training

From the repository root:

```bash
cd "final model"
python train_b2.py --csv ../data_new/clean_urls.csv --n-jobs 4
```

The training pipeline performs:

1. Dataset loading, cleaning, and deduplication.
2. Stratified 80/20 train-validation splitting.
3. Three-fold cross-validation and hyperparameter tuning.
4. Evaluation of the Generalized and HighFit variants.
5. Retraining on the full dataset.
6. Model export and prediction consistency verification.

Model weights and experiment results are saved to the `final model/` directory.

**Note:** Running the training script will overwrite the existing model weights and experiment results.

### Local Evaluation

From the repository root:

```bash
python eval_project_b.py --model "final model/model.py" --preprocess "final model/preprocess.py" --weights "final model/model_highfit.pt" --csv data_new/url_train.csv
```

The evaluator removes publisher-identifying URL information before passing the headline paths to the model. It reports classification accuracy and inference time.

Since the instructor-provided dataset was included in the training data, this command serves as a local sanity check rather than an independent evaluation. For independent evaluation, use a labeled dataset that was not included in model training.

## Leaderboard Submission

The final submission consists of the following files in `final model/`:

- `model.py`
- `preprocess.py`
- `model_highfit.pt`

**Verified leaderboard accuracy: 0.9899 (98.99%).**

## Notes

- The final model and its associated experiment results are stored in `final model/`.
- Earlier models and data processing pipelines are retained for comparison and reproducibility.
- Full training accuracy is an in-sample metric and should not be interpreted as independent evaluation performance.
- Python cache files, virtual environments, credentials, and temporary experiment outputs should not be committed.