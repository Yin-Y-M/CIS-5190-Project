# CIS 5190 Project B — News Source Classification

Group project for **CIS 5190: Applied Machine Learning (Fall 2026)** at the University of Pennsylvania.

## Overview

The goal is to classify news headlines as originating from **Fox News** or **NBC News**. The evaluation pipeline provides headline-only URL paths, without the publisher domain or other identifying URL components. Our work focuses on preprocessing, model development, and evaluation on unseen examples.

## Repository Structure

```text

CIS-5190-Project/
├── baseline model/
│   ├── teacher_baseline/
│   │   ├── model.py
│   │   ├── preprocess.py
│   │   ├── train_baseline.py
│   │   ├── model.pt
│   │   └── url_train.csv
│   ├── TF-IDF+LinearSVC/
│   │   ├── model.py
│   │   ├── preprocess.py
│   │   ├── train_b2.py
│   │   ├── model.pt
│   │   └── model_retrained.pt
│   ├── TF-IDF+LR/
│   │   ├── model.py
│   │   ├── preprocess.py
│   │   ├── train_b1.py
│   │   ├── model.pt
│   │   ├── model_tuned.pt
│   │   ├── b1_grid_search_results.csv
│   │   ├── b1_errors.csv
│   │   └── url_train.csv
│   └── README.md
├── data/
│   ├── baseline_url_train.csv
│   ├── foxnews_raw.csv
│   ├── foxnews_urls.csv
│   ├── foxnews_summary.json
│   └── nbc_urls_5000.csv
├── scripts/
│   ├── collect_foxnews.py
│   └── collect_nbc_urls.py
├── template/
│   ├── model_template.py
│   └── preprocess_template.py
├── .gitignore
├── eval_project_b.py
└── README.md

```

`baseline/` and `template/` contain the original instructor-provided files and should be kept unchanged. New experiments and models can be added separately as the project progresses.

## Local Evaluation

Install the dependencies used by the baseline (Python, PyTorch, NumPy, and scikit-learn), then run the following command from the repository root:

```bash
python eval_project_b.py --model baseline/model.py --preprocess baseline/preprocess.py --weights baseline/model.pt --csv baseline/url_train.csv
```

The evaluator strips publisher-identifying information from the URLs before passing the headline paths to `prepare_data`. It reports accuracy and inference time.

## Baseline Results

The original instructor-provided baseline was evaluated locally and on the leaderboard.

| Evaluation | Dataset | Examples | Accuracy |
|---|---|---:|---:|
| Local Evaluation | url_train.csv | 4,800 | 89.48% |
| Leaderboard | url_val16k | 8,000 | 75.50% |

The leaderboard evaluates the model on a separate dataset, providing a better indication of its generalization performance.

## Development Workflow

1. Keep `main` as the latest tested, working version.
2. Make changes on a separate feature or experiment branch.
3. Run the local evaluator and record experiment results before merging.
4. Open a pull request for teammates to review.
5. Keep each model implementation, preprocessing file, and weight checkpoint compatible.

## Notes

- The final leaderboard submission uses `model.py`, `preprocess.py`, and `model.pt`.
- Additional training data and experiments will be documented as the project develops.
- Do not commit virtual environments, Python cache files, credentials, or unnecessarily large generated artifacts.
