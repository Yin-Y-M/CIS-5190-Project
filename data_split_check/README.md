# Data Splitting and Archive Coverage Analysis

## Overview

This directory contains scripts and datasets used to evaluate the coverage of our collected Fox News and NBC News URLs against the instructor-provided training dataset.

The main objectives are to:

- Split the instructor-provided dataset by news source.
- Compare the collected URLs with the instructor-provided URLs.
- Identify missing URLs and potential gaps in data collection.
- Evaluate the completeness of our collected datasets.

## Directory Structure

```
data_split_check/
├── overlap_results/
│   ├── foxnews_matched.csv
│   ├── foxnews_missing.csv
│   ├── nbcnews_matched.csv
│   └── nbcnews_missing.csv
├── check_archive_overlap.py
├── foxnews_archive_raw.csv
├── foxnews_train.csv
├── nbc_archive_raw.csv
├── nbcnews_train.csv
├── split_urls.py
├── url_train.csv
└── README.md
```

## Workflow

### 1. Split the Instructor Dataset

The original `url_train.csv` contains 4,800 URLs provided by the instructor.

Run:

```bash
python split_urls.py
```

The script separates the URLs by news source and generates:

- `foxnews_train.csv`: 2,372 Fox News URLs.
- `nbcnews_train.csv`: 2,428 NBC News URLs.

### 2. Check Archive Coverage

The collected datasets are stored in:

- `foxnews_archive_raw.csv`
- `nbc_archive_raw.csv`

Run:

```bash
python check_archive_overlap.py
```

The script compares the collected URLs against the instructor-provided URLs, calculates coverage rates, and identifies matched and missing URLs.

The results are saved in the `overlap_results/` directory.

## Final Coverage Results

| Metric | Fox News | NBC News | Total |
|---|---:|---:|---:|
| Instructor Unique URLs | 2,372 | 2,428 | 4,800 |
| Collected Unique URLs | 314,154 | 172,642 | 486,796 |
| Matched URLs | 2,250 | 2,423 | 4,673 |
| Missing URLs | 122 | 5 | 127 |
| Coverage | 94.86% | 99.79% | 97.35% |

All matched URLs are exact string matches.

## Key Findings

### Fox News

- The historical archives successfully cover most instructor-provided URLs.
- All 122 missing URLs belong to the `/live-news/` section.
- The official Live Blog Sitemap returned an empty URL set during our investigation.
- Additional Live News collection was deferred.

### NBC News

- Initial archive collection achieved 85.67% coverage.
- Missing URLs were primarily associated with historical slideshows and election results.
- Supplementary data collection included historical Slideshow Sitemaps, Election Results, Static Pages, and Curations.
- After incorporating the supplementary data, coverage increased to 99.79%.

## Conclusion

The collected datasets contain 486,796 unique URLs across both news sources and cover 97.35% of the instructor-provided training dataset.

The remaining gaps are considered acceptable for the current stage of the project. The collected datasets will be used for subsequent data cleaning, deduplication, sampling, and model training.

Note that archive coverage measures overlap with the instructor-provided training dataset, not coverage of the hidden test dataset or model classification accuracy.