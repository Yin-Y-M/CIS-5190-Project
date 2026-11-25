# Additional Data Collection

## Overview

This directory contains scripts and datasets for expanding the training dataset for CIS 5190 Project B — News Source Classification.

The goal is to collect a large and representative set of Fox News and NBC News URLs to improve model generalization and address the limitations of the original 4,800-URL instructor-provided dataset.

## Directory Structure

```
scripts_more_data/
├── nbc_combine/
│   ├── merge_nbc.py
│   ├── nbc_archive_raw.csv
│   ├── nbc_combined_raw.csv
│   └── nbc_supplementary_raw.csv
├── nbc_supplement/
│   ├── collect_nbc_supplementary_raw.py
│   ├── explore.py
│   ├── nbc_supplementary_raw.csv
│   └── nbc_supplementary_test.csv
├── check_archive_overlap.py
├── collect_foxnews_archive_raw.py
├── collect_nbc_archive_raw.py
├── explore_nbc_sitemaps.py
├── foxnews_archive_raw.csv
├── foxnews_archive_test.csv
├── nbc_archive_raw.csv
├── nbc_archive_test.csv
└── README.md
```

## 1. Fox News Data Collection

Fox News provides historical HTML archives organized by year, month, and day.

**Data source:**

https://www.foxnews.com/html-sitemap

**Collection strategy:**

- Collect URLs from January 1, 2021, to December 31, 2025.
- Traverse 1,826 daily archive pages.
- Include all available news sections.
- Preserve raw URLs and archive metadata.

**Script:** `collect_foxnews_archive_raw.py`

**Output:** `foxnews_archive_raw.csv`

The collection resulted in 314,154 unique URLs and achieved 94.86% coverage of the instructor-provided Fox News dataset.

All 122 missing URLs belong to the `/live-news/` section. The official Live Blog Sitemap was investigated but returned an empty URL set. Further Live News collection was deferred.

## 2. NBC News Initial Data Collection

NBC News provides historical XML Sitemaps organized by month and content type.

**Data source:**

https://www.nbcnews.com/sitemap/nbcnews/sitemap-index

### Sitemap Exploration

**Script:** `explore_nbc_sitemaps.py`

The main Sitemap Index contained 673 child Sitemaps, including articles, videos, slideshows, shopping content, election results, and other page types.

### Historical Collection

**Script:** `collect_nbc_archive_raw.py`

The initial collection included:

- Article Sitemaps from 2021 to 2025.
- Video Sitemaps from 2021 to 2025.
- Available Slideshow Sitemaps from 2021 to 2025.
- The Select Sitemap for shopping-related content.

**Output:** `nbc_archive_raw.csv`

The initial collection resulted in 166,670 unique URLs and achieved 85.67% coverage of the instructor-provided NBC News dataset.

## 3. NBC News Supplementary Data Collection

After analyzing the missing URLs, we identified gaps primarily associated with historical slideshows and election results.

Additional data collection was conducted to address these gaps.

**Directory:** `nbc_supplement/`

**Script:** `collect_nbc_supplementary_raw.py`

The supplementary collection included:

| Sitemap | Collection Scope |
|---|---|
| Slideshow | Available Sitemaps from 2008 to 2020 |
| Election Results | All available URLs |
| Static | All available URLs |
| Curations | All available URLs |

**Additional data sources:**

- https://www.nbcnews.com/politics/election-results/sitemap.xml
- https://www.nbcnews.com/sitemap/nbcnews/sitemap-static.xml
- https://www.nbcnews.com/sitemap/nbcnews/sitemap-curations

**Output:** `nbc_supplementary_raw.csv`

## 4. NBC News Dataset Combination

**Directory:** `nbc_combine/`

**Script:** `merge_nbc.py`

The initial and supplementary NBC News datasets were combined using `pandas.concat()`.

**Input files:**

- `nbc_archive_raw.csv`
- `nbc_supplementary_raw.csv`

**Output:** `nbc_combined_raw.csv`

No data cleaning or deduplication was performed during this step.

After combining the datasets, the number of unique NBC News URLs increased from 166,670 to 172,642, and coverage improved from 85.67% to 99.79%.

## 5. Final Collection Results

| Metric | Fox News | NBC News | Total |
|---|---:|---:|---:|
| Instructor Unique URLs | 2,372 | 2,428 | 4,800 |
| Collected Unique URLs | 314,154 | 172,642 | 486,796 |
| Matched URLs | 2,250 | 2,423 | 4,673 |
| Missing URLs | 122 | 5 | 127 |
| Coverage | 94.86% | 99.79% | 97.35% |

The collected datasets contain approximately 101 times as many unique URLs as the original instructor-provided dataset.

Detailed coverage analysis and matched/missing URL files are maintained separately in `data_split_check/`.

## 6. Data Collection Principles

- Collect publicly available URLs from historical archives and Sitemaps.
- Avoid downloading full article content.
- Preserve raw URLs and available source metadata.
- Use sequential requests and respect website access restrictions.
- Keep data collection separate from data cleaning and preprocessing.
- Preserve intermediate datasets for reproducibility.

## 7. Final Output Files

The following files represent the final collected datasets for subsequent data processing:

| File | Unique URLs |
|---|---:|
| `foxnews_archive_raw.csv` | 314,154 |
| `nbc_combine/nbc_combined_raw.csv` | 172,642 |
| **Total** | **486,796** |

The next stage will involve data cleaning, deduplication, distribution analysis, sampling, and model training.

Archive coverage measures overlap with the instructor-provided training dataset and does not represent hidden test set coverage or model classification accuracy.