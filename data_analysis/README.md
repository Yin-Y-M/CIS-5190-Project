# Data Analysis

CIS 5190 — Applied Machine Learning | Project B: News Source Classification

## Overview

This directory investigates the characteristics of the instructor-provided dataset and provides tools for comparing it with our collected data. The goal is to identify potential distribution shifts, improve data collection, and build more reliable training and validation datasets.

The classifier predicts Fox News or NBC News using only the URL headline. Publication dates, URL sections, and page metadata are used for analysis and data curation, not as inference-time features.

## Directory Structure

```text
data_analysis/
├── README.md
├── baseline_url_train.csv          # Instructor-provided URLs
├── raw_urls.csv                    # Raw collected URLs
├── clean_urls.csv                  # Cleaned training URLs
├── compare_url_datasets.py         # Offline URL-level analysis
├── extract_metadata.py             # Web metadata extraction (v2)
└── baseline_url_train_metadata.csv # Metadata for all 4,800 baseline URLs
```

## Scripts

### 1. `compare_url_datasets.py`

Performs offline analysis using URL structure and leaderboard-style headline preprocessing. It uses only the Python standard library and does not access news websites.

- Source balance and URL section distribution
- URL-based content type distribution
- Headline length, unique headlines, and empty headlines
- Same-source headline overlap between datasets
- Year mentions in URLs (not actual publication dates)

The headline cleaning logic removes the domain, section, file extension, and tokens containing digits, retaining the final URL slug.

Run from `data_analysis/`:

```bash
# Analyze the instructor-provided dataset
python compare_url_datasets.py baseline_url_train.csv

# Compare the baseline with raw collected data
python compare_url_datasets.py baseline_url_train.csv raw_urls.csv

# Compare the baseline with cleaned training data
python compare_url_datasets.py baseline_url_train.csv clean_urls.csv
```

### 2. `extract_metadata.py`

Visits known Fox News and NBC News URLs and extracts publication metadata from HTML meta tags, JSON-LD, and explicitly marked publication-time elements.

Features:

- Publication date and last-modified date extraction
- Page headline, URL section, content type, and schema type extraction
- Detection of conflicting publication dates and redirects to different articles
- Random sampling by news source (default seed: 42)
- Incremental CSV output and resumable execution
- HTTP error handling, robots.txt checks, and rate limiting (default: 2 seconds between requests)
- Automatic publication-year/month and extraction-status summaries

Install dependencies:

```bash
python -m pip install requests beautifulsoup4
```

Run from `data_analysis/`:

```bash
# Pilot: randomly sample 50 URLs per source
python extract_metadata.py --sample-per-source 50

# Review previously saved missing/conflicting dates (v2)
python extract_metadata.py --review-problems

# Process the full instructor-provided dataset
python extract_metadata.py

# Sample raw collected data
python extract_metadata.py --input raw_urls.csv --sample-per-source 200

# Process the full raw dataset, if needed
python extract_metadata.py --input raw_urls.csv
```

The default input is `baseline_url_train.csv`. Output defaults to `<input_stem>_metadata.csv` alongside the input file. Existing processed URLs are skipped by default, so the same command can resume an interrupted run. The optional `--output` argument overrides the output path.

Key output fields include `url`, `source`, `url_section`, `content_type`, `schema_type`, `headline`, `date_published`, `date_published_raw`, `date_source`, `date_modified`, `date_modified_raw`, `date_conflict`, `final_url`, `http_status`, `status`, and `error`.

## Baseline Dataset Findings

### Source balance and headline characteristics

| Metric | Fox News | NBC News |
| --- | ---: | ---: |
| URLs | 2,372 | 2,428 |
| Share | 49.42% | 50.58% |
| Unique normalized headlines within source | 2,355 | 2,315 |
| Mean headline length (words) | 10.67 | 7.55 |
| Median headline length (words) | 11 | 8 |

The baseline dataset contains 4,800 unique URLs and is approximately class-balanced. Fox headlines are longer on average. Duplicate normalized headlines introduce a potential leakage risk in random train/validation splits; identical normalized headlines should be grouped when splitting data.

### Section and content type distribution

The largest Fox URL sections are Politics (527), US (391), Sports (357), Media (305), Entertainment (220), and World (174). NBC URL sections also include programs and content formats, such as Select, Now, Nightly News, and Meet the Press. URL sections are not directly comparable semantic topics across publishers.

The following counts use the metadata extractor's content-type labels, which combine URL and schema information. They may differ from the offline script's URL-only categories.

| Content type | Fox News | NBC News |
| --- | ---: | ---: |
| Article | 2,250 | 911 |
| Video | 0 | 826 |
| Shopping | 0 | 436 |
| Slideshow | 0 | 201 |
| Live | 122 | 23 |
| Unknown | 0 | 31 |
| **Total** | **2,372** | **2,428** |

Video, Shopping, and Slideshow account for 1,463 NBC URLs (60.26%). Our current NBC collection script focuses on article sitemaps and excludes these formats, suggesting a potential content-type distribution shift. The actual collected dataset still needs to be audited.

### Publication date distribution

All 4,800 baseline URLs have been processed. Date analysis uses only rows with `status == "ok"` and a non-conflicting publication date.

| Source | Attempted | Valid dates | Coverage |
| --- | ---: | ---: | ---: |
| Fox News | 2,372 | 2,370 | 99.92% |
| NBC News | 2,428 | 1,910 | 78.67% |
| **Total** | **4,800** | **4,280** | **89.17%** |

| Year | Fox News | NBC News |
| --- | ---: | ---: |
| 2019 | 0 | 6 |
| 2020 | 0 | 32 |
| 2021 | 27 | 48 |
| 2022 | 31 | 38 |
| 2023 | 570 | 259 |
| 2024 | 558 | 219 |
| 2025 | 1,184 | 1,307 |
| 2026 | 0 | 1 |
| **Total** | **2,370** | **1,910** |

Fox News is highly concentrated in two observed publication-date windows:

| Observed date range | URLs with valid dates | Share of valid Fox dates |
| --- | ---: | ---: |
| 2023-12-01 to 2024-01-25 | 1,088 | 45.91% |
| 2025-08-18 to 2025-11-12 | 1,169 | 49.32% |
| Other dates | 113 | 4.77% |

Together these windows account for 95.23% of valid Fox dates. NBC Article data also clusters in July–November 2025 (723 records) and November 2024 (82 records), together accounting for 805 of 832 Article records with valid dates (96.75%). Several other historical NBC monthly peaks are dominated by Video content.

Both current collection scripts prioritize or potentially favor recent news. This motivates checking whether our collected URLs differ temporally from the baseline. The single valid 2026 date belongs to a Shopping page and may reflect an updated page rather than the original version.

### Metadata quality and limitations

| Extraction status | Fox News | NBC News |
| --- | ---: | ---: |
| `ok` | 2,370 | 1,910 |
| `date_conflict` | 0 | 217 |
| `date_not_found` | 0 | 167 |
| `redirected_article` | 1 | 61 |
| `http_error` | 1 | 73 |

NBC date coverage varies substantially by content type: Article (832/911), Video (822/826), Shopping (233/436), and Slideshow (0/201). Consequently, the observed temporal distribution is subject to selection bias. Current web metadata may also differ from the original article metadata. Conflicting, missing, or redirected dates are excluded rather than imputed.

The instructor-provided dataset is a reference distribution, not a verified representation of the hidden leaderboard test set. No conclusions about hidden test composition are assumed.

