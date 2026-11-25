import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent

# Load only the URL column
fox = pd.read_csv(
    BASE / "foxnews_archive_raw.csv",
    usecols=["url"]
)

nbc = pd.read_csv(
    BASE / "nbc_archive_raw.csv",
    usecols=["url"]
)

# Save the URL-only datasets
fox.to_csv(BASE / "foxnews_urls.csv", index=False)
nbc.to_csv(BASE / "nbcnews_urls.csv", index=False)

print(f"Fox News: {len(fox):,} rows")
print(f"NBC News: {len(nbc):,} rows")