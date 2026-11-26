import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent

# Load datasets
archive = pd.read_csv(BASE / "nbc_archive_raw.csv")
supplementary = pd.read_csv(BASE / "nbc_supplementary_raw.csv")
archive_2019_2020 = pd.read_csv(BASE / "nbc_archive_2019_2020_raw.csv")
archive_2026 = pd.read_csv(BASE / "nbc_archive_2026_raw.csv")

# Combine datasets
combined = pd.concat(
    [archive, supplementary, archive_2019_2020, archive_2026],
    ignore_index=True
)

# Save combined dataset
combined.to_csv(BASE / "nbc_combined_raw.csv", index=False)

# Print statistics
print(f"Archive rows:        {len(archive):,}")
print(f"Supplementary rows:  {len(supplementary):,}")
print(f"2019-2020 rows:      {len(archive_2019_2020):,}")
print(f"2026 rows:           {len(archive_2026):,}")
print("-" * 40)
print(f"Combined rows:       {len(combined):,}")
print(f"Unique URLs:         {combined['url'].nunique():,}")
print(f"Duplicate URLs:      {len(combined) - combined['url'].nunique():,}")

print("\nSaved to nbc_combined_raw.csv")