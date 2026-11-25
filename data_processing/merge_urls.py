from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent


def merge_urls():
    # Load the three datasets
    baseline = pd.read_csv(DATA_DIR / "baseline_url_train.csv")
    fox = pd.read_csv(DATA_DIR / "foxnews_urls.csv")
    nbc = pd.read_csv(DATA_DIR / "nbc_urls_5000.csv")

    print(f"Baseline URLs: {len(baseline)}")
    print(f"Collected Fox URLs: {len(fox)}")
    print(f"Collected NBC URLs: {len(nbc)}")

    # Merge datasets
    merged = pd.concat(
        [baseline[["url"]], fox[["url"]], nbc[["url"]]],
        ignore_index=True
    )

    total_before = len(merged)

    # Remove exact duplicate URLs
    merged = merged.drop_duplicates(
        subset=["url"],
        keep="first"
    ).reset_index(drop=True)

    total_after = len(merged)

    # Save merged dataset
    output_path = DATA_DIR / "raw_urls.csv"
    merged.to_csv(output_path, index=False)

    # Print summary
    print("\n=== Merge Summary ===")
    print(f"URLs before deduplication: {total_before}")
    print(f"Duplicate URLs removed: {total_before - total_after}")
    print(f"URLs after deduplication: {total_after}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    merge_urls()