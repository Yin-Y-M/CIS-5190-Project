'''
python clean_urls.py --confirm-conflicts
'''
from pathlib import Path
import sys

import pandas as pd


from preprocess import prepare_data


DATA_DIR = Path(__file__).resolve().parent


def clean_urls():
    # 1. Load raw URLs
    input_path = DATA_DIR / "raw_urls.csv"
    df = pd.read_csv(input_path)

    total_before = len(df)

    # 2. Extract headlines and labels
    headlines, labels = prepare_data(str(input_path))

    # Verify that preprocessing preserves row alignment
    if len(headlines) != len(df) or len(labels) != len(df):
        raise ValueError("Preprocessing changed the number of rows.")

    df["headline"] = headlines
    df["label"] = labels

    if not df["label"].isin(["FoxNews", "NBC"]).all():
        raise ValueError("Unexpected labels found.")

    if df["headline"].str.strip().eq("").any():
        raise ValueError("Empty headlines found.")

    # Normalize headlines for duplicate detection
    df["headline_key"] = (
        df["headline"].str.lower().str.split().str.join(" ")
    )

    # 3. Identify headlines with conflicting labels
    label_counts = df.groupby("headline_key")["label"].nunique()
    conflicting_headlines = label_counts[label_counts > 1].index

    conflict_mask = df["headline_key"].isin(conflicting_headlines)

    conflicts = df[conflict_mask].copy()
    remaining = df[~conflict_mask].copy()

    # 4. Identify duplicate headlines with the same label
    duplicate_mask = remaining.duplicated(
        subset=["headline_key", "label"],
        keep="first"
    )

    duplicates = remaining[duplicate_mask].copy()
    clean = remaining[~duplicate_mask].copy()

    # 5. Save samples for inspection
    conflicts.drop(columns=["headline_key"]).to_csv(
        DATA_DIR / "conflicting_headlines.csv",
        index=False
    )

    duplicates.drop(columns=["headline_key"]).to_csv(
        DATA_DIR / "duplicate_headlines.csv",
        index=False
    )

    # 6. Verify conflicting headlines before finalizing
    if not conflicts.empty:
        print(
            "\nPlease review conflicting_headlines.csv "
            "before finalizing the dataset."
        )

    # 7. Save cleaned URLs
    if conflicts.empty or "--confirm-conflicts" in sys.argv:
        clean[["url"]].to_csv(
            DATA_DIR / "clean_urls.csv",
            index=False
        )
        print("\nSaved clean_urls.csv")
    else:
        print("\nclean_urls.csv was not updated.")

    # 8. Print cleaning summary
    print("\n=== Cleaning Summary ===")
    print(f"Original URLs: {total_before}")
    print(f"Conflicting unique headlines: {len(conflicting_headlines)}")
    print(f"Conflicting URLs to remove: {len(conflicts)}")
    print(f"Duplicate URLs to remove: {len(duplicates)}")
    print(f"Remaining URLs: {len(clean)}")

    print("\n=== Label Distribution Before Cleaning ===")
    print(df["label"].value_counts())

    print("\n=== Label Distribution After Cleaning ===")
    print(clean["label"].value_counts())


if __name__ == "__main__":
    clean_urls()