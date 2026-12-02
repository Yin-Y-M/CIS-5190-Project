"""Create one reproducible, stratified split for the model comparisons."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.model_selection import train_test_split

from preprocess import read_example

HERE = Path(__file__).resolve().parent
SEED = 42


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=HERE.parent / "data_new" / "clean_urls.csv")
    parser.add_argument("--output-dir", type=Path, default=HERE / "splits")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Split already exists: {args.output_dir}. Use a new output directory to rebuild it.")

    unique = {}
    conflicts = set()
    removed = Counter()
    with args.csv.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            url = row["url"]
            text, label = read_example(url)
            if not label:
                removed["unsupported source"] += 1
            elif not text:
                removed["empty headline"] += 1
            elif text not in unique:
                unique[text] = (url, label)
            elif unique[text][1] != label:
                conflicts.add(text)
                removed["conflicting headline"] += 1
            else:
                removed["duplicate headline"] += 1

    # Drop every record for any headline with both labels before the split.
    removed["conflicting headline"] += len(conflicts)
    examples = [record for text, record in unique.items() if text not in conflicts]
    train, validation = train_test_split(
        examples, test_size=0.2, random_state=args.seed,
        stratify=[label for _, label in examples],
    )

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as directory:
        staging = Path(directory) / "splits"
        staging.mkdir()
        for name, records in (("url_train.csv", train), ("url_val.csv", validation)):
            with (staging / name).open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(["url"])
                writer.writerows((url,) for url, _ in records)
            print(f"{name}: {len(records):,} {dict(Counter(label for _, label in records))}")
        staging.rename(args.output_dir)
    print(f"Excluded: {dict(removed)}. Split saved to {args.output_dir} (seed={args.seed}).")


if __name__ == "__main__":
    main()
