"""Create fixed, balanced validation/test CSVs for CIS 5190 Project B."""
from __future__ import annotations

import argparse
import csv
import html
import random
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlparse

HERE = Path(__file__).resolve().parent
LABELS = ("FoxNews", "NBC")


def parse_url(url: str) -> tuple[str, str]:
    """Return source label and normalized headline (baseline cleaning rules)."""
    try:
        parsed = urlparse(url.strip())
        host = (parsed.hostname or "").lower()
    except ValueError:
        return "", ""
    if parsed.scheme not in {"http", "https"}:
        return "", ""
    if host in {"foxnews.com", "www.foxnews.com"}:
        label = "FoxNews"
    elif host in {"nbcnews.com", "www.nbcnews.com"}:
        label = "NBC"
    else:
        return "", ""

    # Same slug extraction as the instructor's preprocess.py.
    segments = [s for s in parsed.path.split("/") if s]
    if not segments:
        return label, ""
    tail = segments[-1].rsplit(".", 1)[0]
    text = unquote(html.unescape(tail.replace("-", " ").replace("_", " ")))
    # Casefold only for deduplication; the output keeps the original URL.
    headline = " ".join(w for w in text.split() if not any(c.isdigit() for c in w)).casefold()
    return label, headline


def load_unique_urls(path: Path) -> dict[str, list[tuple[str, str]]]:
    # headline -> {label: representative URL}
    groups: dict[str, dict[str, str]] = {}
    stats = Counter()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if "url" not in (reader.fieldnames or []):
            raise ValueError("Input CSV must contain a column named 'url'.")
        for row in reader:
            stats["input_rows"] += 1
            url = (row.get("url") or "").strip()
            label, headline = parse_url(url)
            if not label or not headline:
                stats["invalid_or_empty_rows"] += 1
                continue
            labels = groups.setdefault(headline, {})
            if label in labels:
                stats["same_source_duplicates"] += 1
            # Choose deterministically even if input order changes.
            labels[label] = min(url, labels.get(label, url))

    by_label: dict[str, list[tuple[str, str]]] = {label: [] for label in LABELS}
    for headline, sources in sorted(groups.items()):
        if len(sources) != 1:
            stats["conflicting_headlines_removed"] += 1
            continue
        label, url = next(iter(sources.items()))
        by_label[label].append((headline, url))
    print("Cleaning statistics:", dict(stats))
    print("Unique headlines:", {k: len(v) for k, v in by_label.items()})
    return by_label


def write_csv(path: Path, rows: list[tuple[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["url"])
        writer.writerows((url,) for _, url in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=HERE / "clean_urls.csv")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--val-per-class", type=int, default=5000)
    parser.add_argument("--test-per-class", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="Allow replacing existing splits")
    args = parser.parse_args()
    if args.val_per_class <= 0 or args.test_per_class <= 0:
        parser.error("Validation and test sizes must be positive.")

    paths = {name: args.output_dir / f"{name}.csv" for name in ("train", "val", "test")}
    if any(path.resolve() == args.csv.resolve() for path in paths.values()):
        parser.error("Output files must not overwrite the input CSV.")
    if not args.force and any(path.exists() for path in paths.values()):
        parser.error("Split files already exist. Keep them fixed, or explicitly use --force.")

    by_label = load_unique_urls(args.csv)
    rng = random.Random(args.seed)
    splits: dict[str, list[tuple[str, str]]] = {name: [] for name in paths}
    counts = {name: Counter() for name in paths}
    n_val, n_test = args.val_per_class, args.test_per_class

    for label in LABELS:
        rows = by_label[label]
        if len(rows) <= n_val + n_test:
            raise ValueError(f"Not enough {label} headlines ({len(rows)}) for both holdouts and training.")
        rng.shuffle(rows)
        parts = {
            "val": rows[:n_val],
            "test": rows[n_val:n_val + n_test],
            "train": rows[n_val + n_test:],
        }
        for name, subset in parts.items():
            splits[name].extend(subset)
            counts[name][label] = len(subset)

    # Verify no exact normalized headline crosses a split boundary.
    keys = {name: {headline for headline, _ in rows} for name, rows in splits.items()}
    if any(len(keys[name]) != len(rows) for name, rows in splits.items()):
        raise RuntimeError("Duplicate headline within a split.")
    if keys["train"] & keys["val"] or keys["train"] & keys["test"] or keys["val"] & keys["test"]:
        raise RuntimeError("Headline leakage across splits.")
    if sum(map(len, splits.values())) != sum(map(len, by_label.values())):
        raise RuntimeError("Unexpected loss of rows during splitting.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nRandom seed: {args.seed}")
    for name, rows in splits.items():
        rng.shuffle(rows)
        write_csv(paths[name], rows)
        print(f"{name:5} | total={len(rows):,} | FoxNews={counts[name]['FoxNews']:,} | NBC={counts[name]['NBC']:,} | {paths[name]}")
    print("Verified: no exact normalized headline overlap across splits.")


if __name__ == "__main__":
    main()
