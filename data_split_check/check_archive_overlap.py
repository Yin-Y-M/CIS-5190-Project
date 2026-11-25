"""Compare instructor URLs with newly collected Fox News and NBC News URLs."""
import csv
from pathlib import Path
from urllib.parse import urlsplit


def read_urls(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if "url" not in (reader.fieldnames or []):
            raise ValueError(f"{path}: missing 'url' column")
        return [row["url"].strip() for row in reader if row.get("url", "").strip()]


def normalize_url(url):
    """Ignore scheme, www, query, fragment and trailing slash; preserve path."""
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower().removeprefix("www.")
    if parsed.scheme not in ("http", "https") or not host:
        raise ValueError(f"Invalid full URL: {url}")
    return host + parsed.path.rstrip("/")


def save_urls(path, urls):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["url"])
        writer.writerows([url] for url in urls)


def compare(original_urls, collected_urls, domain, name, output_dir):
    original = [url for url in original_urls if normalize_url(url).split("/", 1)[0] == domain]
    collected = [url for url in collected_urls if normalize_url(url).split("/", 1)[0] == domain]
    # Deduplicate by normalized URL while preserving the first original URL.
    original_by_key = {}
    for url in original:
        original_by_key.setdefault(normalize_url(url), url)
    collected_keys = {normalize_url(url) for url in collected}
    collected_exact = set(collected)
    matched = [url for key, url in original_by_key.items() if key in collected_keys]
    missing = [url for key, url in original_by_key.items() if key not in collected_keys]
    exact = sum(url in collected_exact for url in original_by_key.values())
    total = len(original_by_key)

    print(f"\n=== {name} ===")
    print(f"Instructor unique URLs: {total}")
    print(f"Collected unique URLs:  {len(collected_keys)}")
    print(f"Matched URLs:           {len(matched)}")
    print(f"  Exact string matches: {exact}")
    print(f"Missing URLs:           {len(missing)}")
    print(f"Coverage:               {len(matched) / total:.2%}" if total else "Coverage: N/A")
    print(f"Other-domain rows ignored in collected file: {len(collected_urls) - len(collected)}")
    print(f"All instructor URLs covered: {'YES' if total and not missing else 'NO'}")

    prefix = domain.split('.')[0]
    save_urls(output_dir / f"{prefix}_matched.csv", matched)
    save_urls(output_dir / f"{prefix}_missing.csv", missing)


def main():
    folder = Path(__file__).resolve().parent
    output_dir = folder / "overlap_results"
    fox_train = read_urls(folder / "foxnews_train.csv")
    fox_raw = read_urls(folder / "foxnews_archive_raw.csv")
    nbc_train = read_urls(folder / "nbcnews_train.csv")
    nbc_raw = read_urls(folder / "nbc_archive_raw.csv")

    output_dir.mkdir(exist_ok=True)
    compare(fox_train, fox_raw, "foxnews.com", "Fox News", output_dir)
    compare(nbc_train, nbc_raw, "nbcnews.com", "NBC News", output_dir)
    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()
