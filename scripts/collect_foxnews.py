import csv
import html
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

import requests


# Locate files relative to the project folder.
PROJECT = Path(__file__).resolve().parents[1]
BASELINE_CSV = PROJECT / "baseline" / "url_train.csv"
RAW_CSV = PROJECT / "data" / "foxnews_raw.csv"
OUTPUT_CSV = PROJECT / "data" / "foxnews_urls.csv"

SITEMAP_URL = "https://www.foxnews.com/sitemap.xml?type=articles"


def clean_url(url):
    """Remove query strings and fragments; standardize the domain."""
    parsed = urlsplit(url.strip())
    host = (parsed.hostname or "").lower()

    if host == "foxnews.com":
        host = "www.foxnews.com"

    path = parsed.path.rstrip("/")
    return f"https://{host}{path}"


def headline_text(url):
    """Match the headline extraction used by the provided baseline."""
    segments = [part for part in urlsplit(url).path.split("/") if part]
    if not segments:
        return ""

    tail = segments[-1].rsplit(".", 1)[0]
    text = tail.replace("-", " ").replace("_", " ")
    text = unquote(html.unescape(text))

    words = [
        word for word in text.split()
        if not any(character.isdigit() for character in word)
    ]
    return " ".join(words).lower()


def save_urls(path, urls):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["url"])
        writer.writerows([[url] for url in urls])


def main():
    # Read the provided data before making any web requests.
    with BASELINE_CSV.open(encoding="utf-8-sig", newline="") as file:
        baseline_urls = [
            row["url"].strip()
            for row in csv.DictReader(file)
            if row.get("url", "").strip()
        ]

    seen_urls = {clean_url(url) for url in baseline_urls}
    seen_titles = {
        headline_text(url) for url in baseline_urls
        if headline_text(url)
    }

    response = requests.get(SITEMAP_URL, timeout=30)
    response.raise_for_status()
    root = ET.fromstring(response.content)

    if root.tag.split("}")[-1] != "urlset":
        raise ValueError("Expected an article URL list, but got another XML type.")

    raw_urls = [
        element.text.strip()
        for element in root.findall("./{*}url/{*}loc")
        if element.text and element.text.strip()
    ]
    if not raw_urls:
        raise ValueError("No links found. Check the sitemap before continuing.")

    save_urls(RAW_CSV, raw_urls)

    kept = []
    removed = Counter()

    for original_url in raw_urls:
        parsed = urlsplit(original_url)
        host = (parsed.hostname or "").lower()
        segments = [part for part in parsed.path.split("/") if part]

        if host not in {"foxnews.com", "www.foxnews.com"}:
            removed["other_domain"] += 1
            continue

        # Article URLs should contain a section and a headline.
        if len(segments) < 2:
            removed["missing_article_path"] += 1
            continue

        url = clean_url(original_url)
        title = headline_text(url)

        if not title:
            removed["empty_headline"] += 1
            continue

        if url in seen_urls:
            removed["duplicate_url"] += 1
            continue

        if title in seen_titles:
            removed["duplicate_headline"] += 1
            continue

        kept.append(url)
        seen_urls.add(url)
        seen_titles.add(title)

    save_urls(OUTPUT_CSV, kept)

    print("Collected at (UTC):", datetime.now(timezone.utc).isoformat())
    print("Source:", SITEMAP_URL)
    print("Original baseline rows:", len(baseline_urls))
    print("Raw sitemap links:", len(raw_urls))
    print("Removed:", dict(removed))
    print("New unique links:", len(kept))
    print("Raw file:", RAW_CSV)
    print("Clean file:", OUTPUT_CSV)

    print("\nFirst 5 collected links:")
    for url in kept[:5]:
        print(url)


if __name__ == "__main__":
    main()