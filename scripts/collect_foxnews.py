import csv
import html
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

import requests


# File locations
PROJECT = Path(__file__).resolve().parents[1]
BASELINE_CSV = PROJECT / "baseline" / "url_train.csv"

RAW_FILE = PROJECT / "data" / "foxnews_raw.csv"
OUTPUT_FILE = PROJECT / "data" / "foxnews_urls.csv"
SUMMARY_FILE = PROJECT / "data" / "foxnews_summary.json"

# Collection settings
SITEMAP_URL = "https://www.foxnews.com/sitemap.xml"
BASE_PAGES = 3
MAX_PAGES = 10
TARGET_WORLD = 1100


def clean_url(url):
    """Standardize the URL and remove query strings and fragments."""
    parsed = urlsplit(url.strip())
    host = (parsed.hostname or "").lower()

    if host == "foxnews.com":
        host = "www.foxnews.com"

    path = parsed.path.rstrip("/")
    return f"https://{host}{path}"


def headline_text(url):
    """Extract headline text using the baseline's cleaning rules."""
    segments = [
        part for part in urlsplit(url).path.split("/") if part
    ]
    if not segments:
        return ""

    tail = segments[-1].rsplit(".", 1)[0]
    text = tail.replace("-", " ").replace("_", " ")
    text = unquote(html.unescape(text))

    words = [
        word for word in text.split()
        if not any(character.isdigit() for character in word)
    ]

    # Lowercase for duplicate detection.
    return " ".join(words).lower()


def save_urls(path, urls):
    """Save a single-column CSV compatible with baseline preprocessing."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["url"])
        writer.writerows([[url] for url in urls])


def main():
    started_at = datetime.now(timezone.utc).isoformat()

    # Load the instructor's dataset for duplicate detection.
    with BASELINE_CSV.open(
        encoding="utf-8-sig", newline=""
    ) as file:
        baseline_urls = [
            row["url"].strip()
            for row in csv.DictReader(file)
            if row.get("url", "").strip()
        ]

    seen_urls = {clean_url(url) for url in baseline_urls}
    seen_titles = {
        headline_text(url)
        for url in baseline_urls
        if headline_text(url)
    }

    raw_rows = []
    kept_urls = []
    removed = Counter()
    page_log = []
    world_count = 0
    skipped_non_world = 0

    with requests.Session() as session:
        for page in range(1, MAX_PAGES + 1):
            # Finish after the base collection and world target are met.
            if page > BASE_PAGES and world_count >= TARGET_WORLD:
                break

            if page > 1:
                time.sleep(2)

            params = {"type": "articles"}
            if page > 1:
                params["page"] = page

            response = session.get(
                SITEMAP_URL,
                params=params,
                timeout=30,
            )
            response.raise_for_status()

            root = ET.fromstring(response.content)

            if root.tag.split("}")[-1] != "urlset":
                raise ValueError(
                    f"Page {page}: expected an article URL list."
                )

            entries = root.findall("./{*}url")
            if not entries:
                raise ValueError(
                    f"Page {page}: no article entries found."
                )

            page_links = 0
            page_added = 0
            page_world_added = 0

            for entry in entries:
                original_url = entry.findtext(
                    "{*}loc", default=""
                ).strip()

                if not original_url:
                    continue

                page_links += 1

                parsed = urlsplit(original_url)
                host = (parsed.hostname or "").lower()
                parts = [
                    part for part in parsed.path.split("/") if part
                ]
                section = parts[0] if parts else ""

                # Preserve all fetched links for traceability.
                raw_rows.append({
                    "url": original_url,
                    "section": section,
                    "sitemap_page": page,
                    "sitemap_lastmod": entry.findtext(
                        "{*}lastmod", default=""
                    ),
                })

                if host not in {"foxnews.com", "www.foxnews.com"}:
                    removed["other_domain"] += 1
                    continue

                if len(parts) < 2:
                    removed["missing_article_path"] += 1
                    continue

                # Base pages: all sections.
                # Additional pages: world articles only.
                if page > BASE_PAGES and section != "world":
                    skipped_non_world += 1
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

                kept_urls.append(url)
                seen_urls.add(url)
                seen_titles.add(title)
                page_added += 1

                if section == "world":
                    world_count += 1
                    page_world_added += 1

            page_log.append({
                "page": page,
                "source_url": response.url,
                "raw_links": page_links,
                "new_links_retained": page_added,
                "new_world_links": page_world_added,
            })

            print(
                f"Page {page}: fetched {page_links}, "
                f"retained {page_added}, "
                f"added world {page_world_added}, "
                f"total world {world_count}"
            )

    if not kept_urls:
        raise ValueError(
            "No links retained. Existing output files were not updated."
        )

    # Save raw links with collection metadata.
    RAW_FILE.parent.mkdir(parents=True, exist_ok=True)

    with RAW_FILE.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "url",
                "section",
                "sitemap_page",
                "sitemap_lastmod",
            ],
        )
        writer.writeheader()
        writer.writerows(raw_rows)

    # Save model-compatible links.
    save_urls(OUTPUT_FILE, kept_urls)

    sections = Counter(
        urlsplit(url).path.strip("/").split("/")[0]
        for url in kept_urls
    )

    summary = {
        "collection_started_utc": started_at,
        "collection_finished_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "source": SITEMAP_URL,
        "collection_strategy": (
            "Collect all sections from the first three pages, "
            "then collect only world articles until the target "
            "is reached or the page limit is reached."
        ),
        "base_pages": BASE_PAGES,
        "max_pages": MAX_PAGES,
        "pages_fetched": len(page_log),
        "target_world": TARGET_WORLD,
        "retained_world": world_count,
        "world_target_reached": world_count >= TARGET_WORLD,
        "baseline_rows": len(baseline_urls),
        "raw_rows": len(raw_rows),
        "removed": dict(removed),
        "non_world_skipped_during_targeted_collection": (
            skipped_non_world
        ),
        "retained_rows": len(kept_urls),
        "sections": dict(sections.most_common()),
        "pages": page_log,
        "date_note": (
            "sitemap_lastmod is a modification timestamp, "
            "not necessarily an article publication date."
        ),
    }

    SUMMARY_FILE.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n=== Collection summary ===")
    print("Pages fetched:", len(page_log))
    print("Raw links:", len(raw_rows))
    print("Removed:", dict(removed))
    print("Non-world links skipped on extra pages:", skipped_non_world)
    print("Retained links:", len(kept_urls))
    print("World links:", world_count)
    print("World target reached:", world_count >= TARGET_WORLD)

    print("\n=== Section distribution ===")
    for section, count in sections.most_common():
        percentage = count / len(kept_urls)
        print(f"{section}: {count} ({percentage:.1%})")

    print("\n=== Saved files ===")
    print(RAW_FILE)
    print(OUTPUT_FILE)
    print(SUMMARY_FILE)


if __name__ == "__main__":
    main()