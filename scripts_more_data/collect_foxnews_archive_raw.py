"""Collect Fox News daily archive links into a raw CSV, with permission.
No input CSV, URL deduplication, database, or article-page requests.
"""
import argparse
import calendar
import csv
import time
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

BASE = "https://www.foxnews.com"
USER_AGENT = "CIS5190StudentProject"
HOSTS = {"foxnews.com", "www.foxnews.com"}


def archive_url(day):
    return f"{BASE}/html-sitemap/{day.year}/{calendar.month_name[day.month].lower()}/{day.day}"


def extract_urls(html, page_url):
    soup = BeautifulSoup(html, "html.parser")
    heading = next((h for h in soup.find_all(["h1", "h2"])
                    if "site map" in h.get_text(" ", strip=True).lower()), None)
    if heading is None:
        raise ValueError("Archive heading not found. Check page layout.")
    # The previous collector's heuristic: choose the largest content list.
    # Keep repeated links and original query strings; no deduplication.
    best = []
    for ul in heading.find_all_next(["ul", "ol"]):
        if ul.find_parent(["nav", "header", "footer"]):
            continue
        links = []
        for li in ul.find_all("li", recursive=False):
            a = li.find("a", href=True)
            if not a:
                continue
            url = urljoin(page_url, a["href"])
            parsed = urlsplit(url)
            if parsed.scheme not in {"http", "https"} or parsed.hostname not in HOSTS:
                continue
            parts = parsed.path.strip("/").split("/")
            if len(parts) < 2 or parts[0] in {"html-sitemap", "html-video-sitemap"}:
                continue
            links.append(url)
        if len(links) > len(best):
            best = links
    if not best:
        raise ValueError("No candidate links found. Check page layout.")
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", type=date.fromisoformat, default=date(2025, 12, 31))
    parser.add_argument("--end-date", type=date.fromisoformat, default=date(2021, 1, 1))
    parser.add_argument("--delay", type=float, default=5.0)
    parser.add_argument("--max-pages", type=int, default=1826)
    # parser.add_argument("--output", type=Path, default=Path("data/foxnews_archive_raw.csv"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "foxnews_archive_raw.csv"
    )
    parser.add_argument("--authorized", action="store_true", help="Confirm permission for collection and intended use")
    args = parser.parse_args()
    if not args.authorized:
        parser.error("Obtain permission for automated collection and intended use before running.")
    if not date(2021, 1, 1) <= args.end_date <= args.start_date <= date(2025, 12, 31):
        parser.error("Dates must be within 2021–2025, newest to oldest.")
    if not 5 <= args.delay < float("inf") or args.max_pages < 1:
        parser.error("Delay must be at least 5 seconds and max-pages must be positive.")
    if args.output.exists():
        parser.error("Output exists. Choose a new filename to avoid overwriting collected data.")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with requests.Session() as session:
        session.headers.update({"User-Agent": USER_AGENT})
        r = session.get(BASE + "/robots.txt", timeout=30, allow_redirects=False)
        if r.status_code != 200 or "user-agent:" not in r.text.lower():
            raise SystemExit("Could not verify robots.txt; stopped.")
        robots = RobotFileParser()
        robots.parse(r.text.splitlines())
        delay = max(args.delay, robots.crawl_delay(USER_AGENT) or 0)
        rate = robots.request_rate(USER_AGENT)
        if rate and rate.requests:
            delay = max(delay, rate.seconds / rate.requests)

        with args.output.open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["url", "archive_date", "year", "section", "archive_url"])
            f.flush()
            day, pages, total = args.start_date, 0, 0
            while day >= args.end_date and pages < args.max_pages:
                page = archive_url(day)
                if not robots.can_fetch(USER_AGENT, page):
                    raise SystemExit(f"robots.txt disallows {page}; stopped.")
                time.sleep(delay)
                r = session.get(page, timeout=30, allow_redirects=False)
                if r.status_code != 200:
                    raise SystemExit(f"HTTP {r.status_code} at {page}; stopped. Retry-After: {r.headers.get('Retry-After', 'not supplied')}")
                urls = extract_urls(r.text, page)
                writer.writerows((url, day.isoformat(), day.year,
                                  urlsplit(url).path.strip('/').split('/')[0], page)
                                 for url in urls)
                f.flush()
                pages += 1
                total += len(urls)
                print(f"{day}: {len(urls)} URLs | total: {total}", flush=True)
                day -= timedelta(days=1)
    print(f"Saved {total} raw URLs from {pages} days to {args.output}")


if __name__ == "__main__":
    main()
