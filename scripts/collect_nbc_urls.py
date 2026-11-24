import argparse
import csv
import gzip
import re
import time
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen
from urllib.robotparser import RobotFileParser

from baseline.preprocess import _slug_to_text


NBC = "https://www.nbcnews.com"
ROBOTS_URL = f"{NBC}/robots.txt"
SITEMAP_INDEX = f"{NBC}/sitemap/nbcnews/sitemap-index"
USER_AGENT = "CIS5190StudentProject"
ARTICLE_ID = re.compile(r"-((?:rcna|ncna|n)\d+)$", re.IGNORECASE)
NON_ARTICLE_SECTIONS = {"video", "videos", "slideshow", "slideshows", "live-blog"}


def download(url):
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=25) as response:
        return response.read()


def headline_key(path):
    return " ".join(_slug_to_text(path).casefold().split())


def read_exclusions(paths):
    article_ids, headlines = set(), set()
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if "url" not in (reader.fieldnames or []):
                raise ValueError(f"{path} must contain a url column")
            for row in reader:
                parsed = urlsplit((row.get("url") or "").strip())
                headline = headline_key(parsed.path)
                if headline:
                    headlines.add(headline)
                match = ARTICLE_ID.search(parsed.path.rstrip("/"))
                if parsed.hostname in {"nbcnews.com", "www.nbcnews.com"} and match:
                    article_ids.add(match.group(1).lower())
    return article_ids, headlines


def collect(sitemap, robots, delay, limit, max_sitemaps, article_ids, headlines):
    pending_sitemaps = deque([sitemap])
    visited_sitemaps = set()
    urls = []

    while pending_sitemaps and len(visited_sitemaps) < max_sitemaps:
        url = pending_sitemaps.popleft()
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.netloc != "www.nbcnews.com":
            continue
        if url in visited_sitemaps:
            continue
        if not robots.can_fetch(USER_AGENT, url):
            print(f"Skipped by robots.txt: {url}")
            continue

        visited_sitemaps.add(url)
        time.sleep(delay)
        print(f"Reading {url}", flush=True)
        body = download(url)
        if body.startswith(b"\x1f\x8b"):
            body = gzip.decompress(body)
        root = ET.fromstring(body)
        kind = root.tag.rsplit("}", 1)[-1]
        if kind == "sitemapindex":
            article_sitemaps = []
            for item in root.findall("{*}sitemap/{*}loc"):
                if not item.text or not item.text.strip():
                    continue

                child_url = urljoin(url, item.text.strip())
                if re.fullmatch(
                    r"/sitemap/nbcnews/sitemap-\d{4}-\d{2}-article\.xml(?:\.gz)?",
                    urlsplit(child_url).path,
                ):
                    article_sitemaps.append(child_url)

            print(f"Found {len(article_sitemaps)} monthly article sitemaps")
            pending_sitemaps.extend(sorted(article_sitemaps, reverse=True))
            continue
        if kind != "urlset":
            raise ValueError(f"Expected a sitemap index or URL list at {url}")

        for item in root.findall("{*}url/{*}loc"):
            parsed = urlsplit((item.text or "").strip())
            if parsed.scheme not in {"https", "http"} or parsed.netloc not in {
                "www.nbcnews.com", "nbcnews.com"
            }:
                continue
            path = parsed.path.rstrip("/")
            if path.startswith("/select/"):
                continue
            match = ARTICLE_ID.search(path)
            if not match or NON_ARTICLE_SECTIONS.intersection(path.lower().split("/")):
                continue
            article_id = match.group(1).lower()
            headline = headline_key(path)
            if not headline or article_id in article_ids or headline in headlines:
                continue
            article_ids.add(article_id)
            headlines.add(headline)
            urls.append(NBC + path)
            if len(urls) == limit:
                return urls
        print(f"Unique new NBC URLs so far: {len(urls)}", flush=True)

    return urls


def main():
    parser = argparse.ArgumentParser(description="Collect article URLs from NBC News sitemaps.")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--delay", type=float, default=1.5, help="Seconds between requests")
    parser.add_argument("--max-sitemaps", type=int, default=40)
    parser.add_argument("--sitemap", default=SITEMAP_INDEX)
    parser.add_argument("--output", type=Path, default=Path("data/nbc_urls_sample.csv"))
    parser.add_argument("--exclude", type=Path, action="append", default=[], help="Extra CSV to deduplicate against")
    args = parser.parse_args()
    if args.limit < 1 or args.max_sitemaps < 1 or not 1 <= args.delay < float("inf"):
        parser.error("--limit and --max-sitemaps must be positive and --delay must be at least 1 second")
    exclusions = [Path("baseline/url_train.csv"), *args.exclude]
    if args.output.resolve() in {path.resolve() for path in exclusions}:
        parser.error("Choose an output file separate from the input CSVs")

    try:
        article_ids, headlines = read_exclusions(exclusions)
        robots = RobotFileParser(ROBOTS_URL)
        robots.parse(download(ROBOTS_URL).decode("utf-8-sig", errors="replace").splitlines())
        delay = max(args.delay, robots.crawl_delay(USER_AGENT) or 0)
        urls = collect(args.sitemap, robots, delay, args.limit, args.max_sitemaps, article_ids, headlines)
        if not urls:
            raise SystemExit("No new NBC articles found. Check the sitemap and the messages above.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["url"])
            writer.writerows([url] for url in urls)
    except HTTPError as error:
        raise SystemExit(f"HTTP {error.code} at {error.url}. Collection stopped.") from None
    except (OSError, URLError, ValueError, ET.ParseError) as error:
        raise SystemExit(f"Collection stopped: {error}") from None

    print(f"Saved {len(urls)} of {args.limit} requested URLs to {args.output}")


if __name__ == "__main__":
    main()
