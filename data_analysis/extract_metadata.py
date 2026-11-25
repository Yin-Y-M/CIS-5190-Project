"""Audit publication dates of known Fox News / NBC News URLs.

Install: python -m pip install requests beautifulsoup4
Run from data_analysis/:
    python extract_metadata.py --sample-per-source 50
    python extract_metadata.py --input raw_urls.csv --sample-per-source 50
Run again without --sample-per-source to continue with all URLs.
By default, outputs are named after the input CSV and saved beside it.
"""
import argparse
import csv
import json
import random
import re
import time
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

DATA_DIR = Path(__file__).resolve().parent
USER_AGENT = "CIS5190StudentProject"
HOSTS = {"foxnews.com": "FoxNews", "www.foxnews.com": "FoxNews",
         "nbcnews.com": "NBC", "www.nbcnews.com": "NBC"}
FIELDS = ["url", "source", "url_section", "content_type", "schema_type",
          "headline", "date_published", "date_published_raw", "date_source",
          "date_modified", "date_modified_raw", "date_conflict", "final_url",
          "http_status", "status", "error"]
REDIRECTS = {301, 302, 303, 307, 308}


def source_of(url):
    return HOSTS.get(urlsplit(url).hostname, "")


def url_section(url):
    return next(iter(p for p in urlsplit(url).path.split("/") if p), "")


def changed_article(original, final):
    """Flag redirects to a different article; ignore cosmetic URL changes."""
    def identity(url):
        path = urlsplit(url).path.rstrip("/").lower()
        match = re.search(r"-(?:rcna|ncna|n)\d+$", path)
        return (match.group(0) if match else "", path)
    old_id, old_path = identity(original)
    new_id, new_path = identity(final)
    if old_id and new_id:
        return old_id != new_id
    return old_path != new_path


def parse_date(value):
    """Return ISO calendar date, keeping the publisher's local date if given."""
    if not isinstance(value, str):
        return ""
    value = value.strip()
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            result = date.fromisoformat(value)
        elif re.match(r"^\d{4}-\d{2}-\d{2}[Tt ]\d", value):
            result = datetime.fromisoformat(value.replace("Z", "+00:00")).date()
        else:
            return ""
        if not 1990 <= result.year <= date.today().year + 1:
            return ""
        return result.isoformat()
    except ValueError:
        return ""


def types_of(node):
    types = node.get("@type", [])
    if isinstance(types, str):
        types = [types]
    return [t.rsplit("/", 1)[-1] for t in types if isinstance(t, str)] if isinstance(types, list) else []


def schema_nodes(value):
    """Only top-level / graph / mainEntity nodes, not related article lists."""
    if isinstance(value, list):
        for item in value:
            yield from schema_nodes(item)
    elif isinstance(value, dict):
        yield value
        for key in ("@graph", "mainEntity"):
            if key in value:
                yield from schema_nodes(value[key])


def content_type(url, schema_type):
    parts = set(urlsplit(url).path.lower().split("/"))
    if parts.intersection({"video", "videos"}) or schema_type == "VideoObject":
        return "video"
    if "select" in parts:
        return "shopping"
    if parts.intersection({"slideshow", "slideshows"}):
        return "slideshow"
    if parts.intersection({"live-news", "live-blog"}) or schema_type == "LiveBlogPosting":
        return "live"
    if schema_type.endswith("Article") or schema_type in {"BlogPosting", "Report", "OpinionNewsArticle"}:
        return "article"
    return "unknown"


def extract_metadata(html, url):
    soup = BeautifulSoup(html, "html.parser")
    # Keep first values for ordinary page-level metadata.
    meta = {}
    for tag in soup.find_all("meta"):
        for attr in ("property", "name", "itemprop"):
            key = tag.get(attr)
            value = tag.get("content")
            if isinstance(key, str) and isinstance(value, str) and value.strip():
                meta.setdefault(key.lower(), value.strip())

    def normalize_url(value):
        if isinstance(value, dict):
            value = value.get("@id") or value.get("url")
        if not isinstance(value, str) or not value:
            return ""
        p = urlsplit(urljoin(url, value))
        return (p.hostname or "").removeprefix("www.") + p.path.rstrip("/")

    canonical = soup.find("link", rel="canonical")
    page_urls = {normalize_url(url)}
    if canonical and canonical.get("href"):
        page_urls.add(normalize_url(canonical["href"]))
    nodes = []
    gallery_types = {"ImageGallery", "MediaGallery", "CollectionPage"} if content_type(url, "") == "slideshow" else set()
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or script.get_text())
        except (ValueError, TypeError):
            continue
        for node in schema_nodes(data):
            types = types_of(node)
            relevant = [t for t in types if t.endswith("Article") or t in
                        {"BlogPosting", "LiveBlogPosting", "VideoObject", "Report"} or t in gallery_types]
            if not relevant:
                continue
            explicit_urls = {normalize_url(node.get(k)) for k in ("url", "mainEntityOfPage", "@id")} - {""}
            if explicit_urls and not explicit_urls.intersection(page_urls):
                continue  # likely a different article or an embedded video
            rank = (bool(explicit_urls.intersection(page_urls)), relevant[0] != "VideoObject")
            nodes.append((rank, relevant[0], node))
    nodes.sort(key=lambda x: x[0], reverse=True)
    # Select one main schema object, rather than accidentally dating a related item.
    schema_type, node = (nodes[0][1], nodes[0][2]) if nodes else ("", {})

    published = [(f"meta:{k}", meta.get(k)) for k in
                 ("article:published_time", "datepublished", "parsely-pub-date", "pubdate", "publication_date")]
    published.append((f"jsonld:{schema_type}.datePublished", node.get("datePublished")))
    # Only use a time element explicitly marked datePublished. Never a generic <time>.
    for tag in soup.find_all("time", attrs={"itemprop": "datePublished"}):
        published.append(("time:itemprop=datePublished", tag.get("datetime") or tag.get_text(strip=True)))
    modified = [("meta:article:modified_time", meta.get("article:modified_time")),
                ("meta:datemodified", meta.get("datemodified")),
                (f"jsonld:{schema_type}.dateModified", node.get("dateModified"))]

    valid = [(key, raw, parse_date(raw)) for key, raw in published if parse_date(raw)]
    origin, raw, pub = valid[0] if valid else ("", "", "")
    mod = next(((raw, parse_date(raw)) for _, raw in modified if parse_date(raw)), ("", ""))
    conflict = len({day for _, _, day in valid}) > 1
    diagnostics = ""
    if conflict or not pub:
        diagnostics = json.dumps({
            "publication_candidates": [
                {"field": key, "raw": raw_value, "parsed": parse_date(raw_value)}
                for key, raw_value in published if raw_value is not None
            ],
            "schema_type": schema_type,
        }, ensure_ascii=False)
    headline = node.get("headline") or meta.get("og:title") or meta.get("twitter:title")
    if not headline:
        h1 = soup.find("h1")
        headline = h1.get_text(" ", strip=True) if h1 else ""
    return {"headline": headline if isinstance(headline, str) else "",
            "schema_type": schema_type, "content_type": content_type(url, schema_type),
            "date_published": pub, "date_published_raw": raw, "date_source": origin,
            "date_modified_raw": mod[0], "date_modified": mod[1],
            "date_conflict": int(conflict), "error": diagnostics,
            "status": "date_conflict" if conflict else "ok" if pub else "date_not_found"}


class FetchError(Exception):
    def __init__(self, status, message, http_status=""):
        super().__init__(message)
        self.status = status
        self.http_status = http_status


class Fetcher:
    def __init__(self, delay):
        self.delay = delay
        self.last_request = None
        self.rules = {}
        self.host_delays = {}
        self.blocked = set()
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT

    def request(self, url):
        host = urlsplit(url).hostname
        delay = max(self.delay, self.host_delays.get(host, 0))
        if self.last_request is not None:
            time.sleep(max(0, delay - (time.monotonic() - self.last_request)))
        try:
            response = self.session.get(url, timeout=(10, 25), allow_redirects=False)
        finally:
            self.last_request = time.monotonic()
        return response

    def check_robots(self, url):
        p = urlsplit(url)
        origin = f"{p.scheme}://{p.netloc}"
        if origin not in self.rules:
            robots_url = origin + "/robots.txt"
            parser = RobotFileParser(robots_url)
            try:
                response = self.request(robots_url)
            except requests.RequestException as e:
                self.blocked.add(source_of(url))
                raise FetchError("robots_unavailable", str(e)) from e
            if response.status_code == 200:
                parser.parse(response.text.splitlines())
            elif response.status_code in (404, 410):
                parser.parse([])
            else:
                # Do not guess permission if the robots request failed or redirected.
                self.blocked.add(source_of(url))
                raise FetchError("robots_unavailable", "robots.txt unavailable or redirected; stopping requests to source", response.status_code)
            self.rules[origin] = parser
            rate = parser.request_rate(USER_AGENT)
            rate_delay = rate.seconds / rate.requests if rate and rate.requests else 0
            self.host_delays[p.hostname] = max(parser.crawl_delay(USER_AGENT) or 0, rate_delay)
        if not self.rules[origin].can_fetch(USER_AGENT, url):
            raise FetchError("robots_disallowed", "Disallowed by robots.txt")

    def fetch(self, url):
        original_source = source_of(url)
        for _ in range(6):
            if urlsplit(url).scheme not in ("https", "http") or source_of(url) != original_source or not original_source:
                raise FetchError("unsupported_redirect", "Redirect outside allowed news source")
            self.check_robots(url)
            response = self.request(url)
            code = response.status_code
            if code in REDIRECTS:
                if not response.headers.get("Location"):
                    raise FetchError("http_error", "Redirect without Location", code)
                url = urljoin(url, response.headers["Location"])
                continue
            if code in (401, 403, 429, 503):
                self.blocked.add(original_source)
                raise FetchError("source_paused", "Access restricted or service unavailable; stopping requests to source", code)
            if code != 200:
                raise FetchError("http_error", f"HTTP {code}", code)
            if "html" not in response.headers.get("Content-Type", "").lower():
                raise FetchError("non_html", "Response is not HTML", code)
            return response
        raise FetchError("redirect_limit", "Too many redirects")


def read_urls(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if "url" not in (reader.fieldnames or []):
            raise ValueError("Input CSV must have a url column")
        return list(dict.fromkeys(row["url"].strip() for row in reader if row.get("url", "").strip()))


def load_results(path):
    if not path.exists() or path.stat().st_size == 0:
        return {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Unexpected columns in {path}; choose a new output file")
        return {row["url"]: row for row in reader if row.get("url") and row.get("status")}


def save_row(path, row, results):
    # Append normally; atomically replace on retry to avoid duplicate rows.
    path.parent.mkdir(parents=True, exist_ok=True)
    if row["url"] in results:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows({**results, row["url"]: row}.values())
        tmp.replace(path)
    else:
        header = not path.exists() or path.stat().st_size == 0
        with path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if header:
                writer.writeheader()
            writer.writerow(row)
    results[row["url"]] = row


def summary(results, urls):
    print("\n=== Publication date coverage (entire input) ===")
    for source in ("FoxNews", "NBC", ""):
        group = [u for u in urls if source_of(u) == source]
        if not group:
            continue
        rows = [results[u] for u in group if u in results]
        # Exclude conflicting dates from summary until manually reviewed.
        valid = [r for r in rows if r["status"] == "ok" and r["date_published"]]
        print(f"\n{source or 'Other'}: {len(rows)}/{len(group)} attempted; {len(valid)} non-conflicting dates")
        print("Statuses:", dict(Counter(r["status"] for r in rows)))
        print("Year counts:", dict(sorted(Counter(r["date_published"][:4] for r in valid).items())))
        print("Month counts:", dict(sorted(Counter(r["date_published"][:7] for r in valid).items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA_DIR / "baseline_url_train.csv",
                        help="Input CSV (default: baseline_url_train.csv beside this script)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output CSV (default: <input stem>_metadata.csv beside input)")
    parser.add_argument("--sample-per-source", type=int, default=None, help="Random pilot sample per outlet; omit for all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--delay", type=float, default=2.0, help="Minimum seconds between HTTP requests (at least 1)")
    parser.add_argument("--retry-failed", action="store_true", help="Retry saved failures on a later run; does not retry successful or conflicting dates")
    parser.add_argument("--review-problems", action="store_true",
                        help="Only revisit previously saved date_conflict and date_not_found rows; skip unattempted URLs and HTTP errors")
    args = parser.parse_args()
    if not args.input.is_absolute() and not args.input.exists():
        args.input = DATA_DIR / args.input
    if args.output is None:
        args.output = args.input.with_name(args.input.stem + "_metadata.csv")
    if not 1 <= args.delay < float("inf") or (args.sample_per_source is not None and args.sample_per_source < 1):
        parser.error("--delay must be at least 1 and finite; sample size must be positive")
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files")
    urls = read_urls(args.input)
    results = load_results(args.output)
    if set(results) - set(urls):
        parser.error("Output contains URLs absent from input; choose a separate output file")
    selected = urls
    if args.sample_per_source is not None:
        rng = random.Random(args.seed)
        selected = []
        for source in ("FoxNews", "NBC"):
            group = [u for u in urls if source_of(u) == source]
            selected.extend(rng.sample(group, min(len(group), args.sample_per_source)))
        rng.shuffle(selected)
    if args.review_problems:
        pending = [u for u in selected if u in results and
                   results[u]["status"] in ("date_conflict", "date_not_found")]
    else:
        pending = [u for u in selected if u not in results or
                   (args.retry_failed and results[u]["status"] not in ("ok", "date_conflict", "redirected_article"))]
    print(f"Input: {len(urls)} unique URLs; selected: {len(selected)}; pending: {len(pending)}", flush=True)
    fetcher = Fetcher(args.delay)
    skipped = Counter()
    try:
        for i, url in enumerate(pending, 1):
            source = source_of(url)
            if source in fetcher.blocked:
                skipped[source] += 1
                continue  # leave unattempted rows for a later run
            row = dict.fromkeys(FIELDS, "")
            row.update(url=url, source=source, url_section=url_section(url), content_type=content_type(url, ""))
            try:
                if not source:
                    raise FetchError("unsupported_url", "Only Fox News and NBC News are supported")
                response = fetcher.fetch(url)
                row.update(final_url=response.url, http_status=response.status_code)
                row.update(extract_metadata(response.text, response.url))
                if changed_article(url, response.url):
                    diagnostics = row.get("error") or ""
                    row.update(status="redirected_article",
                               content_type=content_type(url, ""),
                               error="Original URL redirects to a different article/path; date belongs to destination. " + diagnostics)
            except FetchError as e:
                row.update(status=e.status, error=str(e), http_status=e.http_status)
            except requests.RequestException as e:
                row.update(status="request_error", error=str(e))
            save_row(args.output, row, results)
            print(f"[{i}/{len(pending)}] {source}: {row['status']} {row['date_published']}", flush=True)
    except KeyboardInterrupt:
        print("\nStopped. Saved rows can be resumed.")
    finally:
        fetcher.session.close()
        if skipped:
            print("Unattempted due to source pause:", dict(skipped))
        summary(results, urls)
        print("Output:", args.output)


if __name__ == "__main__":
    main()
