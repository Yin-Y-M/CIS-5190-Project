"""Collect supplementary raw NBC URL entries from public sitemaps (no article requests)."""
import argparse
import csv
import gzip
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import requests

BASE = 'https://www.nbcnews.com'
INDEX = BASE + '/sitemap/nbcnews/sitemap-index'
SPECIAL = {
    BASE + '/politics/election-results/sitemap.xml': 'election',
    BASE + '/sitemap/nbcnews/sitemap-static.xml': 'static',
    BASE + '/sitemap/nbcnews/sitemap-curations': 'curations',
}
USER_AGENT = 'CIS5190StudentProject'
MONTHLY = re.compile(r'/sitemap/nbcnews/sitemap-(\d{4})-(\d{2})-(article|video|slideshow)\.xml(?:\.gz)?')
FIELDS = ['url', 'sitemap_type', 'year', 'month', 'section', 'sitemap_lastmod', 'sitemap_url']


def allowed_host(url):
    p = urlsplit(url)
    return p.scheme == 'https' and p.netloc == 'www.nbcnews.com'


def parse_xml(body):
    if body.startswith(b'\x1f\x8b'):
        body = gzip.decompress(body)
    return ET.fromstring(body)


def locations(root, tag):
    return [x.text.strip() for x in root.findall(f'./{{*}}{tag}/{{*}}loc') if x.text and x.text.strip()]


# def select_sitemaps(root, start_year, end_year):
#     if root.tag.rsplit('}', 1)[-1] != 'sitemapindex':
#         raise ValueError('Expected a sitemap index')
#     links = locations(root, 'sitemap')
#     # jobs = []
#     # for url, kind in SPECIAL.items():
#     #     if url in links:
#     #         jobs.append((url, kind, '', ''))
#     #     else:
#     #         print(f'WARNING: special sitemap not listed: {url}', flush=True)
#     monthly = []
#     for url in links:
#         if not allowed_host(url):
#             continue
#         match = MONTHLY.fullmatch(urlsplit(url).path)
#         if match:
#             year, month, kind = match.groups()
#             if kind == 'slideshow' and end_year <= int(year) <= start_year and 1 <= int(month) <= 12:
#                 monthly.append((url, kind, year, month))
#     monthly.sort(key=lambda j: (-int(j[2]), -int(j[3])))
#     return jobs + monthly
def select_sitemaps(root, start_year, end_year):
    if root.tag.rsplit('}', 1)[-1] != 'sitemapindex':
        raise ValueError('Expected a sitemap index')

    links = locations(root, 'sitemap')
    monthly = []

    for url in links:
        if not allowed_host(url):
            continue

        match = MONTHLY.fullmatch(urlsplit(url).path)

        if match:
            year, month, kind = match.groups()

            if (
                kind in {'article', 'video'}
                and end_year <= int(year) <= start_year
                and 1 <= int(month) <= 12
            ):
                monthly.append((url, kind, year, month))

    monthly.sort(key=lambda j: (-int(j[2]), -int(j[3])))

    return monthly


def rows_from_sitemap(root, job):
    if root.tag.rsplit('}', 1)[-1] != 'urlset':
        raise ValueError('Expected a URL list')
    sitemap_url, kind, year, month = job
    for entry in root.findall('./{*}url'):
        url = (entry.findtext('{*}loc') or '').strip()
        if not url:
            continue
        parts = urlsplit(url).path.strip('/').split('/')
        yield (url, kind, year, month, parts[0],
               (entry.findtext('{*}lastmod') or '').strip(), sitemap_url)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start-year', type=int, default=2020)
    parser.add_argument('--end-year', type=int, default=2019)
    parser.add_argument('--delay', type=float, default=5)
    parser.add_argument('--max-sitemaps', type=int, default=None)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'nbc_extended_raw.csv')
    args = parser.parse_args()
    if not 1 <= args.end_year <= args.start_year <= 9999:
        parser.error('Invalid year range')
    if not 1 <= args.delay < float('inf'):
        parser.error('Delay must be at least one second')
    if args.max_sitemaps is not None and args.max_sitemaps < 1:
        parser.error('max-sitemaps must be positive')
    if args.output.exists():
        parser.error('Output already exists; choose another path to avoid overwriting it')

    with requests.Session() as session:
        session.headers['User-Agent'] = USER_AGENT
        def download(url):
            if not allowed_host(url):
                raise ValueError(f'Unexpected sitemap host: {url}')
            response = session.get(url, timeout=30, allow_redirects=False)
            if response.status_code != 200:
                raise RuntimeError(f'HTTP {response.status_code} at {url}; stopping collection')
            return response.content

        robots = RobotFileParser()
        robots.parse(download(BASE + '/robots.txt').decode('utf-8-sig').splitlines())
        delay = max(5, args.delay, robots.crawl_delay(USER_AGENT) or 0)
        rate = robots.request_rate(USER_AGENT)
        if rate and rate.requests > 0:
            delay = max(delay, rate.seconds / rate.requests)

        def fetch_sitemap(url):
            if not robots.can_fetch(USER_AGENT, url):
                raise RuntimeError(f'Blocked by robots.txt: {url}')
            time.sleep(delay)
            return parse_xml(download(url))

        jobs = select_sitemaps(fetch_sitemap(INDEX), args.start_year, args.end_year)
        if not jobs:
            raise RuntimeError('No matching sitemaps found')
        print(f'Found {len(jobs)} selected sitemaps', flush=True)
        if args.max_sitemaps is not None:
            jobs = jobs[:args.max_sitemaps]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        total = 0
        with args.output.open('x', encoding='utf-8', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(FIELDS)
            file.flush()
            for i, job in enumerate(jobs, 1):
                root = fetch_sitemap(job[0])
                rows = list(rows_from_sitemap(root, job))
                writer.writerows(rows)
                file.flush()
                total += len(rows)
                print(f'[{i}/{len(jobs)}] {job[1]} {job[2]}-{job[3]}: {len(rows)} URLs | total {total}', flush=True)
        print(f'Saved {total} raw URLs to {args.output}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (requests.RequestException, ET.ParseError, OSError, ValueError, RuntimeError) as e:
        raise SystemExit(f'Collection stopped: {e}')
