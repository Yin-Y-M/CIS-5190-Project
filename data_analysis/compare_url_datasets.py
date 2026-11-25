"""Audit CIS 5190 Project B URL datasets (standard library only).

Example:
    python compare_url_datasets.py url_train.csv clean_urls.csv

Uses the same headline reduction as eval_project_b.py: remove hostname,
section, extension, and words containing digits; use only the final URL slug.
The year-in-URL report is NOT a publication-date report.
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from urllib.parse import unquote, urlparse


def source_from_row(row, url):
    host = urlparse(url).netloc.lower()
    if 'foxnews' in host:
        return 'FoxNews'
    if 'nbcnews' in host:
        return 'NBC'
    for key in ('source', 'label', 'outlet', 'publisher'):
        value = (row.get(key) or '').strip().lower().replace(' ', '')
        if 'fox' in value:
            return 'FoxNews'
        if 'nbc' in value:
            return 'NBC'
    return 'Unknown'


def headline_key(url):
    segments = [part for part in urlparse(url.strip()).path.split('/') if part]
    tail = unquote(segments[-1]) if segments else ''
    tail = re.sub(r'\.(?:html?|shtml|php)$', '', tail, flags=re.I)
    words = [w for w in re.split(r'[-_]+', tail)
             if w and not any(c.isdigit() for c in w)]
    return ' '.join(words).casefold().strip()


def content_type(url):
    parts = [x.lower() for x in urlparse(url).path.split('/') if x]
    if not parts:
        return 'unknown'
    if 'video' in parts or 'videos' in parts:
        return 'video'
    if 'slideshow' in parts or 'slideshows' in parts:
        return 'slideshow'
    if 'select' in parts or 'shopping' in parts:
        return 'shopping'
    if 'live-news' in parts or 'live-blog' in parts:
        return 'live'
    if '2024-elections' in parts or '2024-primary-elections' in parts:
        return 'election page'
    return 'other / article'


def read_file(path):
    rows = []
    with open(path, encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f'{path}: CSV is empty')
        url_column = next((c for c in reader.fieldnames
                           if c.strip().lower() in ('url', 'link', 'headline', 'title')), None)
        if not url_column:
            raise ValueError(f'{path}: expected a url, link, headline, or title column')
        for row in reader:
            value = (row.get(url_column) or '').strip()
            if not value:
                continue
            key = headline_key(value)
            # If headline text is directly present (no URL path or hyphens),
            # use the text as is; this is a fallback, not an evaluation-equivalent path.
            if not key and url_column.lower() in ('headline', 'title'):
                key = value.casefold()
            parts = [x for x in urlparse(value).path.split('/') if x]
            rows.append({
                'source': source_from_row(row, value), 'url': value,
                'headline': key, 'section': parts[0].lower() if len(parts) > 1 else '(not available)',
                'type': content_type(value),
                'years_in_url': set(re.findall(r'(?<!\d)(?:20[1-2]\d)(?!\d)', value)),
            })
    return rows


def print_group(label, rows):
    print(f'\n{label}: {len(rows):,} rows')
    if not rows:
        return
    by_source = Counter(r['source'] for r in rows)
    print('Source balance: ' + ', '.join(f'{k}={v:,} ({v/len(rows):.1%})' for k, v in by_source.most_common()))
    for source in sorted(by_source):
        group = [r for r in rows if r['source'] == source]
        titles = [r['headline'] for r in group if r['headline']]
        length = [len(t.split()) for t in titles]
        print(f'  {source}: rows={len(group):,}, unique headlines={len(set(titles)):,}, '
              f'empty={len(group)-len(titles)}, mean words={mean(length):.2f} '
              f'and median={median(length):.0f}' if length else f'  {source}: no valid headlines')
        for field, n in [('section', 12), ('type', 10)]:
            top = Counter(r[field] for r in group).most_common(n)
            print(f'    {field}: ' + '; '.join(f'{k} {v} ({v/len(group):.1%})' for k,v in top))
        year_counts = Counter(y for r in group for y in r['years_in_url'])
        print('    URL year mentions (NOT publication dates): ' +
              (', '.join(f'{yr}={n}' for yr,n in sorted(year_counts.items())) or 'none'))


def compare(a, b):
    print('\nOVERLAP (after leaderboard-style headline cleaning)')
    a_keys = {(r['source'], r['headline']) for r in a if r['source'] != 'Unknown' and r['headline']}
    b_known = [r for r in b if r['source'] != 'Unknown' and r['headline']]
    overlap = [r for r in b_known if (r['source'],r['headline']) in a_keys]
    print(f'New rows that also occur in teacher data: {len(overlap):,}/{len(b_known):,} known-source rows '
          f'({len(overlap)/len(b_known):.1%})' if b_known else 'Source labels are unknown: cannot reliably compare source-wise.')
    print('Examples of overlapping headlines:')
    for r in overlap[:12]:
        print(f'  [{r["source"]}] {r["headline"]}')
    print('Reminder: overlap and near-duplicates should be removed before evaluating out-of-sample.')


def main():
    ap = argparse.ArgumentParser(description='Analyze Project B teacher and newly collected URLs')
    ap.add_argument('teacher_csv', type=Path)
    ap.add_argument('new_csv', nargs='?', type=Path)
    args = ap.parse_args()
    teacher = read_file(args.teacher_csv)
    print_group('TEACHER', teacher)
    if args.new_csv is not None:
        new = read_file(args.new_csv)
        print_group('NEW', new)
        compare(teacher, new)


if __name__ == '__main__':
    main()
