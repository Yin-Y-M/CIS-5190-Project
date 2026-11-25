import csv
import argparse
from pathlib import Path
from urllib.parse import urlparse


def split_urls(input_csv):
    input_csv = Path(input_csv)
    fox_urls = []
    nbc_urls = []

    with input_csv.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ['url']:
            raise ValueError('Expected a single column named url.')

        for row in reader:
            url = row['url']
            host = urlparse(url.strip()).hostname or ''

            if host in ('foxnews.com', 'www.foxnews.com'):
                fox_urls.append(url)
            elif host in ('nbcnews.com', 'www.nbcnews.com'):
                nbc_urls.append(url)
            else:
                raise ValueError(f'Unexpected URL on line {reader.line_num}: {url}')

    for filename, urls in [('foxnews_train.csv', fox_urls),
                           ('nbcnews_train.csv', nbc_urls)]:
        output = input_csv.parent / filename
        if output.resolve() == input_csv.resolve():
            raise ValueError('Output must not overwrite input.')
        with output.open('w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['url'])
            writer.writerows([url] for url in urls)
        print(f'{output}: {len(urls)} URLs')

    print(f'Total: {len(fox_urls) + len(nbc_urls)} URLs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input_csv', nargs='?', default='url_train.csv')
    args = parser.parse_args()
    split_urls(args.input_csv)
