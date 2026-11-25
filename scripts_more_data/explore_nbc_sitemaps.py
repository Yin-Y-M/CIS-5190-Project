
import requests
import xml.etree.ElementTree as ET
import gzip
import time
from urllib.robotparser import RobotFileParser

BASE = "https://www.nbcnews.com"
USER_AGENT = "CIS5190StudentProject"

session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})

# Read robots.txt
response = session.get(BASE + "/robots.txt", timeout=30)
response.raise_for_status()

robots = RobotFileParser()
robots.parse(response.text.splitlines())

sitemaps = robots.site_maps() or []
delay = max(5, robots.crawl_delay(USER_AGENT) or 0)

print("Sitemaps found:", len(sitemaps))

for url in sitemaps:
    print("\n" + "=" * 60)
    print(url)

    if not robots.can_fetch(USER_AGENT, url):
        print("Disallowed by robots.txt")
        continue

    time.sleep(delay)

    try:
        response = session.get(url, timeout=30)

        if response.status_code in (403, 429):
            print("Access restricted. Stopping.")
            break

        response.raise_for_status()

        content = response.content
        if content.startswith(b"\x1f\x8b"):
            content = gzip.decompress(content)

        root = ET.fromstring(content)
        kind = root.tag.split("}")[-1]

        links = [
            item.text for item in root.findall("./*/{*}loc")
            if item.text
        ]

        print("Type:", kind)
        print("Total entries:", len(links))

        if kind == "sitemapindex":
            # Show all child sitemap URLs
            for link in links:
                print(link)
        else:
            # Show sample article URLs
            for link in links[:10]:
                print(link)

    except Exception as e:
        print("Error:", e)
        break
