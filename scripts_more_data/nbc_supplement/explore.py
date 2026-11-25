import requests
import time
import xml.etree.ElementTree as ET
from urllib.robotparser import RobotFileParser

BASE = "https://www.foxnews.com"
UA = "CIS5190StudentProject"

session = requests.Session()
session.headers.update({"User-Agent": UA})

# Read robots.txt
response = session.get(BASE + "/robots.txt", timeout=30)
response.raise_for_status()

robots = RobotFileParser()
robots.parse(response.text.splitlines())

delay = max(5, robots.crawl_delay(UA) or 0)

# Sitemaps to explore
urls = [
    BASE + "/sitemap.xml",
    BASE + "/sitemap.xml?type=liveblogs",
    BASE + "/sitemap.xml?type=liveblogs&page=1",
    BASE + "/sitemap.xml?type=liveblogs&page=2",
    BASE + "/sitemap.xml?type=articles",
]

for url in urls:
    print("\n" + "=" * 60)
    print("URL:", url)

    if not robots.can_fetch(UA, url):
        print("Disallowed by robots.txt")
        continue

    time.sleep(delay)

    try:
        response = session.get(url, timeout=30)

        print("HTTP Status:", response.status_code)
        print("Response Size:", len(response.content))

        if response.status_code in (403, 429):
            print("Access restricted. Stopping.")
            break

        response.raise_for_status()

        root = ET.fromstring(response.content)
        kind = root.tag.split("}")[-1]

        links = [
            item.text
            for item in root.findall("./*/{*}loc")
            if item.text
        ]

        print("XML Type:", kind)
        print("XML Children:", len(root))
        print("Total URLs:", len(links))

        live_urls = [
            link for link in links
            if "/live-news/" in link
        ]

        print("Live News URLs:", len(live_urls))

        if kind == "sitemapindex":
            print("\nChild Sitemaps:")
            for link in links:
                print(link)

        elif links:
            print("\nSample URLs:")
            for link in links[:10]:
                print(link)

            if live_urls:
                print("\nSample Live News URLs:")
                for link in live_urls[:10]:
                    print(link)

        else:
            print("\nRaw XML:")
            print(response.text[:3000])

    except Exception as e:
        print("Error:", e)