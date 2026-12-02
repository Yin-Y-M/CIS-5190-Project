"""Read Project B URL rows without passing publisher information to the model."""

import csv
import html
import re
from urllib.parse import unquote, urlparse

EXTENSION = re.compile(r"\.(html?|shtml|php)$", re.IGNORECASE)
SEPARATOR = re.compile(r"[-_]+")
DIGIT = re.compile(r"\d")


def read_example(value: str) -> tuple[str, str]:
    value = value.strip()
    label = ""
    if value.startswith("/"):
        # The evaluator has already extracted and URL-decoded the headline path.
        slug = value[1:]
    else:
        parsed = urlparse(value)
        host = parsed.netloc.lower()
        if "foxnews" in host:
            label = "FoxNews"
        elif "nbcnews" in host:
            label = "NBC"
        segments = [segment for segment in parsed.path.split("/") if segment]
        slug = EXTENSION.sub("", unquote(segments[-1])) if segments else ""

    words = [word for word in SEPARATOR.split(slug) if word and not DIGIT.search(word)]
    text = " ".join(html.unescape(" ".join(words)).casefold().split())
    return text, label


def prepare_data(csv_path: str) -> tuple[list[str], list[str]]:
    texts, labels = [], []
    with open(csv_path, encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if "url" not in (reader.fieldnames or []):
            raise ValueError(f"Expected a 'url' column in {csv_path}")
        for row in reader:
            text, label = read_example(row.get("url") or "")
            # Even a blank title needs one prediction at inference time.
            texts.append(text)
            labels.append(label)
    return texts, labels
