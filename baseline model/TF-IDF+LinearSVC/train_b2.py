"""Fit B2 once on B1's training split and export the leaderboard checkpoint."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from model import Model

HERE = Path(__file__).resolve().parent
B1 = HERE.parent / "TF-IDF+LR"
SEED = 42


def evaluate_urls(csv_path: Path, output: Path, validation_texts: list[str]) -> None:
    """Pass the original URLs for B1's held-out rows to the official evaluator."""
    from preprocess import _slug_to_text
    from urllib.parse import urlparse

    url_by_text = {}
    with csv_path.open(newline="") as source:
        for row in csv.DictReader(source):
            url = row["url"]
            parsed = urlparse(url)
            host = parsed.netloc.lower()
            if "foxnews" in host or "nbcnews" in host:
                url_by_text.setdefault(_slug_to_text(parsed.path), url)

    with TemporaryDirectory() as directory:
        validation_csv = Path(directory) / "validation.csv"
        with validation_csv.open("x", newline="") as destination:
            writer = csv.writer(destination)
            writer.writerow(["url"])
            writer.writerows([url_by_text[text]] for text in validation_texts)
        subprocess.run([
            sys.executable, "-B", str(HERE.parents[1] / "eval_project_b.py"),
            "--model", str(HERE / "model.py"),
            "--preprocess", str(HERE / "preprocess.py"),
            "--weights", str(output),
            "--csv", str(validation_csv),
        ], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "model_clean.pt")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    # Import B1 for training only. Keep its original preprocessing module local to
    # its dataset loader, while the leaderboard loads B2's standalone copy.
    sys.path.insert(0, str(B1))
    try:
        from train_b1 import build_pipeline, load_dataset
    finally:
        sys.path.pop(0)

    csv_path = B1 / "clean_urls.csv"
    dataset = load_dataset(str(csv_path))
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        dataset["text"], dataset["label"], test_size=0.2,
        random_state=SEED, stratify=dataset["label"],
    )
    pipeline = build_pipeline(SEED)
    pipeline.steps[-1] = ("svc", LinearSVC(C=0.1, random_state=SEED))
    pipeline.fit(train_texts, train_labels)
    expected = pipeline.predict(val_texts).tolist()

    model = Model()
    model.set_from_sklearn(pipeline.named_steps["tfidf"], pipeline.named_steps["svc"])
    with args.output.open("xb") as destination:
        torch.save(model.state_dict(), destination)

    restored = Model()
    restored.load_state_dict(torch.load(args.output, map_location="cpu", weights_only=True))
    validation_texts = val_texts.tolist()
    if restored.predict(validation_texts) != expected:
        raise RuntimeError("Reloaded B2 disagrees with LinearSVC on the validation split.")
    print(f"Train: {len(train_texts)} | Validation: {len(val_texts)}", flush=True)
    print(f"Held-out validation accuracy: {accuracy_score(val_labels, expected):.6f}", flush=True)
    print("Reloaded B2 matches LinearSVC on every validation headline.", flush=True)
    evaluate_urls(csv_path, args.output, validation_texts)


if __name__ == "__main__":
    main()
