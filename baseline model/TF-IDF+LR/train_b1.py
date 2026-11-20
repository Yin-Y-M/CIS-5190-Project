"""Train/validate TF-IDF + Logistic Regression, export leaderboard model.pt.

Usage:
    python train_b1.py --csv url_train.csv --output model.pt

Keep model.py and preprocess.py in the same directory as this script.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from model import MAX_FEATURES, Model
from preprocess import prepare_data  # Reuse the instructor's preprocessing.

LABELS = ["FoxNews", "NBC"]


def load_dataset(csv_path: str) -> pd.DataFrame:
    texts, labels = prepare_data(csv_path)
    if len(texts) != len(labels):
        raise ValueError("Preprocessing returned different numbers of texts and labels.")

    df = pd.DataFrame({"text": texts, "label": labels})
    df = df[df["text"].str.strip().ne("") & df["label"].isin(LABELS)].copy()

    # Contradictory headlines cannot be reliably assigned to one outlet.
    conflicts = df.groupby("text")["label"].nunique()
    conflicting_texts = conflicts[conflicts > 1].index
    if len(conflicting_texts):
        print(f"Dropping {len(conflicting_texts)} headlines with conflicting labels.")
        df = df[~df["text"].isin(conflicting_texts)]

    n_before = len(df)
    # Deduplicate BEFORE splitting to avoid exact headline leakage.
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    print(f"Usable rows before deduplication: {n_before}")
    print(f"Unique labeled headlines: {len(df)}")
    print(f"Class distribution: {df['label'].value_counts().to_dict()}")
    return df


def build_pipeline(seed: int) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),  # Unigrams and bigrams
                min_df=2,
                max_features=MAX_FEATURES,
                sublinear_tf=True,
            )),
            ("lr", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="TF-IDF + LR baseline for Project B")
    parser.add_argument("--csv", default="url_train.csv", help="Labeled training URLs")
    parser.add_argument("--output", default="model.pt", help="PyTorch state_dict output")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = load_dataset(args.csv)
    if df["label"].nunique() != 2:
        raise ValueError("Training data must contain both FoxNews and NBC labels.")

    X_train, X_val, y_train, y_val = train_test_split(
        df["text"], df["label"], test_size=0.2,
        random_state=args.seed, stratify=df["label"]
    )
    print(f"Train: {len(X_train)} | Validation: {len(X_val)}")

    # Validation experiment: TF-IDF vocabulary and IDF fit on TRAIN ONLY.
    validation_pipeline = build_pipeline(args.seed)
    validation_pipeline.fit(X_train, y_train)
    y_pred = validation_pipeline.predict(X_val)
    print(f"\nHeld-out validation accuracy: {accuracy_score(y_val, y_pred):.4f}")
    print(classification_report(y_val, y_pred, labels=LABELS, digits=4))
    print("Confusion matrix (rows/columns: FoxNews, NBC):")
    print(confusion_matrix(y_val, y_pred, labels=LABELS))

    # Verify serialization parity on held-out examples (before full-data refit).
    check_model = Model()
    check_model.set_from_sklearn(
        validation_pipeline.named_steps["tfidf"], validation_pipeline.named_steps["lr"]
    )
    custom_preds = check_model.predict(X_val.tolist())
    if custom_preds != list(y_pred):
        count = sum(a != b for a, b in zip(custom_preds, y_pred))
        raise RuntimeError(f"Submitted Model disagrees with sklearn on {count} examples.")
    print("PyTorch-compatible predict() agrees with sklearn on every validation example.")

    # Refit on ALL deduplicated training data for the final leaderboard model.
    full_pipeline = build_pipeline(args.seed)
    full_pipeline.fit(df["text"], df["label"])
    final_model = Model()
    final_model.set_from_sklearn(
        full_pipeline.named_steps["tfidf"], full_pipeline.named_steps["lr"]
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(final_model.state_dict(), output)

    # Load the exact format the course evaluator uses; verify it preserves predictions.
    restored_model = Model()
    restored_model.load_state_dict(torch.load(output, map_location="cpu", weights_only=True))
    test_texts = df["text"].iloc[:64].tolist()
    if restored_model.predict(test_texts) != list(full_pipeline.predict(test_texts)):
        raise RuntimeError("model.pt did not reproduce sklearn predictions after loading.")
    print(f"\nTrained final model on {len(df)} unique headlines.")
    print(f"Vocabulary size: {int(final_model.n_features.item())}")
    print(f"Saved PyTorch state_dict to: {output}")
    print("Verified that model.pt loads and reproduces sklearn predictions.")
    print("IMPORTANT: The full-training CSV is NOT an unbiased evaluation set.")


if __name__ == "__main__":
    main()
