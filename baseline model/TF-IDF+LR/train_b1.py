
"""Train and compare two B1 (TF-IDF + Logistic Regression)
models for CIS 5190 Project B.

Models:
    Generalized: C=3.0
    HighFit:     C=100.0

Run both models:
    python train_b1.py --csv ../../data_new/clean_urls.csv

Run only one model:
    python train_b1.py --csv ../../data_new/clean_urls.csv --variant generalized
    python train_b1.py --csv ../../data_new/clean_urls.csv --variant highfit

Output:
    model_generalized.pt
    model_highfit.pt
    b1_errors_generalized.csv
    b1_errors_highfit.csv
    b1_model_comparison.csv

Only model.py, preprocess.py, and the selected weights
are submitted to the leaderboard.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from model import MAX_FEATURES, Model
from preprocess import prepare_data


LABELS = ["FoxNews", "NBC"]

MODEL_CONFIGS = {
    "generalized": {
        "C": 3.0,
        "class_weight": None,
    },
    "highfit": {
        "C": 100.0,
        "class_weight": None,
    },
}


def load_dataset(csv_path: str) -> pd.DataFrame:
    """Load, clean, and deduplicate the training dataset."""

    texts, labels = prepare_data(csv_path)

    if len(texts) != len(labels):
        raise ValueError(
            "Preprocessing returned different numbers of texts and labels."
        )

    df = pd.DataFrame({
        "text": texts,
        "label": labels,
    })

    print(f"Original rows: {len(df)}")

    # Remove empty headlines and invalid labels.
    df = df[
        df["text"].str.strip().ne("")
        & df["label"].isin(LABELS)
    ].copy()

    # Remove headlines with conflicting labels.
    conflicts = df.groupby("text")["label"].nunique()
    conflicting_texts = conflicts[conflicts > 1].index

    if len(conflicting_texts):
        print(
            f"Dropping {len(conflicting_texts)} "
            "headlines with conflicting labels."
        )

        df = df[~df["text"].isin(conflicting_texts)]

    # Remove duplicate headlines.
    n_before = len(df)

    df = df.drop_duplicates(
        subset=["text"]
    ).reset_index(drop=True)

    print(f"Usable rows before deduplication: {n_before}")
    print(f"Duplicate rows removed: {n_before - len(df)}")
    print(f"Unique labeled headlines: {len(df)}")
    print(f"Class distribution: {df['label'].value_counts().to_dict()}")

    return df


def build_pipeline(
    seed: int,
    C: float,
    class_weight=None,
) -> Pipeline:
    """Build a TF-IDF + Logistic Regression pipeline."""

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                min_df=2,
                max_features=MAX_FEATURES,
                sublinear_tf=True,
            ),
        ),
        (
            "lr",
            LogisticRegression(
                C=C,
                max_iter=1000,
                random_state=seed,
                class_weight=class_weight,
            ),
        ),
    ])


def verify_predictions(
    model: Model,
    pipeline: Pipeline,
    texts: list[str],
    batch_size: int = 1024,
) -> None:
    """Verify that the submission model agrees with sklearn."""

    mismatch_count = 0

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]

        sklearn_preds = pipeline.predict(batch).tolist()
        custom_preds = model.predict(batch)

        if len(custom_preds) != len(sklearn_preds):
            raise RuntimeError(
                "The submitted model returned an incorrect "
                "number of predictions."
            )

        mismatch_count += sum(
            a != b
            for a, b in zip(custom_preds, sklearn_preds)
        )

    if mismatch_count:
        raise RuntimeError(
            f"Submitted Model disagrees with sklearn "
            f"on {mismatch_count} examples."
        )

    print(
        f"Prediction consistency verified on "
        f"{len(texts)} examples."
    )


def train_and_evaluate(
    name: str,
    config: dict,
    df: pd.DataFrame,
    X_train: pd.Series,
    X_val: pd.Series,
    y_train: pd.Series,
    y_val: pd.Series,
    seed: int,
    output_dir: Path,
) -> dict:
    """Train, evaluate, refit, and export one model variant."""

    C = config["C"]
    class_weight = config["class_weight"]

    print("\n" + "=" * 65)
    print(f"Training Model: B1-{name.upper()}")
    print("=" * 65)

    print(f"C: {C}")
    print(f"class_weight: {class_weight}")
    print("ngram_range: (1, 2)")
    print("min_df: 2")
    print(f"max_features: {MAX_FEATURES}")
    print("sublinear_tf: True")

    # ==========================================
    # 1. Train on the training split
    # ==========================================

    print("\n===== Training Validation Model =====")

    validation_pipeline = build_pipeline(
        seed=seed,
        C=C,
        class_weight=class_weight,
    )

    start_time = time.perf_counter()

    validation_pipeline.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    print(f"Training time: {training_time:.2f} seconds")

    # ==========================================
    # 2. Evaluate on training and validation sets
    # ==========================================

    train_pred = validation_pipeline.predict(X_train)
    y_pred = validation_pipeline.predict(X_val)

    train_acc = accuracy_score(y_train, train_pred)
    val_acc = accuracy_score(y_val, y_pred)

    generalization_gap = train_acc - val_acc

    vocabulary_size = len(
        validation_pipeline.named_steps["tfidf"].vocabulary_
    )

    print("\n===== Model Evaluation =====")

    print(f"Training Accuracy:   {train_acc:.4f}")
    print(f"Validation Accuracy: {val_acc:.4f}")
    print(f"Generalization Gap:  {generalization_gap:.4f}")
    print(f"Vocabulary Size:     {vocabulary_size}")

    print("\n===== Classification Report =====")

    print(
        classification_report(
            y_val,
            y_pred,
            labels=LABELS,
            digits=4,
            zero_division=0,
        )
    )

    print("\n===== Confusion Matrix =====")
    print("Rows: Actual labels")
    print("Columns: Predicted labels")
    print("Label order: FoxNews, NBC")

    print(
        confusion_matrix(
            y_val,
            y_pred,
            labels=LABELS,
        )
    )

    # ==========================================
    # 3. Error analysis
    # ==========================================

    print("\n===== Error Analysis =====")

    probabilities = validation_pipeline.predict_proba(X_val)

    eval_rows = pd.DataFrame({
        "headline": X_val.tolist(),
        "actual": y_val.tolist(),
        "predicted": y_pred,
        "confidence": probabilities.max(axis=1),
    })

    errors = eval_rows.loc[
        eval_rows["actual"] != eval_rows["predicted"]
    ].copy()

    errors = errors.sort_values(
        "confidence",
        ascending=False,
    )

    error_path = output_dir / f"b1_errors_{name}.csv"

    errors.to_csv(error_path, index=False)

    print(f"Validation samples: {len(X_val)}")
    print(f"Correct predictions: {len(X_val) - len(errors)}")
    print(f"Misclassified headlines: {len(errors)}")
    print(f"Saved error analysis to: {error_path}")

    # ==========================================
    # 4. Verify submission model compatibility
    # ==========================================

    print("\n===== Verifying Submission Model =====")

    check_model = Model()

    check_model.set_from_sklearn(
        validation_pipeline.named_steps["tfidf"],
        validation_pipeline.named_steps["lr"],
    )

    verify_predictions(
        model=check_model,
        pipeline=validation_pipeline,
        texts=X_val.tolist(),
    )

    # Release the validation model before full training.
    del check_model
    del validation_pipeline
    del probabilities
    del eval_rows

    # ==========================================
    # 5. Refit on the entire dataset
    # ==========================================

    print("\n===== Full Dataset Training =====")

    full_pipeline = build_pipeline(
        seed=seed,
        C=C,
        class_weight=class_weight,
    )

    start_time = time.perf_counter()

    full_pipeline.fit(
        df["text"],
        df["label"],
    )

    full_training_time = time.perf_counter() - start_time

    full_train_pred = full_pipeline.predict(df["text"])

    full_train_acc = accuracy_score(
        df["label"],
        full_train_pred,
    )

    print(f"Full training samples: {len(df)}")
    print(f"Full Training Accuracy: {full_train_acc:.4f}")
    print(f"Full training time: {full_training_time:.2f} seconds")

    # ==========================================
    # 6. Export model weights
    # ==========================================

    print("\n===== Exporting Model =====")

    final_model = Model()

    final_model.set_from_sklearn(
        full_pipeline.named_steps["tfidf"],
        full_pipeline.named_steps["lr"],
    )

    output_path = output_dir / f"model_{name}.pt"

    torch.save(
        final_model.state_dict(),
        output_path,
    )

    print(f"Saved PyTorch state_dict to: {output_path}")

    model_size_mb = output_path.stat().st_size / (1024 ** 2)

    print(f"Model file size: {model_size_mb:.2f} MB")

    # ==========================================
    # 7. Verify saved checkpoint
    # ==========================================

    print("\n===== Verifying Saved Checkpoint =====")

    restored_model = Model()

    restored_model.load_state_dict(
        torch.load(
            output_path,
            map_location="cpu",
            weights_only=True,
        ),
        strict=True,
    )

    restored_model.eval()

    # Use a reproducible random sample for checkpoint verification.
    test_texts = df["text"].sample(
        n=min(1024, len(df)),
        random_state=seed,
    ).tolist()

    verify_predictions(
        model=restored_model,
        pipeline=full_pipeline,
        texts=test_texts,
    )

    print("Checkpoint verification successful.")

    # ==========================================
    # 8. Return experiment results
    # ==========================================

    return {
        "model": f"B1-{name}",
        "C": C,
        "class_weight": (
            class_weight if class_weight is not None else "None"
        ),
        "ngram_range": "(1, 2)",
        "min_df": 2,
        "max_features": MAX_FEATURES,
        "sublinear_tf": True,
        "seed": seed,
        "dataset_size": len(df),
        "training_samples": len(X_train),
        "validation_samples": len(X_val),
        "training_accuracy": train_acc,
        "validation_accuracy": val_acc,
        "generalization_gap": generalization_gap,
        "misclassified_headlines": len(errors),
        "validation_vocab_size": vocabulary_size,
        "full_training_accuracy": full_train_acc,
        "full_vocab_size": int(final_model.n_features.item()),
        "training_time_s": training_time,
        "full_training_time_s": full_training_time,
        "model_size_mb": model_size_mb,
        "weights_file": output_path.name,
    }


def main() -> None:

    # ==========================================
    # 1. Parse arguments
    # ==========================================

    parser = argparse.ArgumentParser(
        description="Compare generalized and high-fit B1 models"
    )

    parser.add_argument(
        "--csv",
        default="url_train.csv",
        help="Labeled training URLs",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--variant",
        choices=["both", "generalized", "highfit"],
        default="both",
        help="Which model variant to train",
    )

    args = parser.parse_args()

    output_dir = Path(__file__).resolve().parent

    # ==========================================
    # 2. Load dataset
    # ==========================================

    print("\n===== Loading Dataset =====")

    df = load_dataset(args.csv)

    if df["label"].nunique() != 2:
        raise ValueError(
            "Training data must contain both FoxNews and NBC labels."
        )

    # ==========================================
    # 3. Train / Validation Split
    # ==========================================

    # Same split as previous Grid Search experiments,
    # assuming the dataset and row order are unchanged.

    X_train, X_val, y_train, y_val = train_test_split(
        df["text"],
        df["label"],
        test_size=0.2,
        random_state=args.seed,
        stratify=df["label"],
    )

    print("\n===== Dataset Split =====")

    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")

    print(
        f"Training distribution: "
        f"{y_train.value_counts().to_dict()}"
    )

    print(
        f"Validation distribution: "
        f"{y_val.value_counts().to_dict()}"
    )

    # ==========================================
    # 4. Train selected model variants
    # ==========================================

    if args.variant == "both":
        variants = ["generalized", "highfit"]
    else:
        variants = [args.variant]

    results = []

    for name in variants:

        result = train_and_evaluate(
            name=name,
            config=MODEL_CONFIGS[name],
            df=df,
            X_train=X_train,
            X_val=X_val,
            y_train=y_train,
            y_val=y_val,
            seed=args.seed,
            output_dir=output_dir,
        )

        results.append(result)

    # ==========================================
    # 5. Compare model performance
    # ==========================================

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        "validation_accuracy",
        ascending=False,
    ).reset_index(drop=True)

    if args.variant == "both":
        comparison_path = output_dir / "b1_model_comparison.csv"
    else:
        comparison_path = (
            output_dir / f"b1_results_{args.variant}.csv"
        )

    comparison.to_csv(
        comparison_path,
        index=False,
    )

    print("\n" + "=" * 65)
    print("FINAL MODEL COMPARISON")
    print("=" * 65)

    display_columns = [
        "model",
        "C",
        "class_weight",
        "training_accuracy",
        "validation_accuracy",
        "generalization_gap",
        "full_training_accuracy",
        "model_size_mb",
    ]

    print(
        comparison[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print(f"\nSaved model comparison to: {comparison_path}")

    print("\n===== Exported Models =====")

    for result in results:
        print(f"{result['model']}: {result['weights_file']}")

    print("\nAll selected models trained and exported successfully.")

    print(
        "IMPORTANT: Full-training accuracy is NOT "
        "an unbiased evaluation metric."
    )


if __name__ == "__main__":
    main()
