"""Train and tune B1 (TF-IDF + Logistic Regression) for CIS 5190 Project B.

Run from the directory containing model.py, preprocess.py, and url_train.csv:
    python train_b1.py --csv url_train.csv --output model.pt

Only model.py, preprocess.py, and model.pt are submitted to the leaderboard.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from model import MAX_FEATURES, Model
from preprocess import prepare_data

LABELS = ["FoxNews", "NBC"]


def load_dataset(csv_path: str) -> pd.DataFrame:
    texts, labels = prepare_data(csv_path)
    if len(texts) != len(labels):
        raise ValueError("Preprocessing returned different numbers of texts and labels.")

    df = pd.DataFrame({"text": texts, "label": labels})
    df = df[df["text"].str.strip().ne("") & df["label"].isin(LABELS)].copy()
    conflicts = df.groupby("text")["label"].nunique()
    conflicting_texts = conflicts[conflicts > 1].index
    if len(conflicting_texts):
        print(f"Dropping {len(conflicting_texts)} headlines with conflicting labels.")
        df = df[~df["text"].isin(conflicting_texts)]

    n_before = len(df)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    print(f"Usable rows before deduplication: {n_before}")
    print(f"Unique labeled headlines: {len(df)}")
    print(f"Class distribution: {df['label'].value_counts().to_dict()}")
    return df


def build_pipeline(seed: int) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=2,
            max_features=MAX_FEATURES,
            sublinear_tf=True,
        )),
        ("lr", LogisticRegression(
            C=10.0,
            max_iter=1000,
            random_state=seed,
            class_weight="balanced",
        )),
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description="B1: TF-IDF + LR, CV tuning and leaderboard export")
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--val-csv", required=True)
    parser.add_argument("--output", default="model.pt", help="PyTorch state_dict output")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=2,
                        help="Number of parallel CV workers (use 1 for less memory)")
    args = parser.parse_args()

    # df = load_dataset(args.csv)
    # if df["label"].nunique() != 2:
    #     raise ValueError("Training data must contain both FoxNews and NBC labels.")

    # # Use exactly the same held-out split as the original B1 (seed=42).
    # X_train, X_val, y_train, y_val = train_test_split(
    #     df["text"], df["label"], test_size=0.2,
    #     random_state=args.seed, stratify=df["label"]
    # )
    # print(f"Train: {len(X_train)} | Validation: {len(X_val)}")
    train_df = load_dataset(args.train_csv)
    val_df = load_dataset(args.val_csv)

    if train_df["label"].nunique() != 2:
        raise ValueError("Training data must contain both labels.")

    if val_df["label"].nunique() != 2:
        raise ValueError("Validation data must contain both labels.")

    X_train = train_df["text"]
    y_train = train_df["label"]

    X_val = val_df["text"]
    y_val = val_df["label"]

    print(f"Train: {len(X_train)} | Validation: {len(X_val)}")

    # Grid search happens ONLY within X_train. Each CV fold fits its own TF-IDF.
    # param_grid = {
    #     "tfidf__min_df": [2, 3],
    #     "lr__C": [0.1, 1.0, 10.0],
    # }
    # cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=args.seed)
    # search = GridSearchCV(
    #     estimator=build_pipeline(args.seed),
    #     param_grid=param_grid,
    #     scoring="accuracy",
    #     cv=cv,
    #     n_jobs=args.n_jobs,
    #     refit=True,
    #     return_train_score=True,
    #     verbose=2,
    # )
    # print("\nRunning GridSearchCV: 15 parameter combinations x 5 folds = 75 fits...")
    # search.fit(X_train, y_train)
    # print(f"Best CV parameters: {search.best_params_}")
    # print(f"Best mean CV accuracy: {search.best_score_:.4f}")

    # # Save all CV results for reproducibility/reporting.
    # results = pd.DataFrame(search.cv_results_)
    # results = results[[
    #     "param_tfidf__min_df", "param_lr__C",
    #     "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score",
    # ]].sort_values(["rank_test_score", "param_tfidf__min_df", "param_lr__C"])
    # results_path = Path(__file__).resolve().parent / "b1_grid_search_results.csv"
    # results.to_csv(results_path, index=False)
    # print(f"Saved Grid Search results to: {results_path}")
    # print(results.head(10).to_string(index=False))

    # # refit=True: the best configuration is trained on ALL of X_train, not X_val.
    # validation_pipeline = search.best_estimator_
    # y_pred = validation_pipeline.predict(X_val)
    # Train directly using the previously selected hyperparameters.
    print("\nTraining with fixed hyperparameters...")
    print(f"MAX_FEATURES: {MAX_FEATURES}")
    print("min_df: 2")
    print("C: 10.0")

    validation_pipeline = build_pipeline(args.seed)
    validation_pipeline.fit(X_train, y_train)

    y_pred = validation_pipeline.predict(X_val)


    print(f"\nHeld-out validation accuracy: {accuracy_score(y_val, y_pred):.4f}")
    print(classification_report(y_val, y_pred, labels=LABELS, digits=4))
    print("Confusion matrix (rows/columns: FoxNews, NBC):")
    print(confusion_matrix(y_val, y_pred, labels=LABELS))

    # Error analysis for the tuned validation model.
    train_pred = validation_pipeline.predict(X_train)
    train_acc = accuracy_score(y_train, train_pred)
    val_acc = accuracy_score(y_val, y_pred)
    print(f"\nTraining Accuracy: {train_acc:.4f}")
    print(f"Validation Accuracy: {val_acc:.4f}")
    print(f"Generalization Gap: {train_acc - val_acc:.4f}")
    eval_rows = pd.DataFrame({
        "headline": X_val.tolist(),
        "actual": y_val.tolist(),
        "predicted": y_pred,
        "confidence": validation_pipeline.predict_proba(X_val).max(axis=1),
    })
    errors = eval_rows.loc[eval_rows["actual"] != eval_rows["predicted"]].copy()
    errors = errors.sort_values("confidence", ascending=False)
    error_path = Path(__file__).resolve().parent / "b1_errors.csv"
    errors.to_csv(error_path, index=False)
    print(f"Misclassified Headlines: {len(errors)}")
    print(f"Saved error analysis to: {error_path}")

    # Verify student prediction API agrees with sklearn on the held-out data.
    check_model = Model()
    check_model.set_from_sklearn(
        validation_pipeline.named_steps["tfidf"], validation_pipeline.named_steps["lr"]
    )
    custom_preds = check_model.predict(X_val.tolist())
    if custom_preds != list(y_pred):
        count = sum(a != b for a, b in zip(custom_preds, y_pred))
        raise RuntimeError(f"Submitted Model disagrees with sklearn on {count} examples.")
    print("PyTorch-compatible predict() agrees with sklearn on every validation example.")

    # Refit with the selected settings on ALL deduplicated headlines for submission.
    # full_pipeline = build_pipeline(args.seed).set_params(**search.best_params_)
    # Export the model trained exclusively on the training set.
    final_model = Model()
    final_model.set_from_sklearn(
        validation_pipeline.named_steps["tfidf"],
        validation_pipeline.named_steps["lr"]
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(final_model.state_dict(), output)

    # Verify the saved checkpoint.
    restored_model = Model()
    restored_model.load_state_dict(
        torch.load(output, map_location="cpu", weights_only=True)
    )

    test_texts = X_val.iloc[:64].tolist()

    if restored_model.predict(test_texts) != list(
        validation_pipeline.predict(test_texts)
    ):
        raise RuntimeError("Saved model predictions do not match sklearn.")

    print(f"\nTrained model on {len(X_train)} headlines.")
    print(f"Vocabulary size: {int(final_model.n_features.item())}")
    print(f"Saved PyTorch state_dict to: {output}")
    print("Verified that the saved model loads correctly.")


if __name__ == "__main__":
    main()
