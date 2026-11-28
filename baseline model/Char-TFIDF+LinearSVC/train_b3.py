"""Tune, evaluate and export B3 (character TF-IDF + LinearSVC).

Run from the B3 directory:
    python train_b3.py --csv ../../data_new/clean_urls.csv

Outputs: model_generalized.pt, model_highfit.pt, and experiment CSVs.
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from model import ANALYZER, NGRAM_RANGE, MAX_FEATURES, Model
from preprocess import prepare_data

LABELS = ["FoxNews", "NBC"]
C_VALUES = [0.1, 1.0, 10.0, 100.0]
HIGHFIT_C = 100.0
MAX_ITER = 5000


def load_dataset(csv_path: str) -> pd.DataFrame:
    texts, labels = prepare_data(csv_path)
    if len(texts) != len(labels):
        raise ValueError("Preprocessing returned unequal numbers of texts and labels.")
    df = pd.DataFrame({"text": texts, "label": labels})
    print(f"Original rows: {len(df)}")
    df = df[df["text"].str.strip().ne("") & df["label"].isin(LABELS)].copy()
    conflicts = df.groupby("text")["label"].nunique()
    conflicting_texts = conflicts[conflicts > 1].index
    if len(conflicting_texts):
        print(f"Dropping {len(conflicting_texts)} conflicting headlines.")
        df = df[~df["text"].isin(conflicting_texts)]
    n_before = len(df)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    print(f"Duplicate rows removed: {n_before - len(df)}")
    print(f"Unique labeled headlines: {len(df)}")
    print(f"Class distribution: {df['label'].value_counts().to_dict()}")
    if df["label"].nunique() != 2:
        raise ValueError("Both FoxNews and NBC labels are required.")
    return df


def build_pipeline(seed: int, C: float = 1.0) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer=ANALYZER, lowercase=True, ngram_range=NGRAM_RANGE,
            min_df=2, max_features=MAX_FEATURES, sublinear_tf=True,
        )),
        ("svc", LinearSVC(
            C=C, class_weight=None, penalty="l2", loss="squared_hinge",
            dual=False, tol=1e-4, max_iter=MAX_ITER, random_state=seed,
        )),
    ])


def verify_predictions(model: Model, pipeline: Pipeline, texts: list[str]) -> None:
    mismatches = 0
    for start in range(0, len(texts), 1024):
        batch = texts[start:start + 1024]
        expected = pipeline.predict(batch).tolist()
        actual = model.predict(batch)
        if len(actual) != len(expected):
            raise RuntimeError("Wrong number of submission predictions.")
        mismatches += sum(a != b for a, b in zip(actual, expected))
    if mismatches:
        raise RuntimeError(f"Submission model disagrees with sklearn on {mismatches} rows.")
    print(f"Prediction consistency verified on {len(texts)} examples.")


def check_iterations(pipeline: Pipeline, stage: str) -> int:
    svc = pipeline.named_steps["svc"]
    n_iter = int(svc.n_iter_)
    print(f"{stage} SVM iterations: {n_iter}/{svc.max_iter}")
    if n_iter >= svc.max_iter:
        print("WARNING: iteration limit reached; check convergence before comparing models.")
    return n_iter


def evaluate_and_export(name, C, validation_pipeline, df,
                        X_train, X_val, y_train, y_val, seed, output_dir):
    print(f"\n===== B3-{name.upper()} | C={C} =====")
    train_pred = validation_pipeline.predict(X_train)
    val_pred = validation_pipeline.predict(X_val)
    train_acc = accuracy_score(y_train, train_pred)
    val_acc = accuracy_score(y_val, val_pred)
    gap = train_acc - val_acc
    vocab_size = len(validation_pipeline.named_steps["tfidf"].vocabulary_)
    val_iter = check_iterations(validation_pipeline, "Validation model")
    print(f"Training Accuracy:   {train_acc:.4f}")
    print(f"Validation Accuracy: {val_acc:.4f}")
    print(f"Generalization Gap:  {gap:.4f}")
    print(f"Vocabulary Size:     {vocab_size}")
    print(classification_report(y_val, val_pred, labels=LABELS, digits=4, zero_division=0))
    print("Confusion matrix (rows/columns: FoxNews, NBC):")
    print(confusion_matrix(y_val, val_pred, labels=LABELS))

    # Absolute decision score is a margin, NOT a calibrated probability.
    scores = validation_pipeline.decision_function(X_val)
    rows = pd.DataFrame({
        "headline": X_val.tolist(), "actual": y_val.tolist(),
        "predicted": val_pred, "decision_score": scores,
        "abs_margin": abs(scores),
    })
    errors = rows[rows["actual"] != rows["predicted"]].copy()
    errors = errors.sort_values("abs_margin", ascending=False)
    error_path = output_dir / f"b3_errors_{name}.csv"
    errors.to_csv(error_path, index=False)
    print(f"Misclassified headlines: {len(errors)}; saved to {error_path}")

    check_model = Model()
    check_model.set_from_sklearn(validation_pipeline.named_steps["tfidf"],
                                validation_pipeline.named_steps["svc"])
    verify_predictions(check_model, validation_pipeline, X_val.tolist())
    del check_model

    # Refit on all labeled training data for the leaderboard submission.
    print("\n===== Full Dataset Training =====")
    full_pipeline = build_pipeline(seed, C)
    start = time.perf_counter()
    full_pipeline.fit(df["text"], df["label"])
    fit_seconds = time.perf_counter() - start
    full_iter = check_iterations(full_pipeline, "Full model")
    full_acc = accuracy_score(df["label"], full_pipeline.predict(df["text"]))
    full_vocab_size = len(full_pipeline.named_steps["tfidf"].vocabulary_)
    print(f"Full training accuracy (in-sample): {full_acc:.4f}")
    print(f"Full vocabulary size: {full_vocab_size}")
    print(f"Full fit time: {fit_seconds:.2f} seconds")

    final_model = Model()
    final_model.set_from_sklearn(full_pipeline.named_steps["tfidf"],
                                full_pipeline.named_steps["svc"])
    output_path = output_dir / f"model_{name}.pt"
    torch.save(final_model.state_dict(), output_path)
    del final_model
    restored = Model()
    restored.load_state_dict(torch.load(output_path, map_location="cpu", weights_only=True),
                             strict=True)
    restored.eval()
    check_texts = df["text"].sample(n=min(1024, len(df)), random_state=seed).tolist()
    verify_predictions(restored, full_pipeline, check_texts)
    size_mib = output_path.stat().st_size / 1024**2
    print(f"Saved and verified {output_path} ({size_mib:.2f} MiB)")
    return {
        "model": f"B3-{name}", "C": C, "class_weight": "None",
        "analyzer": ANALYZER, "ngram_range": str(NGRAM_RANGE), "min_df": 2,
        "max_features": MAX_FEATURES, "seed": seed, "dataset_size": len(df),
        "training_samples": len(X_train), "validation_samples": len(X_val),
        "training_accuracy": train_acc, "validation_accuracy": val_acc,
        "generalization_gap": gap, "misclassified_headlines": len(errors),
        "validation_vocab_size": vocab_size, "full_vocab_size": full_vocab_size,
        "full_training_accuracy": full_acc, "validation_n_iter": val_iter,
        "full_n_iter": full_iter, "full_training_time_s": fit_seconds,
        "model_size_mib": size_mib, "weights_file": output_path.name,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="../../data_new/clean_urls.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=1, help="Character TF-IDF uses more memory; increase cautiously.")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("===== Loading Dataset =====")
    df = load_dataset(args.csv)
    X_train, X_val, y_train, y_val = train_test_split(
        df["text"], df["label"], test_size=0.2,
        random_state=args.seed, stratify=df["label"],
    )
    print(f"Train: {len(X_train)} | Validation: {len(X_val)}")
    print(f"Training distribution: {y_train.value_counts().to_dict()}")
    print(f"Validation distribution: {y_val.value_counts().to_dict()}")

    print("\n===== Grid Search: LinearSVC =====")
    print(f"Analyzer: {ANALYZER} | N-grams: {NGRAM_RANGE} | MAX_FEATURES: {MAX_FEATURES} | C values: {C_VALUES}")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=args.seed)
    search = GridSearchCV(
        estimator=build_pipeline(args.seed), param_grid={"svc__C": C_VALUES},
        scoring="accuracy", cv=cv, n_jobs=args.n_jobs, refit=True,
        return_train_score=True, verbose=3, error_score="raise",
        pre_dispatch="n_jobs",
    )
    search.fit(X_train, y_train)
    best_C = float(search.best_params_["svc__C"])
    print(f"Best C: {best_C} | Best CV Accuracy: {search.best_score_:.4f}")
    results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    results["generalization_gap"] = results["mean_train_score"] - results["mean_test_score"]
    results.to_csv(output_dir / "b3_grid_search_results.csv", index=False)
    print(results[["param_svc__C", "mean_train_score", "mean_test_score",
                   "std_test_score", "generalization_gap", "rank_test_score"]].to_string(index=False))

    common = (df, X_train, X_val, y_train, y_val, args.seed, output_dir)
    generalized = evaluate_and_export("generalized", best_C, search.best_estimator_, *common)
    if best_C == HIGHFIT_C:
        print("CV selected C=100; both variants have the same configuration.")
        shutil.copyfile(output_dir / "model_generalized.pt", output_dir / "model_highfit.pt")
        shutil.copyfile(output_dir / "b3_errors_generalized.csv", output_dir / "b3_errors_highfit.csv")
        highfit = dict(generalized, model="B3-highfit", weights_file="model_highfit.pt")
    else:
        highfit_pipeline = build_pipeline(args.seed, HIGHFIT_C)
        highfit_pipeline.fit(X_train, y_train)
        highfit = evaluate_and_export("highfit", HIGHFIT_C, highfit_pipeline, *common)

    comparison = pd.DataFrame([generalized, highfit]).sort_values("validation_accuracy", ascending=False)
    comparison.to_csv(output_dir / "b3_model_comparison.csv", index=False)
    print("\n===== FINAL MODEL COMPARISON =====")
    print(comparison[["model", "C", "training_accuracy", "validation_accuracy",
                      "generalization_gap", "full_training_accuracy", "full_vocab_size",
                      "full_n_iter", "model_size_mib"]].to_string(index=False))
    print("Full-training accuracy is not an independent evaluation metric.")


if __name__ == "__main__":
    main()
