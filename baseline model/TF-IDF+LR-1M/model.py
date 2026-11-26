"""Submission model: TF-IDF + Logistic Regression, compatible with CIS 5190 Project B.

Only this file, preprocess.py, and model.pt are needed on the leaderboard.
The state_dict contains all learned information: vocabulary, IDF weights,
Logistic Regression coefficients and intercept. No .joblib file is required.
"""

from __future__ import annotations

import json
from typing import Iterable, List

import numpy as np
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer


# The evaluator constructs Model() BEFORE loading its state_dict, so tensor
# shapes must be known in advance and identical at training and inference time.
MAX_FEATURES = 1_000_000
VOCAB_BYTES = 64 * 1024 * 1024


class Model(nn.Module):
    """Stores a fixed-size TF-IDF vocabulary and a binary linear classifier."""

    def __init__(self) -> None:
        super().__init__()
        # These persistent buffers are saved/loaded using PyTorch state_dict.
        self.register_buffer("n_features", torch.zeros(1, dtype=torch.long))
        self.register_buffer("vocab_length", torch.zeros(1, dtype=torch.long))
        self.register_buffer("vocab_bytes", torch.zeros(VOCAB_BYTES, dtype=torch.uint8))
        self.register_buffer("idf", torch.zeros(MAX_FEATURES, dtype=torch.float64))
        self.register_buffer("coef", torch.zeros(MAX_FEATURES, dtype=torch.float64))
        self.register_buffer("intercept", torch.zeros(1, dtype=torch.float64))
        self._vectorizer = None  # Not part of state_dict; rebuilt after loading.

    @torch.no_grad()
    def set_from_sklearn(self, vectorizer: TfidfVectorizer, classifier) -> None:
        """Copy trained sklearn TF-IDF and binary LR parameters into buffers."""
        vocabulary = vectorizer.vocabulary_
        n = len(vocabulary)
        if not (0 < n <= MAX_FEATURES):
            raise ValueError(f"Vocabulary size {n} exceeds MAX_FEATURES={MAX_FEATURES}.")
        if list(classifier.classes_) != ["FoxNews", "NBC"]:
            raise ValueError("Expected classes in order ['FoxNews', 'NBC'].")
        if classifier.coef_.shape != (1, n):
            raise ValueError(f"Unexpected classifier weights shape: {classifier.coef_.shape}")

        # Index order must match sklearn's column order EXACTLY.
        ordered_terms = [None] * n
        for token, index in vocabulary.items():
            ordered_terms[index] = token
        packed = json.dumps(ordered_terms, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
        if len(packed) > VOCAB_BYTES:
            raise ValueError(
                f"Vocabulary uses {len(packed)} bytes, exceeding capacity of {VOCAB_BYTES}. "
                "Increase VOCAB_BYTES in model.py and retrain."
            )

        self.n_features.fill_(n)
        self.vocab_length.fill_(len(packed))
        self.vocab_bytes.zero_()
        self.vocab_bytes[: len(packed)].copy_(torch.tensor(list(packed), dtype=torch.uint8))
        self.idf.zero_()
        self.idf[:n].copy_(torch.from_numpy(np.asarray(vectorizer.idf_, dtype=np.float64)))
        self.coef.zero_()
        self.coef[:n].copy_(torch.from_numpy(np.asarray(classifier.coef_[0], dtype=np.float64)))
        self.intercept.copy_(torch.from_numpy(np.asarray(classifier.intercept_, dtype=np.float64)))
        self._vectorizer = None

    def _get_vectorizer(self) -> TfidfVectorizer:
        """Reconstruct sklearn's exact fitted TF-IDF mapping from state_dict."""
        if self._vectorizer is None:
            n = int(self.n_features.item())
            length = int(self.vocab_length.item())
            if not (0 < n <= MAX_FEATURES and 0 < length <= VOCAB_BYTES):
                raise RuntimeError("Model is not trained or model.pt was not loaded.")

            raw = bytes(self.vocab_bytes[:length].cpu().tolist())
            terms = json.loads(raw.decode("utf-8"))
            if len(terms) != n:
                raise RuntimeError("Vocabulary in checkpoint is inconsistent.")
            vocabulary = {token: i for i, token in enumerate(terms)}

            vectorizer = TfidfVectorizer(
                vocabulary=vocabulary,
                lowercase=True,
                ngram_range=(1, 2),
                sublinear_tf=True,
                norm="l2",
            )
            # Setting idf_ enables transform() without refitting on test data.
            vectorizer.idf_ = self.idf[:n].cpu().numpy().copy()
            self._vectorizer = vectorizer

        return self._vectorizer

    @torch.no_grad()
    def predict(self, batch: Iterable[str]) -> List[str]:
        """Return one of 'FoxNews' or 'NBC' for every input headline."""
        texts = list(batch)
        if not texts:
            return []
        vectorizer = self._get_vectorizer()
        features = vectorizer.transform(texts)
        n = int(self.n_features.item())
        decision_scores = features @ self.coef[:n].cpu().numpy()
        decision_scores = np.asarray(decision_scores).reshape(-1) + float(self.intercept.item())
        return ["NBC" if score > 0.0 else "FoxNews" for score in decision_scores]


def get_model() -> Model:
    return Model()
