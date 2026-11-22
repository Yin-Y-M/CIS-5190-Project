"""Submission model: TF-IDF + LinearSVC, compatible with CIS 5190 Project B.

Only this file, preprocess.py, and model.pt are needed on the leaderboard.
The state_dict contains all learned information: vocabulary, IDF weights,
LinearSVC coefficients and intercept. No .joblib file is required.
"""

from __future__ import annotations

import json
from collections import Counter
from math import log, sqrt
import re
from typing import Iterable, List

import numpy as np
import torch
from torch import nn



# The evaluator constructs Model() BEFORE loading its state_dict, so tensor
# shapes must be known in advance and identical at training and inference time.
MAX_FEATURES = 20_000
VOCAB_BYTES = 1_048_576
WORD_PATTERN = re.compile(r"(?u)\b\w\w+\b")


class Model(nn.Module):
    """Stores a fixed-size TF-IDF vocabulary and a binary linear classifier."""

    def __init__(self) -> None:
        super().__init__()
        self._vocabulary = None
        self.register_load_state_dict_post_hook(self._clear_vocabulary)
        # These persistent buffers are saved/loaded using PyTorch state_dict.
        self.register_buffer("n_features", torch.zeros(1, dtype=torch.long))
        self.register_buffer("vocab_length", torch.zeros(1, dtype=torch.long))
        self.register_buffer("vocab_bytes", torch.zeros(VOCAB_BYTES, dtype=torch.uint8))
        self.register_buffer("idf", torch.zeros(MAX_FEATURES, dtype=torch.float64))
        self.register_buffer("coef", torch.zeros(MAX_FEATURES, dtype=torch.float64))
        self.register_buffer("intercept", torch.zeros(1, dtype=torch.float64))


    def _clear_vocabulary(self, module, incompatible_keys) -> None:
        self._vocabulary = None

    @torch.no_grad()
    def set_from_sklearn(self, vectorizer, classifier) -> None:
        """Copy trained sklearn TF-IDF and binary LinearSVC parameters into buffers."""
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
        self._vocabulary = None


    @torch.no_grad()
    def predict(self, batch: Iterable[str]) -> List[str]:
        """Apply B1's word TF-IDF and the LinearSVC decision rule."""
        n = int(self.n_features.item())
        length = int(self.vocab_length.item())
        if not (0 < n <= MAX_FEATURES and 0 < length <= VOCAB_BYTES):
            raise RuntimeError("Model is not trained or model.pt was not loaded.")

        if self._vocabulary is None:
            raw = bytes(self.vocab_bytes[:length].cpu().tolist())
            terms = json.loads(raw.decode("utf-8"))
            if len(terms) != n:
                raise RuntimeError("Vocabulary in checkpoint is inconsistent.")
            self._vocabulary = {token: i for i, token in enumerate(terms)}

        vocabulary = self._vocabulary
        idf = self.idf[:n].cpu().numpy()
        coef = self.coef[:n].cpu().numpy()
        intercept = float(self.intercept.item())
        predictions = []
        for headline in batch:
            words = WORD_PATTERN.findall(headline.lower())
            counts = Counter(words)
            counts.update(f"{left} {right}" for left, right in zip(words, words[1:]))
            features = sorted(
                (vocabulary[term], count) for term, count in counts.items() if term in vocabulary
            )
            weights = [
                (1.0 + log(count)) * idf[index] for index, count in features
            ]
            norm = sqrt(sum(weight * weight for weight in weights))
            score = intercept
            if norm:
                score += sum(
                    weight / norm * coef[index]
                    for (index, _), weight in zip(features, weights)
                )
            predictions.append("NBC" if score > 0.0 else "FoxNews")
        return predictions


def get_model() -> Model:
    return Model()
