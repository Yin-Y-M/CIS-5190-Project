"""CIS 5190 Project B: character TF-IDF + LinearSVC submission model."""
from __future__ import annotations

import json
from typing import Iterable, List

import numpy as np
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer

MAX_FEATURES = 500_000
VOCAB_BYTES = 32 * 1024 * 1024
ANALYZER = "char"
NGRAM_RANGE = (3, 5)


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("char_n_features", torch.zeros(1, dtype=torch.long))
        self.register_buffer("vocab_length", torch.zeros(1, dtype=torch.long))
        self.register_buffer("vocab_bytes", torch.zeros(VOCAB_BYTES, dtype=torch.uint8))
        self.register_buffer("idf", torch.zeros(MAX_FEATURES, dtype=torch.float64))
        self.register_buffer("coef", torch.zeros(MAX_FEATURES, dtype=torch.float64))
        self.register_buffer("intercept", torch.zeros(1, dtype=torch.float64))
        self._vectorizer = None
        self.register_load_state_dict_post_hook(self._clear_vectorizer)

    def _clear_vectorizer(self, module, incompatible_keys) -> None:
        self._vectorizer = None

    @torch.no_grad()
    def set_from_sklearn(self, vectorizer, classifier) -> None:
        # The inference configuration must match the training configuration.
        expected = {
            "analyzer": ANALYZER, "lowercase": True, "ngram_range": NGRAM_RANGE,
            "sublinear_tf": True, "norm": "l2", "use_idf": True,
            "token_pattern": r"(?u)\b\w\w+\b", "stop_words": None,
            "strip_accents": None, "binary": False,
            "tokenizer": None, "preprocessor": None,
        }
        for key, value in expected.items():
            if vectorizer.get_params()[key] != value:
                raise ValueError(f"Unsupported vectorizer configuration: {key}")

        vocabulary = vectorizer.vocabulary_
        n = len(vocabulary)
        if not 0 < n <= MAX_FEATURES:
            raise ValueError(f"Invalid vocabulary size: {n}")
        if list(classifier.classes_) != ["FoxNews", "NBC"]:
            raise ValueError("Expected classes ['FoxNews', 'NBC'].")
        if classifier.coef_.shape != (1, n):
            raise ValueError("Unexpected coefficient shape.")

        ordered_terms = [None] * n
        for term, index in vocabulary.items():
            ordered_terms[index] = term
        packed = json.dumps(ordered_terms, ensure_ascii=True,
                            separators=(",", ":")).encode("utf-8")
        if len(packed) > VOCAB_BYTES:
            raise ValueError(f"Vocabulary needs {len(packed)} bytes; increase VOCAB_BYTES.")

        self.char_n_features.fill_(n)
        self.vocab_length.fill_(len(packed))
        self.vocab_bytes.zero_()
        self.vocab_bytes[:len(packed)].copy_(
            torch.from_numpy(np.frombuffer(packed, dtype=np.uint8).copy())
        )
        self.idf.zero_()
        self.idf[:n].copy_(torch.from_numpy(np.asarray(vectorizer.idf_, dtype=np.float64)))
        self.coef.zero_()
        self.coef[:n].copy_(torch.from_numpy(np.asarray(classifier.coef_[0], dtype=np.float64)))
        self.intercept.copy_(torch.from_numpy(np.asarray(classifier.intercept_, dtype=np.float64)))
        self._vectorizer = None

    def _get_vectorizer(self) -> TfidfVectorizer:
        if self._vectorizer is None:
            n = int(self.char_n_features.item())
            length = int(self.vocab_length.item())
            if not (0 < n <= MAX_FEATURES and 0 < length <= VOCAB_BYTES):
                raise RuntimeError("Model is not trained or checkpoint was not loaded.")
            raw = self.vocab_bytes[:length].cpu().numpy().tobytes()
            terms = json.loads(raw.decode("utf-8"))
            if len(terms) != n:
                raise RuntimeError("Inconsistent vocabulary in checkpoint.")
            vectorizer = TfidfVectorizer(
                vocabulary={term: i for i, term in enumerate(terms)},
                analyzer=ANALYZER, lowercase=True, ngram_range=NGRAM_RANGE,
                sublinear_tf=True, norm="l2",
            )
            vectorizer.idf_ = self.idf[:n].cpu().numpy().copy()
            self._vectorizer = vectorizer
        return self._vectorizer

    @torch.no_grad()
    def predict(self, batch: Iterable[str]) -> List[str]:
        texts = list(batch)
        if not texts:
            return []
        features = self._get_vectorizer().transform(texts)
        n = int(self.char_n_features.item())
        scores = features @ self.coef[:n].cpu().numpy()
        scores = np.asarray(scores).reshape(-1) + float(self.intercept.item())
        return ["NBC" if score > 0 else "FoxNews" for score in scores]


def get_model() -> Model:
    return Model()
