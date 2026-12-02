"""Word-level TextCNN and the standalone Project B prediction interface."""

import json
from typing import Iterable

import torch
from torch import nn

LABELS = ("FoxNews", "NBC")
PAD_ID, UNK_ID = 0, 1
MAX_VOCAB = 32_000
VOCAB_BYTES = 1_048_576
MAX_TOKENS = 24
# Widths 1 and 2 let the model score individual words and adjacent pairs.
KERNEL_SIZES = (1, 2, 3, 4, 5)
EMBED_DIM = 64
FILTERS = 32


def encode(text: str, vocabulary: dict[str, int]) -> list[int]:
    ids = [vocabulary.get(word, UNK_ID) for word in text.split()[:MAX_TOKENS]]
    ids = ids or [UNK_ID]
    return ids + [PAD_ID] * (MAX_TOKENS - len(ids))


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(MAX_VOCAB, EMBED_DIM, padding_idx=PAD_ID)
        self.convs = nn.ModuleList(
            nn.Conv1d(EMBED_DIM, FILTERS, width) for width in KERNEL_SIZES
        )
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(FILTERS * len(KERNEL_SIZES), len(LABELS))

        # The evaluator creates Model() before it loads tensors from model.pt.
        self.register_buffer("vocab_bytes", torch.zeros(VOCAB_BYTES, dtype=torch.uint8))
        self.register_buffer("vocab_length", torch.zeros((), dtype=torch.long))
        self._vocabulary: dict[str, int] | None = None
        self.register_load_state_dict_post_hook(self._clear_vocabulary)

    def _clear_vocabulary(self, module, incompatible_keys) -> None:
        self._vocabulary = None

    def set_vocabulary(self, words: list[str]) -> None:
        packed = json.dumps(words, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if not words or len(words) > MAX_VOCAB - 2 or len(packed) > VOCAB_BYTES:
            raise ValueError("Vocabulary does not fit in the checkpoint buffers")
        self.vocab_bytes.zero_()
        self.vocab_bytes[:len(packed)].copy_(
            torch.tensor(list(packed), dtype=torch.uint8, device=self.vocab_bytes.device)
        )
        self.vocab_length.fill_(len(packed))
        self._vocabulary = {word: index for index, word in enumerate(words, start=2)}

    def _get_vocabulary(self) -> dict[str, int]:
        if self._vocabulary is None:
            length = int(self.vocab_length.item())
            if not 0 < length <= VOCAB_BYTES:
                raise RuntimeError("TextCNN vocabulary is missing. Load the trained model.pt first.")
            words = json.loads(self.vocab_bytes[:length].cpu().numpy().tobytes())
            self._vocabulary = {word: index for index, word in enumerate(words, start=2)}
        return self._vocabulary

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(token_ids).transpose(1, 2)
        lengths = token_ids.ne(PAD_ID).sum(dim=1, keepdim=True)
        positions = torch.arange(token_ids.size(1), device=token_ids.device)
        pooled = []
        for conv, width in zip(self.convs, KERNEL_SIZES):
            features = conv(embedded).relu()
            # Keep one window for short titles and ignore the remaining padding.
            valid = positions[:features.size(2)] < (lengths - width + 1).clamp_min(1)
            pooled.append(features.masked_fill(~valid.unsqueeze(1), 0).amax(dim=2))
        return self.classifier(self.dropout(torch.cat(pooled, dim=1)))

    @torch.inference_mode()
    def predict(self, batch: Iterable[str]) -> list[str]:
        texts = list(batch)
        if not texts:
            return []
        self.eval()
        vocabulary = self._get_vocabulary()
        ids = torch.tensor([encode(text, vocabulary) for text in texts], device=self.embedding.weight.device)
        return [LABELS[index] for index in self(ids).argmax(dim=1).tolist()]


def get_model() -> Model:
    return Model()
