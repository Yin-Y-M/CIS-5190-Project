"""Train Wide TextCNN on the shared split and export its best validation checkpoint."""

import argparse
import random
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch import nn

from model import KERNEL_SIZES, LABELS, MAX_TOKENS, MAX_VOCAB, Model, encode
from preprocess import prepare_data

HERE = Path(__file__).resolve().parent
LABEL_IDS = {label: index for index, label in enumerate(LABELS)}


def read_split(path: Path) -> tuple[list[str], list[int]]:
    texts, labels = prepare_data(path)
    if not texts or any(not text for text in texts) or set(labels) != set(LABELS):
        raise ValueError(f"Expected nonempty headlines from both sources in {path}")
    if len(set(texts)) != len(texts):
        raise ValueError(f"Expected unique headlines in {path}")
    return texts, [LABEL_IDS[label] for label in labels]


@torch.inference_mode()
def classify(model: nn.Module, inputs: torch.Tensor, batch_size: int, device: torch.device) -> list[int]:
    model.eval()
    predictions = [model(batch.to(device)).argmax(dim=1).cpu() for batch in inputs.split(batch_size)]
    return torch.cat(predictions).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=HERE / "splits")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--variant", choices=("wide",), help=argparse.SUPPRESS)
    parser.add_argument("--sampling", choices=("weighted", "balanced"), default="weighted")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, help="Stop after this many epochs without a validation macro-F1 gain")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args()
    output = args.output or HERE / "model.pt"
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("Epochs, batch size, and threads must be positive.")
    if args.patience is not None and args.patience < 1:
        parser.error("Patience must be positive.")
    if output.exists():
        parser.error(f"Checkpoint already exists: {output}. Use a different --output path.")

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    train_texts, train_labels = read_split(args.split_dir / "url_train.csv")
    val_texts, val_labels = read_split(args.split_dir / "url_val.csv")
    if set(train_texts).intersection(val_texts):
        raise ValueError("Training and validation contain overlapping headlines")

    if args.sampling == "balanced":
        # Sample within train only. Validation is identical for both experiments.
        groups = [[i for i, label in enumerate(train_labels) if label == source]
                  for source in range(len(LABELS))]
        size = min(map(len, groups))
        rng = random.Random(args.seed)
        selected = sorted(i for group in groups for i in rng.sample(group, size))
        train_texts = [train_texts[i] for i in selected]
        train_labels = [train_labels[i] for i in selected]

    counts = Counter(train_labels)
    print(f"Train ({args.sampling}): {dict(zip(LABELS, (counts[i] for i in range(len(LABELS)))))}", flush=True)
    print(f"Validation: {len(val_labels):,}; device: {device}; kernel widths: {KERNEL_SIZES}", flush=True)

    # Fit the vocabulary on the training headlines used by this experiment.
    frequency = Counter(word for text in train_texts for word in text.split()[:MAX_TOKENS])
    words = [word for word, count in frequency.most_common(MAX_VOCAB - 2) if count >= 2]
    vocabulary = {word: index for index, word in enumerate(words, start=2)}
    train_inputs = torch.tensor([encode(text, vocabulary) for text in train_texts])
    val_inputs = torch.tensor([encode(text, vocabulary) for text in val_texts])
    train_targets = torch.tensor(train_labels)

    model = Model()
    model.set_vocabulary(words)
    model.to(device)
    weights = None
    if args.sampling == "weighted":
        weights = torch.tensor([len(train_labels) / (len(LABELS) * counts[i])
                                for i in range(len(LABELS))], device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    output.parent.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    with TemporaryDirectory(dir=output.parent) as directory:
        checkpoint = Path(directory) / "model.pt"
        for epoch in range(1, args.epochs + 1):
            model.train()
            for indices in torch.randperm(len(train_labels)).split(args.batch_size):
                inputs = train_inputs[indices].to(device)
                targets = train_targets[indices].to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(inputs), targets)
                loss.backward()
                optimizer.step()

            predictions = classify(model, val_inputs, args.batch_size, device)
            accuracy = accuracy_score(val_labels, predictions)
            macro_f1 = f1_score(val_labels, predictions, average="macro")
            recalls = recall_score(val_labels, predictions, labels=[0, 1], average=None)
            print(f"Epoch {epoch}: accuracy={accuracy:.4f}, macro-F1={macro_f1:.4f}, "
                  f"FoxNews recall={recalls[0]:.4f}, NBC recall={recalls[1]:.4f}", flush=True)
            if macro_f1 > best_f1:
                best_f1 = macro_f1
                best_epoch = epoch
                expected = model.predict(val_texts[:64])
                torch.save(model.state_dict(), checkpoint)
            elif args.patience is not None and epoch - best_epoch >= args.patience:
                # Export the best epoch even if the final attempts score lower.
                print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.", flush=True)
                break

        # Check that a fresh, CPU-only model can infer using the exported vocabulary.
        restored = Model()
        restored.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        if restored.predict(val_texts[:64]) != expected:
            raise RuntimeError("Reloaded TextCNN did not reproduce the checkpoint's predictions")
        checkpoint.replace(output)

    print(f"Saved {output} from epoch {best_epoch} (macro-F1={best_f1:.4f}).", flush=True)


if __name__ == "__main__":
    main()
