"""Train a small ResNet on PathMNIST and measure which tissue types it confuses.

Reads   config/config.yaml (all settings), data/raw/pathmnist.npz, metadata/classes.tsv
Writes  results/metrics.json (accuracy, macro-F1, per-class recall, confusion matrix)

Training uses the official PathMNIST training split. The checkpoint with the
highest accuracy on the official validation split (same clinical center) is
evaluated on the official test split, which comes from a different clinical
center. `--smoke` runs one epoch on tiny synthetic inputs and writes nothing.
"""

import argparse
import csv
import json
import platform
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        return torch.relu(self.main(x) + self.shortcut(x))


def build_resnet(channels, n_classes, in_channels=3):
    c1, c2, c3 = channels
    return nn.Sequential(
        nn.Conv2d(in_channels, c1, 3, padding=1, bias=False),
        nn.BatchNorm2d(c1),
        nn.ReLU(),
        ResidualBlock(c1, c1),
        ResidualBlock(c1, c2, stride=2),
        ResidualBlock(c2, c3, stride=2),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(c3, n_classes),
    )


def as_dataset(images, labels):
    # images: (N, 28, 28, 3) uint8 -> (N, 3, 28, 28); scaled to [0, 1] per batch
    return TensorDataset(
        torch.from_numpy(np.ascontiguousarray(images.transpose(0, 3, 1, 2))),
        torch.from_numpy(labels.reshape(-1).astype(np.int64)),
    )


def load_pathmnist(path):
    with np.load(path, allow_pickle=False) as archive:
        return tuple(
            as_dataset(archive[f"{split}_images"], archive[f"{split}_labels"])
            for split in ("train", "val", "test")
        )


def smoke_splits(n_classes, seed):
    rng = np.random.default_rng(seed)
    out = []
    for size in (36, 18, 18):
        images = rng.integers(0, 256, (size, 28, 28, 3), dtype=np.uint8)
        out.append(as_dataset(images, np.arange(size) % n_classes))
    return out


def read_classes(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    return [row["tissue"] for row in sorted(rows, key=lambda r: int(r["label"]))]


def channel_stats(dataset):
    """Per-channel mean and standard deviation of the training images, in [0, 1] units."""
    images = dataset.tensors[0]
    mean = torch.stack([images[:, c].double().mean() / 255 for c in range(images.shape[1])])
    std = torch.stack([images[:, c].double().std() / 255 for c in range(images.shape[1])])
    return mean.float().view(1, -1, 1, 1), std.float().view(1, -1, 1, 1)


def flip(images, generator):
    """Random horizontal and vertical flips: tissue patches have no preferred orientation."""
    h = torch.rand(len(images), generator=generator) < 0.5
    v = torch.rand(len(images), generator=generator) < 0.5
    images[h] = images[h].flip(3)
    images[v] = images[v].flip(2)
    return images


@torch.inference_mode()
def confusion_matrix(model, batches, n_classes, normalize):
    model.eval()
    counts = torch.zeros(n_classes * n_classes, dtype=torch.long)
    for images, labels in batches:
        predicted = model(normalize(images)).argmax(dim=1)
        counts += torch.bincount(labels * n_classes + predicted, minlength=counts.numel())
    return counts.reshape(n_classes, n_classes)


def summarize(confusion):
    """Accuracy, per-class recall and macro-F1 from a confusion matrix (rows = truth)."""
    c = confusion.double()
    tp = c.diag()
    recall = tp / c.sum(1).clamp(min=1)
    precision = tp / c.sum(0).clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
    return {
        "accuracy": (tp.sum() / c.sum()).item(),
        "macro_f1": f1.mean().item(),
        "recall": recall.tolist(),
        "precision": precision.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "config.yaml")
    parser.add_argument("--smoke", action="store_true", help="one epoch on synthetic inputs, write nothing")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())

    classes = read_classes(ROOT / cfg["classes"])
    n = len(classes)
    data_path = ROOT / cfg["data"]
    if not args.smoke and not data_path.is_file():
        parser.error(f"Could not find {cfg['data']}. Run 'pixi run download' first.")

    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    train, valid, test = smoke_splits(n, cfg["seed"]) if args.smoke else load_pathmnist(data_path)
    epochs = 1 if args.smoke else cfg["epochs"]
    generator = torch.Generator().manual_seed(cfg["seed"])
    train_batches = DataLoader(train, batch_size=cfg["batch_size"], shuffle=True, generator=generator)
    valid_batches = DataLoader(valid, batch_size=512)
    test_batches = DataLoader(test, batch_size=512)

    mean, std = channel_stats(train)
    normalize = lambda images: (images.float().div_(255) - mean) / std  # noqa: E731
    model = build_resnet(cfg["channels"], n)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    # learning rate falls from learning_rate to 0 along a cosine over all training steps
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(train_batches))
    augment = torch.Generator().manual_seed(cfg["seed"] + 1)
    loss_fn = nn.CrossEntropyLoss()
    history, best = [], None
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for images, labels in train_batches:
            optimizer.zero_grad(set_to_none=True)
            if cfg["augment_flips"]:
                images = flip(images.clone(), augment)
            loss = loss_fn(model(normalize(images)), labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * len(labels)
        val = summarize(confusion_matrix(model, valid_batches, n, normalize))
        history.append({"epoch": epoch, "train_loss": total_loss / len(train), "validation_accuracy": val["accuracy"]})
        print(f"Epoch {epoch}/{epochs} | loss {total_loss / len(train):.4f} | validation accuracy {val['accuracy']:.2%}", flush=True)
        if best is None or val["accuracy"] > best["validation"]["accuracy"]:
            best = {"epoch": epoch, "validation": val, "state": deepcopy(model.state_dict())}

    model.load_state_dict(best["state"])
    confusion = confusion_matrix(model, test_batches, n, normalize)
    test = summarize(confusion)
    errors = [
        {"true": classes[t], "predicted": classes[p], "count": confusion[t, p].item()}
        for t in range(n) for p in range(n)
        if t != p and confusion[t, p] > 0
    ]
    errors.sort(key=lambda e: (-e["count"], e["true"], e["predicted"]))
    metrics = {
        "data": "synthetic smoke test" if args.smoke else "PathMNIST (28 x 28, MedMNIST v2)",
        "classes": classes,
        "config": cfg,
        "split_sizes": {"train": len(train), "validation": len(valid), "test": len(test_batches.dataset)},
        "parameters": sum(p.numel() for p in model.parameters()),
        "history": history,
        "selected_epoch": best["epoch"],
        "validation": best["validation"],
        "test": test,
        "confusion_matrix_true_rows_predicted_columns": confusion.tolist(),
        "most_frequent_errors": errors[:5],
        "software": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
        "training_seconds": round(time.perf_counter() - start),
    }
    print(f"Test accuracy {test['accuracy']:.2%} | test macro-F1 {test['macro_f1']:.3f}")
    if errors:
        e = errors[0]
        print(f"Most frequent error: {e['true']} predicted as {e['predicted']} ({e['count']} patches)")
    if not args.smoke:
        out = ROOT / cfg["output"]
        out.parent.mkdir(parents=True, exist_ok=True)
        # training time varies between runs; keep it out of the file so reruns are byte-identical
        saved = {k: v for k, v in metrics.items() if k != "training_seconds"}
        out.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
        print(f"Metrics saved to {cfg['output']} (training took {metrics['training_seconds']} s)")


if __name__ == "__main__":
    main()
