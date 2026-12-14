"""Compare RGB CNNs on the exact CPS 4841 baseline split."""
import argparse
import csv
import hashlib
import io
import json
import random
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


from resnet18 import ResNet18
from small_cnn import small_cnn


# ChatGPT/Codex assisted with this runner, including data checks, optimization and evaluation.
def load_images(archive, paths, seen, size=96):
    pixels, labels = [], []
    for path in paths:
        data = archive.read(path)
        # Share the digest set across all splits to catch byte-identical copies.
        digest = hashlib.sha256(data).digest()
        if digest in seen:
            raise ValueError(f"Duplicate image bytes at {path}")
        seen.add(digest)
        with Image.open(io.BytesIO(data)) as image:
            pixels.append(np.asarray(image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)))
        labels.append(int(path.split("/")[-2] == "fake"))
    x = torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).float().div_(255)
    return x, torch.tensor(labels)


def validate_paths(archive):
    paths = []
    for label in ("real", "fake"):
        entries = sorted(p for p in archive.namelist()
                         if p.split("/")[-3:-1] == ["valid", label] and p.endswith(".jpg"))
        paths.extend(random.Random(4843).sample(entries, 200))
    return paths


@torch.no_grad()
def inference(model, features):
    model.eval()
    return torch.cat([model(batch) for batch in features.split(64)])


def fit(model, splits, epochs, name):
    (x, y), (v, vy), _ = splits
    loader = DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True,
                        generator=torch.Generator().manual_seed(4841))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    best_loss = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for batch, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            if name == "cnn" and torch.rand(()).item() < 0.5:
                batch = batch.flip(-1)
            criterion(model(batch), targets).backward()
            optimizer.step()
        val_logits = inference(model, v)
        val_loss = criterion(val_logits, vy).item()
        val_accuracy = (val_logits.argmax(1) == vy).float().mean().item()
        history.append(dict(epoch=epoch, loss=val_loss, accuracy=val_accuracy))
        print(f"{name} epoch {epoch} validation accuracy {val_accuracy:.4f}", flush=True)
        # Select by validation loss alone. Copy the weights before later updates.
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best_epoch, history


def evaluate(model, split, paths, epoch, history, folder):
    x, truth = split
    scores = inference(model, x).softmax(1)[:, 1]
    predictions = (scores > 0.5).long()
    # With fake=1, 2 * truth + prediction indexes TN, FP, FN, TP.
    tn, fp, fn, tp = torch.bincount(2 * truth + predictions, minlength=4).tolist()
    metrics = dict(accuracy=(tn + tp) / len(truth), precision=tp / max(1, tp + fp),
                   recall=tp / max(1, tp + fn), f1=2 * tp / max(1, 2 * tp + fp + fn),
                   tn=tn, fp=fp, fn=fn, tp=tp, best_epoch=epoch, history=history)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2))
    torch.save(model.state_dict(), folder / "trained_classifier.pt")
    with (folder / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["archive_path", "ground_truth", "prediction", "p_fake"])
        writer.writerows(zip(paths, truth.tolist(), predictions.tolist(), scores.tolist()))
    print(folder.name, {k: v for k, v in metrics.items() if k != "history"}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "baseline", "weights", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(6)
    torch.manual_seed(4841)
    train = (args.baseline / "train_files.txt").read_text().splitlines()
    with (args.baseline / "test_predictions.csv").open(newline="") as stream:
        test = [row["archive_path"] for row in csv.DictReader(stream)]
    with ZipFile(args.archive) as archive:
        val = validate_paths(archive)
        seen = set()
        splits = [load_images(archive, paths, seen) for paths in (train, val, test)]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "validation_files.txt").write_text("\n".join(val) + "\n")
    print("Loaded 2000 train, 400 validation and 1000 test images", flush=True)
    cnn = small_cnn()
    epoch, history = fit(cnn, splits, 12, "cnn")
    evaluate(cnn, splits[2], test, epoch, history, args.output / "cnn")
    # Use the official ImageNet parameters (https://download.pytorch.org/models/resnet18-f37072fd.pth).
    backbone = ResNet18()
    backbone.load_state_dict(torch.load(args.weights, weights_only=True))
    backbone.fc = nn.Identity()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    # Inference uses eval mode and no gradients. Only the new linear head is trained.
    embedding_splits = [(inference(backbone, (x - mean) / std), y) for x, y in splits]
    head = nn.Linear(512, 2)
    epoch, history = fit(head, embedding_splits, 20, "resnet18")
    evaluate(head, embedding_splits[2], test, epoch, history, args.output / "resnet18")


if __name__ == "__main__":
    main()
