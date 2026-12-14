"""Train and evaluate the CPS 4841 face classification baseline.

ChatGPT/Codex assisted with the implementation. The HOG design follows
Dalal and Triggs (2005), https://doi.org/10.1109/CVPR.2005.177.
"""
import argparse
import csv
import hashlib
import io
import json
import random
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def hog(image):
    """Use unsigned gradients, 8-pixel cells, and L2-Hys block normalization."""
    pixels = np.asarray(image.convert("L").resize((64, 64), Image.Resampling.BILINEAR), dtype=float)
    dy, dx = np.gradient(pixels)
    magnitude = np.hypot(dx, dy)
    # Split gradient magnitude between adjacent orientation bins (NumPy HOG adapted from Dalal & Triggs).
    bins = (np.arctan2(dy, dx) % np.pi) * (9 / np.pi)
    lower = np.floor(bins).astype(int)
    upper_weight = bins - lower
    row, col = np.indices(pixels.shape)
    cells = (row // 8) * 8 + col // 8
    hist = np.bincount((9 * cells + lower % 9).ravel(),
                       weights=(magnitude * (1 - upper_weight)).ravel(), minlength=576)
    hist += np.bincount((9 * cells + (lower + 1) % 9).ravel(),
                        weights=(magnitude * upper_weight).ravel(), minlength=576)
    hist = hist.reshape(8, 8, 9)
    # Concatenate overlapping 2x2 cells, clip large responses and normalize again.
    blocks = np.concatenate([hist[:7, :7], hist[:7, 1:], hist[1:, :7], hist[1:, 1:]], axis=2)
    blocks /= np.maximum(np.linalg.norm(blocks, axis=2, keepdims=True), 1e-8)
    np.minimum(blocks, 0.2, out=blocks)
    blocks /= np.maximum(np.linalg.norm(blocks, axis=2, keepdims=True), 1e-8)
    return blocks.ravel()


def sample(archive, split, count, seed, seen):
    features, labels, paths = [], [], []
    for label, name in enumerate(("real", "fake")):
        files = sorted(entry for entry in archive.namelist()
                       if PurePosixPath(entry).parts[-3:-1] == (split, name)
                       and PurePosixPath(entry).suffix.lower() in {".jpg", ".jpeg", ".png"})
        random.Random(seed + label).shuffle(files)
        accepted = 0
        rejected = 0
        for path in files:
            data = archive.read(path)
            digest = hashlib.sha256(data).digest()
            if digest in seen:
                rejected += 1
                continue
            try:
                with Image.open(io.BytesIO(data)) as image:
                    features.append(hog(image))
            except OSError:
                rejected += 1
                continue
            seen.add(digest)
            paths.append(path)
            labels.append(label)
            accepted += 1
            if accepted == count:
                break
        if accepted != count:
            raise ValueError(f"{split}/{name}: expected {count}, got {accepted}")
        print(f"{split}/{name}: {len(files):,} available, {accepted:,} used, {rejected} skipped", flush=True)
    return np.asarray(features), np.asarray(labels), paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--train-per-class", type=int, default=1000)
    parser.add_argument("--test-per-class", type=int, default=500)
    args = parser.parse_args()
    if min(args.train_per_class, args.test_per_class) < 1:
        parser.error("Both sample sizes must be positive.")
    # Use one hash set for both splits to reject identical files.
    seen = set()
    with ZipFile(args.archive) as archive:
        x_train, y_train, train_paths = sample(archive, "train", args.train_per_class, 4841, seen)
        x_test, y_test, test_paths = sample(archive, "test", args.test_per_class, 4842, seen)
    model = make_pipeline(StandardScaler(), LinearSVC(C=1, max_iter=10000, random_state=4841))
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, average="binary", pos_label=1, zero_division=0
    )
    tn, fp, fn, tp = map(int, confusion_matrix(y_test, predictions, labels=[0, 1]).ravel())
    metrics = dict(train_size=len(y_train), test_size=len(y_test),
                   accuracy=accuracy_score(y_test, predictions), precision=precision,
                   recall=recall, f1=f1, tn=tn, fp=fp, fn=fn, tp=tp)
    args.output.mkdir(parents=True, exist_ok=True)
    data = json.dumps(metrics, indent=2)
    (args.output / "metrics.json").write_text(data + "\n")
    (args.output / "train_files.txt").write_text("\n".join(train_paths) + "\n")
    with (args.output / "test_predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("archive_path", "ground_truth", "prediction"))
        writer.writerows(zip(test_paths, y_test, predictions))
    print(data)


if __name__ == "__main__":
    main()
