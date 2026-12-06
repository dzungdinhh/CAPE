"""Read the prepared experiment splits. Arrays are sequence, visit, feature."""

from pathlib import Path

import numpy as np


def read_split(dataset, root, split):
    if dataset != "synthetic":
        raise ValueError("This input reader accepts the synthetic task")
    with np.load(Path(root) / f"{split}.npz") as data:
        x = data["x"].astype(np.float32)
        y = data["y"]
    return x, y.astype(int), x != 0


def one_hot(labels, classes):
    valid = labels >= 0
    encoded = np.zeros((*labels.shape, classes), dtype=np.float32)
    encoded[valid] = np.eye(classes, dtype=np.float32)[labels[valid]]
    return encoded


def flatten(x):
    return x.transpose(0, 2, 1).reshape(len(x), -1)
