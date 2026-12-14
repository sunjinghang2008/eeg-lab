"""Shared data helpers; no training-framework dependency."""
from pathlib import Path
import numpy as np


def load_subject(data_dir: Path, subject: int):
    with np.load(Path(data_dir) / f"subj-{subject}.npz", allow_pickle=True) as d:
        return d["X"], d["y"], d["session"].astype(str)


def split_sessions(sessions):
    names = sorted(set(sessions))
    if len(names) != 2:
        raise ValueError(f"Expected exactly two sessions, got {names}")
    return names[0], names[1]


def standardize(train_X, *others):
    mean = train_X.mean(axis=(0, 2), keepdims=True)
    std = train_X.std(axis=(0, 2), keepdims=True) + 1e-6
    return [(x - mean) / std for x in (train_X, *others)]


def calibration_order(y, seed=0):
    """Nested, class-balanced calibration order, independent of model seed."""
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(np.flatnonzero(y == c)).tolist() for c in sorted(set(y))]
    order = []
    while any(groups):
        for group in groups:
            if group:
                order.append(group.pop())
    return np.asarray(order, dtype=int)
