"""Trivial baseline: predict the mean of the training field, ignoring kappa.

Every model error should be read against this baseline. Without it an error of
0.09 cannot be interpreted."""

import json
from pathlib import Path

import numpy as np

from verify import git_hash

OUT_DIR = Path("results") / "baseline"

def relative_l2_error(pred, target):
    """Mean relative L2 error over a batch of full fields, in physical units.
    
    pred, target: (n_samples, n_points)
    """
    pred = pred.reshape(len(target), -1)
    target = target.reshape(len(target), -1)
    rel_l2_per_sample = np.linalg.norm(pred - target, axis=1) / np.linalg.norm(target, axis=1)
    return rel_l2_per_sample.mean()

def main():
    n_train = 2048
    train = np.load("data/train/dataset.npz")["u"][:n_train]
    test = np.load("data/test/dataset.npz")["u"]

    mean_field = train.mean(axis=0)
    error = relative_l2_error(np.broadcast_to(mean_field, test.shape), test)

    flat = train.reshape(n_train, -1)
    spread = float(flat.std(axis=0).mean() / np.abs(flat).mean())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "metrics.json").write_text(json.dumps({
        "description": "mean training field as a constant predictor",
        "n_train": n_train,
        "test_error": float(error),
        "relative_spread": float(spread),
        "git_hash": git_hash(),
    }, indent=2))

    print(f"mean-field baseline (test): {error:.4f}")
    print(f"relative spread of the data: {spread:.4f}")

if __name__ == "__main__":
    main()