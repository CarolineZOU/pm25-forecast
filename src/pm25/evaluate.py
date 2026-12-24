"""Error metrics and a block bootstrap for the uncertainty of the gain over a baseline."""
from __future__ import annotations

import numpy as np


def errors(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    residual = y - p
    return {"RMSE": float(np.sqrt(np.mean(residual ** 2))),
            "MAE": float(np.mean(np.abs(residual)))}


def skill_interval(y: np.ndarray, p: np.ndarray, base: np.ndarray, block: int = 14,
                   draws: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """RMSE reduction against a baseline, with a 95% interval.

    Days are resampled in blocks because neighbouring days are correlated.
    """
    err, ref = ((y - p) ** 2).mean(axis=1), ((y - base) ** 2).mean(axis=1)
    n, rng = len(err), np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(draws, int(np.ceil(n / block))))
    idx = (starts[..., None] + np.arange(block)).reshape(draws, -1)[:, :n]
    sims = 1 - np.sqrt(err[idx].mean(axis=1) / ref[idx].mean(axis=1))
    low, high = np.percentile(sims, [2.5, 97.5])
    return float(1 - np.sqrt(err.mean() / ref.mean())), float(low), float(high)
