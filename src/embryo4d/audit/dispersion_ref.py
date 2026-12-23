"""Pure computations for the model-free dispersion reference audit."""

from collections.abc import Sequence
from math import isfinite

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist


THRESHOLD = 0.5


def true_terms(vectors: np.ndarray, obs: np.ndarray) -> tuple[float, float]:
    if len(vectors) < 2:
        raise ValueError("At least two vectors are required")
    vectors = np.asarray(vectors, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        return float(pdist(vectors).mean()), float(np.linalg.norm(vectors - obs, axis=1).mean())


def mean_terms(vectors: np.ndarray, obs: np.ndarray) -> tuple[float, float]:
    if len(vectors) < 1:
        raise ValueError("At least one vector is required")
    vectors = np.asarray(vectors, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        return 0.0, float(np.linalg.norm(vectors.mean(axis=0) - obs))


def ratio(a: Sequence[float], e: Sequence[float]) -> float:
    a = np.asarray(a, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    if not a.size or not e.size or not np.isfinite(a).all() or not np.isfinite(e).all():
        return float("nan")
    with np.errstate(over="ignore", invalid="ignore"):
        numerator, denominator = a.mean(), e.mean()
        if not isfinite(numerator) or not isfinite(denominator) or denominator == 0:
            return float("nan")
        result = numerator / denominator
    return float(result) if isfinite(result) else float("nan")


def total_ratio(table: pd.DataFrame) -> float:
    if table.empty or table.duplicated(["fold", "landmark"]).any():
        return float("nan")
    terms = table[["a", "e"]].to_numpy(dtype=np.float64)
    if not np.isfinite(terms).all():
        return float("nan")
    # Positional groups permit NumPy means, which propagate overflow and NaN.
    folds = table.groupby("fold", sort=False, dropna=False).indices
    with np.errstate(over="ignore", invalid="ignore"):
        by_fold = np.array([terms[rows].mean(axis=0) for rows in folds.values()])
    return ratio(by_fold[:, 0], by_fold[:, 1])


def verdict(r_neg: float, r_true: float) -> str:
    if isfinite(r_neg) and isfinite(r_true) and r_neg < THRESHOLD <= r_true:
        return "consistent"
    return "pause"
