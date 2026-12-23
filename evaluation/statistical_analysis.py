"""Statistical analysis utilities for checkpoint comparison."""

from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np


def mean_confidence_interval(values: List[float], confidence: float = 0.95):
    """Return (mean, ci_half_width) for a list of values."""
    if not values:
        return None, None
    arr = np.array(values, dtype=float)
    n = len(arr)
    mean = float(arr.mean())
    if n < 2:
        return mean, 0.0
    se = float(arr.std(ddof=1) / math.sqrt(n))
    # Approximate 95% CI using t-distribution critical value (~1.96 for large n).
    from scipy import stats  # type: ignore

    tcrit = float(stats.t.ppf((1 + confidence) / 2, n - 1))
    half = tcrit * se
    return mean, half


def compare_checkpoints(results_dir: str) -> Dict:
    """Aggregate per-checkpoint results JSON files into a comparison dict."""
    comparison = {}
    for fname in os.listdir(results_dir):
        if fname.endswith(".json") and fname != "comparison.csv":
            path = os.path.join(results_dir, fname)
            with open(path) as f:
                data = json.load(f)
            model = data.get("model", fname)
            comparison[model] = data
    return comparison
