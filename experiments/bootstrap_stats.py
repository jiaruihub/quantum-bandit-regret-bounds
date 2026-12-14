"""Reproducible percentile bootstrap (paired resampling of trials)."""

from __future__ import annotations

import hashlib

import numpy as np


def cell_seed(base: int, *key: object) -> int:
    digest = hashlib.blake2b("|".join(map(repr, (base,) + key)).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, resamples: int, seed: int, level: float = 0.95
) -> dict:
    """Percentile bootstrap of mean(a), mean(b) and mean(b - a), resampling trial pairs jointly."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(a)
    if n != len(b) or n == 0:
        raise ValueError("paired samples must have equal positive length")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(resamples, n))
    lo_q, hi_q = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    out = {}
    for name, x in (("a", a), ("b", b), ("diff", b - a)):
        boot = x[idx].mean(axis=1)
        out[f"mean_{name}"] = float(x.mean())
        out[f"lo_{name}"] = float(np.percentile(boot, lo_q))
        out[f"hi_{name}"] = float(np.percentile(boot, hi_q))
        out[f"sd_{name}"] = float(x.std(ddof=1)) if n > 1 else 0.0
    return out
