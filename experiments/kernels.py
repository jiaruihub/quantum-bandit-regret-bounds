"""Deterministic keyed randomness and synthetic estimator outputs."""

from __future__ import annotations

import hashlib
from typing import Sequence

KERNELS = ("paired_uniform", "zero_error", "independent_uniform")


def _key_bytes(key: Sequence[object]) -> bytes:
    return "|".join(repr(k) for k in key).encode("utf-8")


def keyed_uniform01(*key: object) -> float:
    """Uniform(0,1)-distributed float in [0,1) determined by `key` (53 random bits)."""
    digest = hashlib.blake2b(_key_bytes(key), digest_size=8).digest()
    return (int.from_bytes(digest, "little") >> 11) * (1.0 / 9007199254740992.0)


def keyed_symmetric(*key: object) -> float:
    """U ~ Uniform[-1,1) determined by `key`."""
    return 2.0 * keyed_uniform01(*key) - 1.0


def keyed_choice(candidates: Sequence[int], *key: object) -> int:
    """Uniformly random element of `candidates` determined by `key`."""
    if len(candidates) == 1:
        return int(candidates[0])
    idx = int(keyed_uniform01(*key) * len(candidates))
    return int(candidates[min(idx, len(candidates) - 1)])


def successful_error(
    kernel: str, eps: float, method: str, key: Sequence[object]
) -> tuple[float, float]:
    """Return (U, error); paired_uniform excludes the method from its random key."""
    if kernel == "paired_uniform":
        u = keyed_symmetric("estimate", *key)
    elif kernel == "zero_error":
        u = 0.0
    elif kernel == "independent_uniform":
        u = keyed_symmetric("estimate-independent", method, *key)
    else:
        raise ValueError(f"unknown kernel {kernel!r}")
    err = eps * u
    if not abs(err) <= eps:
        raise AssertionError("successful-output kernel violated |error| <= eps")
    return u, err
