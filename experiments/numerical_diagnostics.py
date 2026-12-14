"""Stored binary64 output diagnostics; these values do not grant certification."""

from __future__ import annotations

from fractions import Fraction


def experiment_metadata() -> dict:
    return dict(
        experiment_kind="controlled_estimator_interface",
        estimator_output_kind="synthetic",
        cost_model="normalized_interface",
        numerical_certification="not_certified",
        strict_theorem_eligible=False,
    )


def output_diagnostics(y, mean, eps, u) -> dict:
    """Measure projection error against the stored inputs using exact fractions."""
    fy, fm, fe, fu = map(Fraction.from_float, map(float, (y, mean, eps, u)))
    if fe <= 0:
        raise ValueError("diagnostic epsilon must be positive")
    ratio = abs(fy - fm) / fe
    return dict(
        stored_mean_error_ratio=float(ratio),
        stored_mean_contract_violation=ratio > 1,
        output_projection_abs_error=float(abs(fy - (fm + fe * fu))),
    )
