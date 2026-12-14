"""Shared rational conversion and uncertified numerical rounding for schedule references."""

from __future__ import annotations

from fractions import Fraction
from typing import Any


class ScheduleDomainError(ValueError):
    def __init__(self, code, message, **parameters):
        self.code, self.parameters = code, parameters
        super().__init__(f"{code}: {message}")


class SchedulePrecisionError(ArithmeticError):
    def __init__(self, code, message, **parameters):
        self.code, self.parameters = code, parameters
        super().__init__(f"{code}: {message}")


def as_fraction(value: Any, *, name: str = "value") -> Fraction:
    if isinstance(value, bool):
        raise ScheduleDomainError("NOT_A_NUMBER", f"{name} must be numeric", name=name)
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ScheduleDomainError("NON_FINITE", f"{name} must be finite", name=name)
        return Fraction(value)
    if isinstance(value, str):
        return Fraction(value)
    raise ScheduleDomainError(
        "NOT_A_NUMBER", f"{name} has unsupported type {type(value)}", name=name
    )


def _resolve_integer(expr, rounding: str, min_dps: int, max_dps: int) -> int:
    import mpmath

    dps = min_dps
    while dps <= max_dps:
        with mpmath.workdps(dps):
            x = expr(dps)
            nearest = mpmath.nint(x)
            threshold = max(mpmath.mpf(1), abs(x)) * mpmath.mpf(10) ** (-dps + 10)
            if abs(x - nearest) > threshold:
                return int(mpmath.floor(x)) if rounding == "floor" else int(mpmath.ceil(x))
        dps *= 2
    raise SchedulePrecisionError(
        "ROUNDING_UNRESOLVED", f"cannot decide {rounding} at {max_dps} digits"
    )


def numerical_ceil(value, *, min_dps: int = 50, max_dps: int = 1600) -> int:
    from fractions import Fraction

    if isinstance(value, (int, Fraction)) and (not isinstance(value, bool)):
        v = Fraction(value)
        return -(-v.numerator // v.denominator)
    return _resolve_integer(value, "ceil", min_dps, max_dps)


def numerical_floor(value, *, min_dps: int = 50, max_dps: int = 1600) -> int:
    from fractions import Fraction

    if isinstance(value, (int, Fraction)) and (not isinstance(value, bool)):
        v = Fraction(value)
        return v.numerator // v.denominator
    return _resolve_integer(value, "floor", min_dps, max_dps)


def to_mpf(value, dps: int):
    import mpmath
    from fractions import Fraction

    with mpmath.workdps(dps):
        if isinstance(value, Fraction):
            return mpmath.mpf(value.numerator) / value.denominator
        return mpmath.mpf(value)
