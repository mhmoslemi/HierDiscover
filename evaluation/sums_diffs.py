"""Independent validation and scoring for the SimpleTES sum–difference task."""

import math

import numpy as np


MIN_SET_SIZE = 2
MAX_SET_SIZE = 512
MIN_INT = -1_000_000
MAX_INT = 1_000_000
INTEGER_ATOL = 1e-9
REPORTED_ATOL = 1e-9
REFERENCE_SCORE = 1.143975


def validate_set(candidate):
    """Return sorted distinct integers under the upstream validation contract."""
    if candidate is None:
        raise ValueError("Candidate set is None")
    try:
        raw = candidate.reshape(-1).tolist() if isinstance(candidate, np.ndarray) else list(candidate)
    except TypeError as error:
        raise ValueError("Candidate set is not iterable") from error
    values = set()
    for index, value in enumerate(raw):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Element {index} is not numeric") from error
        if not math.isfinite(number):
            raise ValueError(f"Element {index} is not finite")
        integer = round(number)
        if abs(number - integer) > INTEGER_ATOL:
            raise ValueError(f"Element {index} is not an integer: {number}")
        if not MIN_INT <= integer <= MAX_INT:
            raise ValueError(f"Element {index}={integer} is outside [{MIN_INT}, {MAX_INT}]")
        values.add(integer)
    if not MIN_SET_SIZE <= len(values) <= MAX_SET_SIZE:
        raise ValueError(f"Expected 2–512 distinct integers, got {len(values)}")
    return sorted(values)


def set_metrics(values):
    """Compute exact sum/difference cardinalities for a validated integer set."""
    size = len(values)
    sums = {a + b for a in values for b in values}
    differences = {a - b for a in values for b in values}
    sum_ratio = len(sums) / size
    diff_ratio = len(differences) / size
    if sum_ratio <= 1.0 or diff_ratio <= 1.0:
        raise ValueError("Both sum and difference expansion ratios must be > 1")
    score = math.log(sum_ratio) / math.log(diff_ratio)
    if not math.isfinite(score):
        raise ValueError("Computed C(A) is not finite")
    return {
        "c_value": score,
        "set_size": size,
        "sumset_size": len(sums),
        "diffset_size": len(differences),
        "sum_ratio": sum_ratio,
        "diff_ratio": diff_ratio,
    }


def evaluate_solution(candidate, reported_c=None):
    values = validate_set(candidate)
    metrics = set_metrics(values)
    if reported_c is not None:
        try:
            reported = float(reported_c)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("reported_c is not a float") from error
        if not math.isfinite(reported):
            raise ValueError("reported_c is not finite")
        if abs(reported - metrics["c_value"]) > REPORTED_ATOL:
            raise ValueError(
                f"Reported C(A) mismatch: reported {reported:.12f}, "
                f"computed {metrics['c_value']:.12f}")
    return values, metrics
