"""Hadamard-29 validation and exact scoring, independent of candidate code.

The normalization is the constant in SimpleTES's evaluator, not the different
formula printed in its README. See examples/hadamard/sources.json.
"""

import numpy as np


MATRIX_SIZE = 29
SCORE_NORMALIZER = 1270698346568170340352
REFERENCE_DETERMINANT = 1188957517256767569920
REFERENCE_SCORE = REFERENCE_DETERMINANT / SCORE_NORMALIZER


def validate_matrix(value):
    """Return a validated sign matrix; never round or repair candidate output."""
    try:
        matrix = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"matrix is not a numeric array: {error}") from error
    if matrix.shape != (MATRIX_SIZE, MATRIX_SIZE):
        raise ValueError(f"expected a (29, 29) matrix, got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError("matrix contains non-finite entries")
    if not np.all((matrix == 1) | (matrix == -1)):
        raise ValueError("every matrix entry must be exactly +1 or -1")
    return matrix.astype(np.int8)


def exact_determinant(matrix):
    """Signed integer determinant using pivoted, fraction-free elimination.

    Callers validate entries before conversion. Python integers prevent the
    overflow that a NumPy integer matrix would cause during elimination.
    """
    rows = [[int(value) for value in row] for row in matrix]
    size = len(rows)
    if any(len(row) != size for row in rows):
        raise ValueError("determinant requires a square matrix")
    if not size:
        return 1
    sign, previous = 1, 1
    for k in range(size - 1):
        pivot_row = next((i for i in range(k, size) if rows[i][k]), None)
        if pivot_row is None:
            return 0
        if pivot_row != k:
            rows[k], rows[pivot_row] = rows[pivot_row], rows[k]
            sign = -sign
        pivot = rows[k][k]
        for i in range(k + 1, size):
            left = rows[i][k]
            for j in range(k + 1, size):
                rows[i][j] = (pivot * rows[i][j] - left * rows[k][j]) // previous
            rows[i][k] = 0
        previous = pivot
    return sign * rows[-1][-1]
