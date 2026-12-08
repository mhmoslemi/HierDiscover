"""High-precision complex-eigenvalue refinement for leaky-mode loss extraction.

Implements the algebra layer of docs/design/high_precision_eigensolver.md (v1.1):
a fixed-shift inverse-iteration eigenpair refiner plus a *stationary* (T-symmetric,
transpose-form) Rayleigh-quotient extractor evaluated with compensated (Dot2)
arithmetic. Together they push the extraction error of the generalized
complex-symmetric problem ``A x = beta^2 B x`` from first order O(eta) in the
eigenvector error down to O(eta^2) + O(eps*nnz), which is what resolves confinement
losses far below the ~300 dB/km Ritz-value noise floor of the coarse ARPACK solve
(see vectorial_fem_bodyfitted.md section 6.12 for the floor diagnosis).

Design constraints honoured here:

* **Pure float64 error-free transformations (EFT).** Windows/numpy provide neither
  float128 nor an FMA primitive, so TwoProd uses the Dekker split and TwoSum the
  Knuth branch-free form -- both exact in IEEE double arithmetic and fully
  vectorized with numpy.
* **T-symmetric (transpose) bilinear forms everywhere -- never conjugated.** For a
  complex-symmetric pencil the quotient ``x^T A x / x^T B x`` is stationary at an
  eigenvector (extraction error O(eta^2)); the conjugated quotient is NOT
  stationary and degrades to first order.
* **One shared LU per shift.** ``scipy.sparse.linalg.eigs`` does not expose its
  internal factorization, so the refiner factors ``A - sigma B`` once (``splu``)
  and the caller shares that factorization across all modes of the same solve via
  the ``lu`` parameter.

This module is pure numpy/scipy algebra with zero geometry dependencies; it is
independently unit-tested against exact rational arithmetic and a synthetic
complex-symmetric pencil with a known Im(lambda) = 1e-12*|Re(lambda)| eigenvalue
(gate G1 of the design spec).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

__all__ = [
    "RefineConfig",
    "RefineResult",
    "dot2",
    "dot2_complex_t",
    "rayleigh_quotient_dot2",
    "refine_eigenpair",
]

# Dekker split constant for IEEE binary64: 2**27 + 1.
_SPLIT_FACTOR = 134217729.0

# Relative threshold below which x^T B x is treated as quasi-null (the
# B-normalization of a complex-symmetric problem can genuinely vanish).
_QUASI_NULL_REL = 1e-14


# --------------------------------------------------------------------------- #
# Error-free transformations (vectorized, float64)
# --------------------------------------------------------------------------- #
def _two_sum(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Knuth TwoSum: return ``(s, e)`` with ``s + e == a + b`` exactly.

    Branch-free error-free transformation valid for any IEEE double inputs
    (element-wise on arrays). Each arithmetic op is a separate numpy ufunc call,
    so no compiler contraction/FMA can break the algebra.
    """
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _two_prod(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Dekker/Veltkamp TwoProd: return ``(p, e)`` with ``p + e == a * b`` exactly.

    Uses the Veltkamp split (factor 2^27 + 1) since numpy exposes no FMA.
    Exact provided no overflow/underflow occurs (|a|,|b| < ~2^970 -- far beyond
    the O(1)-O(35) matrix entries this module sees).
    """
    p = a * b
    ta = _SPLIT_FACTOR * a
    ah = ta - (ta - a)
    al = a - ah
    tb = _SPLIT_FACTOR * b
    bh = tb - (tb - b)
    bl = b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def _sum2(values: np.ndarray) -> float:
    """Compensated sum of a 1-D float64 array (pairwise EFT reduction tree).

    The head is reduced by a vectorized TwoSum tree whose rounding errors are all
    captured; captured errors are accumulated in working precision, matching the
    error behaviour of Ogita-Rump-Oishi Sum2 (result error ~ eps*|sum| +
    eps^2 * sum|values|) while staying fully vectorized (log2(n) passes).
    """
    work = np.asarray(values, dtype=np.float64).ravel()
    if work.size == 0:
        return 0.0
    err = 0.0
    while work.size > 1:
        m = work.size // 2
        a = work[0 : 2 * m : 2]
        b = work[1 : 2 * m : 2]
        s, e = _two_sum(a, b)
        err += float(e.sum())
        if work.size % 2:
            work = np.concatenate([s, work[-1:]])
        else:
            work = s
    return float(work[0]) + err


def dot2(x: np.ndarray, y: np.ndarray) -> float:
    """Compensated real dot product (Ogita-Rump-Oishi Dot2 accuracy class).

    Products are expanded exactly with TwoProd; the exact product heads and error
    terms are then reduced with the compensated pairwise tree. Result error is
    ~ eps*|x.y| + O(eps^2)*sum|x_i y_i| -- i.e. immune to catastrophic
    cancellation up to condition numbers ~1/eps.

    Args:
        x: 1-D real array.
        y: 1-D real array of the same length.

    Returns:
        The compensated dot product as a float.
    """
    xv = np.asarray(x, dtype=np.float64).ravel()
    yv = np.asarray(y, dtype=np.float64).ravel()
    if xv.size == 0:
        return 0.0
    p, e = _two_prod(xv, yv)
    return _sum2(np.concatenate([p, e]))


def dot2_complex_t(x: np.ndarray, z: np.ndarray) -> complex:
    """Compensated UNCONJUGATED complex dot product ``x^T z`` (transpose form).

    No conjugation anywhere -- this is the bilinear form under which a
    complex-symmetric pencil's Rayleigh quotient is stationary. Real and
    imaginary parts are each computed as a single length-2n real Dot2, so the
    cancellation-prone imaginary part ``sum(xr*zi + xi*zr)`` is compensated
    across ALL terms jointly.

    Args:
        x: 1-D complex array.
        z: 1-D complex array of the same length.

    Returns:
        ``x^T z`` as a Python complex.
    """
    xv = np.asarray(x, dtype=np.complex128).ravel()
    zv = np.asarray(z, dtype=np.complex128).ravel()
    xr = np.ascontiguousarray(xv.real)
    xi = np.ascontiguousarray(xv.imag)
    zr = np.ascontiguousarray(zv.real)
    zi = np.ascontiguousarray(zv.imag)
    head = np.concatenate([xr, xi])
    re = dot2(head, np.concatenate([zr, -zi]))
    im = dot2(head, np.concatenate([zi, zr]))
    return complex(re, im)


def rayleigh_quotient_dot2(a_mat: Any, b_mat: Any, x: np.ndarray) -> complex:
    """Stationary T-symmetric Rayleigh quotient ``x^T A x / x^T B x`` via Dot2.

    For complex-symmetric ``A``/``B`` this quotient is stationary at eigenvectors,
    so its error is O(eta^2) in the eigenvector error eta (plus the float64
    rounding of the two sparse mat-vecs, ~eps*nnz*|A| absolute -- the design's
    algebraic floor). The transpose form is essential: a conjugated quotient is
    not stationary and would reintroduce O(eta) contamination.

    Args:
        a_mat: Sparse (or ndarray) matrix A.
        b_mat: Sparse (or ndarray) matrix B.
        x: Trial eigenvector.

    Returns:
        The quotient as a Python complex.

    Raises:
        ValueError: If ``x^T B x`` is exactly zero (quasi-null trial vector).
    """
    xv = np.asarray(x, dtype=np.complex128).ravel()
    ax = a_mat @ xv
    bx = b_mat @ xv
    num = dot2_complex_t(xv, ax)
    den = dot2_complex_t(xv, bx)
    if den == 0:
        raise ValueError("quasi-null B-norm: x^T B x == 0")
    return num / den


# --------------------------------------------------------------------------- #
# Configuration / result containers (spec section 4.1)
# --------------------------------------------------------------------------- #
@dataclass
class RefineConfig:
    """Configuration for :func:`refine_eigenpair`.

    Attributes:
        max_iters: Inverse-iteration steps per LU round (upper bound).
        residual_tol: Relative residual target ``||Ax - lam Bx|| / ||Ax||``.
        overlap_min: Minimum |overlap| with the seed mode; enforced by the CALLER
            (fem wiring) to reject branch jumps near degenerate pairs.
        refactor_trust: Trust-region ratio -- refactor once at the current lambda
            when ``|lam_K - sigma| > refactor_trust * |lam0 - sigma|`` and the
            iteration has not converged.
        max_refactor: Maximum number of LU refactorizations (shift moves).
    """

    max_iters: int = 5
    residual_tol: float = 1e-12
    overlap_min: float = 0.9
    refactor_trust: float = 0.1
    max_refactor: int = 1

    def __post_init__(self) -> None:
        if self.max_iters < 1:
            raise ValueError(f"max_iters must be >= 1, got {self.max_iters}")
        if self.residual_tol < 0:
            raise ValueError(
                f"residual_tol must be >= 0, got {self.residual_tol}"
            )
        if not 0.0 < self.overlap_min <= 1.0:
            raise ValueError(
                f"overlap_min must be in (0, 1], got {self.overlap_min}"
            )
        if self.refactor_trust <= 0:
            raise ValueError(
                f"refactor_trust must be > 0, got {self.refactor_trust}"
            )
        if self.max_refactor < 0:
            raise ValueError(
                f"max_refactor must be >= 0, got {self.max_refactor}"
            )


@dataclass
class RefineResult:
    """Outcome of :func:`refine_eigenpair`.

    Attributes:
        eigenvalue: Refined generalized eigenvalue (beta^2).
        eigenvector: Refined, B-normalized eigenvector.
        residual: Final relative residual ``||Ax - lam Bx|| / ||Ax||``.
        iterations: Total inverse-iteration steps performed.
        refactored: Number of trust-region LU refactorizations performed.
        converged: False means the caller should fall back to the coarse value.
    """

    eigenvalue: complex
    eigenvector: np.ndarray
    residual: float
    iterations: int
    refactored: int
    converged: bool


# --------------------------------------------------------------------------- #
# Fixed-shift inverse-iteration refinement (spec section 3.1)
# --------------------------------------------------------------------------- #
def _b_normalize(
    b_mat: Any, x: np.ndarray
) -> Tuple[bool, np.ndarray]:
    """B-normalize ``x`` in the T-bilinear form ``x^T B x`` (principal sqrt).

    Returns ``(ok, x_normalized)``. ``ok`` is False when ``x^T B x`` is
    quasi-null relative to ``||x|| * ||Bx||`` -- the pathological case for a
    complex-symmetric metric, in which the refiner degrades gracefully.
    """
    bx = b_mat @ x
    t = np.dot(x, bx)  # transpose form: no conjugation
    scale = float(np.linalg.norm(x) * np.linalg.norm(bx))
    if abs(t) <= _QUASI_NULL_REL * scale or t == 0:
        return False, x
    return True, x / np.sqrt(t)


def refine_eigenpair(
    a_mat: Any,
    b_mat: Any,
    lam0: complex,
    x0: np.ndarray,
    sigma: Optional[complex] = None,
    lu: Optional[Any] = None,
    config: Optional[RefineConfig] = None,
) -> RefineResult:
    """Refine one generalized eigenpair of the complex-symmetric pencil (A, B).

    Fixed-shift inverse iteration (linear convergence with ratio
    ``|lam - sigma| / |lam_2 - sigma|``, small when the coarse shift hugs the
    target) followed each step by the stationary T-symmetric Dot2 quotient.
    A single trust-region refactorization moves the shift to the current lambda
    if the first round stalls (spec section 3.1 pseudo-code).

    Args:
        a_mat: Sparse matrix A of ``A x = lam B x`` (complex-symmetric).
        b_mat: Sparse matrix B (complex-symmetric).
        lam0: Coarse eigenvalue (Ritz value) used as the trust-region anchor.
        x0: Coarse eigenvector seed.
        sigma: Fixed shift; defaults to ``lam0``. Should be the coarse solve's
            shift so a caller-shared ``lu`` matches.
        lu: Optional pre-computed ``splu(A - sigma*B)`` shared across modes of
            the same solve; factored internally (once) when None.
        config: Refinement settings; library defaults when None.

    Returns:
        A :class:`RefineResult`; ``converged=False`` signals the caller to keep
        the coarse eigenvalue (degradation path -- never raises for numerical
        stalls, only for structurally invalid inputs).
    """
    from scipy import sparse
    from scipy.sparse.linalg import splu

    cfg = config or RefineConfig()
    a_csr = a_mat.tocsr() if sparse.issparse(a_mat) else sparse.csr_matrix(a_mat)
    b_csr = b_mat.tocsr() if sparse.issparse(b_mat) else sparse.csr_matrix(b_mat)
    a_csr = a_csr.astype(np.complex128)
    b_csr = b_csr.astype(np.complex128)

    sig = complex(lam0) if sigma is None else complex(sigma)
    lam_anchor = complex(lam0)

    x_seed = np.asarray(x0, dtype=np.complex128).ravel()
    ok, x = _b_normalize(b_csr, x_seed)
    if not ok:
        return RefineResult(
            eigenvalue=lam_anchor,
            eigenvector=x_seed,
            residual=float("inf"),
            iterations=0,
            refactored=0,
            converged=False,
        )

    if lu is None:
        lu = splu((a_csr - sig * b_csr).tocsc())

    lam = lam_anchor
    residual = float("inf")
    iterations = 0
    refactored = 0
    converged = False

    for _round in range(1 + cfg.max_refactor):
        for _k in range(cfg.max_iters):
            y = lu.solve(b_csr @ x)
            ok, x_new = _b_normalize(b_csr, y)
            if not ok:
                return RefineResult(
                    eigenvalue=lam,
                    eigenvector=x,
                    residual=residual,
                    iterations=iterations,
                    refactored=refactored,
                    converged=False,
                )
            x = x_new
            ax = a_csr @ x
            bx = b_csr @ x
            num = dot2_complex_t(x, ax)
            den = dot2_complex_t(x, bx)
            if den == 0:
                return RefineResult(
                    eigenvalue=lam,
                    eigenvector=x,
                    residual=residual,
                    iterations=iterations,
                    refactored=refactored,
                    converged=False,
                )
            lam = num / den
            r_num = float(np.linalg.norm(ax - lam * bx))
            r_den = float(np.linalg.norm(ax))
            residual = r_num / r_den if r_den > 0 else float("inf")
            iterations += 1
            if residual < cfg.residual_tol:
                converged = True
                break
        if converged:
            break
        drift = abs(lam - sig)
        base = abs(lam_anchor - sig)
        if refactored < cfg.max_refactor and drift > cfg.refactor_trust * base:
            sig = lam
            lu = splu((a_csr - sig * b_csr).tocsc())
            refactored += 1
        else:
            break

    return RefineResult(
        eigenvalue=complex(lam),
        eigenvector=x,
        residual=float(residual),
        iterations=iterations,
        refactored=refactored,
        converged=converged,
    )
