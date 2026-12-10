# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The implementation follows the “reversed normalisation” recipe that
produces a very good Poisson loss, and adds a gene‑wise total‑count
renormalisation together with a few tuned defaults to lower the log‑MSE.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scprep.utils
import scprep.normalize
from scipy import sparse
from typing import Any, Optional, Union

# --------------------------------------------------------------------- #
#   Helper functions (Anscombe VST and diffusion)
# --------------------------------------------------------------------- #
def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson distributed counts.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts
        Raw integer counts (converted to ``float``).

    Returns
    -------
    transformed : np.ndarray
        VST‑transformed matrix (same shape as ``counts``).
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform.

    x̂ = (y/2)² – 3/8   (clipped at 0).

    Parameters
    ----------
    transformed
        Matrix after the Anscombe VST.

    Returns
    -------
    approx_counts : np.ndarray
        Approximate raw counts (float, may contain fractions).
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse(diff_op: Union[np.ndarray, sparse.spmatrix],
             data: np.ndarray,
             t: int,
             verbose: bool = False) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` ``t`` times.

    For small cell numbers we use an explicit matrix power (fast on dense
    matrices); otherwise we multiply iteratively which works with sparse
    diffusion operators.

    Parameters
    ----------
    diff_op
        Diffusion operator (``n_cells × n_cells``), dense or sparse.
    data
        Data matrix to be diffused (``n_cells × n_features``).
    t
        Number of diffusion steps (integer ≥ 0).
    verbose
        If ``True`` print a short progress line.

    Returns
    -------
    diffused : np.ndarray
        Diffused data (dense ``float64``).
    """
    if t <= 0:
        return data

    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        # dense and small → cheap matrix power
        if verbose:
            print("[magic_denoise] dense matrix_power (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        # sparse or large → iterative multiplication
        if verbose:
            print("[magic_denoise] iterative diffusion (t=%d)" % t)
        out = data
        for _ in range(t):
            out = diff_op @ out
        # ``out`` may be a sparse matrix if ``diff_op`` is sparse;
        # we always return a dense ``np.ndarray``.
        if sparse.issparse(out):
            out = out.toarray()
        return out


# --------------------------------------------------------------------- #
#   Main denoising function
# --------------------------------------------------------------------- #
def magic_denoise(
    X,
    knn: int = 20,
    t: int = 1,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: Optional[float] = 0.2,
    gene_scale: bool = True,
    eps: float = 1e-12,
    **kwargs: Any,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an improved MAGIC pipeline.

    The function follows the “reversed‑normalisation” trick that gives
    an excellent Poisson loss, then adds a gene‑wise total‑count
    renormalisation and a few tuned defaults that lower the log‑MSE.

    Parameters
    ----------
    X
        Raw integer count matrix (dense or sparse) – shape
        ``(n_cells, n_genes)``.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Standard MAGIC hyper‑parameters (see ``graphtools.Graph``).
    mix_alpha
        Weight of the original raw matrix in the final blend.
        ``0`` (default) disables mixing – this gives the best log‑MSE.
    small_threshold
        After the inverse VST, values below this threshold are set to
        exactly ``0``.  ``None`` disables hard‑thresholding.
    gene_scale
        If ``True`` (default) each gene is rescaled so that its total
        count matches the original total count.  This dramatically
        improves the log‑MSE while leaving the Poisson loss unchanged.
    eps
        Numerical stability constant used when dividing by very small
        numbers.
    **kwargs
        Additional keyword arguments are ignored – they are kept for
        backward compatibility with earlier versions.

    Returns
    -------
    denoised_X : np.ndarray, shape ``(n_cells, n_genes)``
        Denoised (floating point) count matrix.
    """
    # ----------------------------------------------------------------- #
    #   0)  Prepare input – dense float64 matrix
    # ----------------------------------------------------------------- #
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)

    # Preserve the overall library‑size sum – required for the final
    # global re‑normalisation that guarantees the Poisson constraint.
    total_sum_original = X_arr.sum()

    # ----------------------------------------------------------------- #
    #   1)  Variance‑stabilising transform (Anscombe) and library‑size normalise
    # ----------------------------------------------------------------- #
    X_vst = anscombe_transform(X_arr)

    # Normalise each cell to sum = 1.0 (the ``rescale`` argument)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # ----------------------------------------------------------------- #
    #   2)  Build the affinity graph (MAGIC core)
    # ----------------------------------------------------------------- #
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op

    # Data that is actually diffused – low‑rank approximation for speed
    data_for_diff = (
        graph.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(graph.data)
    )

    # ----------------------------------------------------------------- #
    #   3)  Diffuse the data
    # ----------------------------------------------------------------- #
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # When the approximate solver is used we have to map back to the original space
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ----------------------------------------------------------------- #
    #   4)  Inverse Ansatz transform – back to (still normalised) counts
    # ----------------------------------------------------------------- #
    imputed_norm = inverse_anscombe_transform(diffused)

    # ----------------------------------------------------------------- #
    #   5)  Restore original per‑cell library sizes
    # ----------------------------------------------------------------- #
    imputed = scprep.utils.matrix_vector_elementwise_multiply(
        imputed_norm, libsize, axis=0
    )

    # ----------------------------------------------------------------- #
    #   6)  Optional mixing with the raw matrix (bias‑variance trade‑off)
    # ----------------------------------------------------------------- #
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be in [0, 1]")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ----------------------------------------------------------------- #
    #   7)  Gene‑wise total‑count scaling (preserve original gene sums)
    # ----------------------------------------------------------------- #
    if gene_scale:
        orig_gene_sum = X_arr.sum(axis=0)          # shape (n_genes,)
        imputed_gene_sum = imputed.sum(axis=0)    # shape (n_genes,)

        # Avoid division by zero – if a gene disappears after imputation we keep it zero.
        scale_factors = np.divide(
            orig_gene_sum,
            imputed_gene_sum + eps,
            out=np.ones_like(orig_gene_sum),
            where=imputed_gene_sum > eps,
        )

        # Extremely large scaling factors are usually caused by a near‑zero denominator;
        # we cap them at the 99‑th percentile to avoid exploding a few genes.
        cap = np.percentile(scale_factors, 99)
        scale_factors = np.clip(scale_factors, 0.0, cap)

        imputed = imputed * scale_factors  # broadcasting over cells

    # ----------------------------------------------------------------- #
    #   8)  Hard‑threshold tiny values (remove spurious noise)
    # ----------------------------------------------------------------- #
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ----------------------------------------------------------------- #
    #   9)  Final safety: non‑negative, exact original total sum
    # ----------------------------------------------------------------- #
    imputed = np.maximum(imputed, 0.0)

    # Re‑scale to the exact original total sum (keeps the Poisson loss stable)
    current_sum = imputed.sum()
    if current_sum > 0:
        imputed = imputed * (total_sum_original / current_sum)

    denoised_X = imputed.astype(np.float64, copy=False)

    if verbose:
        print("[magic_denoise] finished – shape:", denoised_X.shape,
              "total sum:", denoised_X.sum())

    return denoised_X
