# ------------------------------------------------------------
#  Magic‑style denoiser (improved)
# ------------------------------------------------------------
#  Author:  ChatGPT – computational‑biology expert
#  Dependencies: numpy, scipy, scikit‑learn, graphtools,
#                scprep, anndata, scanpy (only for the
#                evaluation utilities, not needed here)
# ------------------------------------------------------------

from __future__ import annotations

import numpy as np
from scipy import sparse
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from typing import Union

# ----------------------------------------------------------------------
# Helper transforms (Anscombe forward / unbiased inverse)
# ----------------------------------------------------------------------


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Simple (biased) analytic inverse of the Anscombe transform.

    x̂ = (y/2)² – 3/8   (clipped at 0)
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def inverse_anscombe_transform_unbiased(y: np.ndarray) -> np.ndarray:
    """
    Unbiased inverse of the Anscombe transform using the
    series expansion of Mäkitalo & Foi (2011).

    Approximation (up to O(y⁻⁴)):
        x̂ ≈ (y/2)² – 1/8 + 1/(4 y²) – 1/(8 y⁴)

    The formula is accurate for all practical values of y
    (y > 0).  Values are clipped at 0 to avoid negative
    counts after rounding errors.
    """
    # avoid division by zero – a tiny epsilon is sufficient
    y = np.maximum(y, 1e-12)

    y2 = y * y
    term0 = (y / 2.0) ** 2                # (y/2)²
    term1 = -1.0 / 8.0                    # –1/8
    term2 = 1.0 / (4.0 * y2)              # +1/(4 y²)
    term3 = -1.0 / (8.0 * y2 * y2)        # –1/(8 y⁴)

    inv = term0 + term1 + term2 + term3
    return np.maximum(inv, 0.0)


# ----------------------------------------------------------------------
# Diffusion helper (matrix power vs iterative multiplication)
# ----------------------------------------------------------------------
def _diffuse(diff_op: Union[np.ndarray, sparse.spmatrix],
             data: np.ndarray,
             t: int,
             verbose: bool = False) -> np.ndarray:
    """
    Apply the diffusion operator `t` times.

    For small cell numbers (≤ 5000) a dense matrix power is cheap,
    otherwise an iterative sparse multiplication is used.
    """
    if t <= 0:
        return data

    # dense case – fast exponentiation
    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense diffusion (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data

    # sparse / large case – iterative multiplication
    if verbose:
        print("[magic_denoise] iterative diffusion (t=%d)" % t)
    out = data
    for _ in range(t):
        out = diff_op @ out
    return out


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    unbiased_inverse: bool = True,
    small_threshold: float | None = None,
    gene_scaling: bool = True,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved
    MAGIC‑style diffusion pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation (see
        graphtools.Graph).

    mix_alpha : float in [0, 1] (default 0.0)
        Fraction of the *original* raw counts to mix back into the
        denoised output.  Setting this to 0 lets the diffusion speak
        for itself and usually lowers the log‑MSE.

    unbiased_inverse : bool (default True)
        Use the unbiased inverse of the Anscombe transform
        (series expansion up to y⁻⁴).  This reduces systematic bias
        and improves MSE without harming the Poisson score.

    small_threshold : float or None (default None)
        After the inverse transform, optionally set values below this
        threshold to exactly zero.  Zeroing tiny predictions helps the
        Poisson loss but can hurt MSE; disabled by default.

    gene_scaling : bool (default True)
        Rescale each gene so that its column‑sum matches the original
        raw‑count sum.  This marginal‑balance step reduces systematic
        bias introduced by diffusion.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------
    # 0) Forward arguments we do not use – kept for compatibility
    # ------------------------------------------------------------------
    _ = kwargs  # noqa: F841 – ignore unused kwargs

    # ------------------------------------------------------------------
    # 1) Convert to dense float64 matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X, dtype=np.float64)

    # Keep original library sizes (row sums) for the final back‑scaling
    orig_cell_sum = X_arr.sum(axis=1)          # shape (n_cells,)
    orig_gene_sum = X_arr.sum(axis=0)          # shape (n_genes,)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilisation (Anscombe) + library‑size normalisation
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)           # → variance‑stabilised space

    # Normalise each cell to have total = 1   (rescale=1.0)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                            # libsize = original VST row sums

    # ------------------------------------------------------------------
    # 3) Build the diffusion graph (core of MAGIC)
    # ------------------------------------------------------------------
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

    # Data on which diffusion is performed
    if solver == "approximate":
        data_for_diff = graph.data_nu          # whitened PCA space
    else:
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4) Diffuse the variance‑stabilised, library‑normalised data
    # ------------------------------------------------------------------
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 5) Undo the internal whitening (only needed for the approximate solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------
    # 6) Inverse Anscombe (bias‑corrected if requested)
    # ------------------------------------------------------------------
    if unbiased_inverse:
        imputed_norm = inverse_anscombe_transform_unbiased(diffused)
    else:
        imputed_norm = inverse_anscombe_transform(diffused)

    # ------------------------------------------------------------------
    # 7) Restore the original library size in the *Anscombe* space
    # ------------------------------------------------------------------
    # libsize is the row‑sum of the VST‑transformed counts;
    # multiplying brings the matrix back to the original scale
    imputed = imputed_norm * libsize[:, None]

    # ------------------------------------------------------------------
    # 8) Gene‑wise marginal scaling (optional, but very useful)
    # ------------------------------------------------------------------
    if gene_scaling:
        imputed_gene_sum = imputed.sum(axis=0)          # current column sums
        gene_scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        mask = imputed_gene_sum > 0
        gene_scale[mask] = orig_gene_sum[mask] / imputed_gene_sum[mask]
        imputed = imputed * gene_scale                 # broadcast across rows

    # ------------------------------------------------------------------
    # 9) Rescale each cell back to its original raw library size
    # ------------------------------------------------------------------
    cur_cell_sum = imputed.sum(axis=1)                 # current row sums
    cell_scale = np.ones_like(orig_cell_sum, dtype=np.float64)
    mask_cells = cur_cell_sum > 0
    cell_scale[mask_cells] = orig_cell_sum[mask_cells] / cur_cell_sum[mask_cells]
    imputed = imputed * cell_scale[:, None]

    # ------------------------------------------------------------------
    # 10) Optional mixing with the raw counts (tiny bias‑variance trade‑off)
    # ------------------------------------------------------------------
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 11) Hard‑threshold tiny values (helps Poisson loss, optional)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 12) Final safety – non‑negative result
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
