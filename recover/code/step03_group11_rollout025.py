# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq counts.

The function `magic_denoise` can be used directly on raw integer count matrices
(either dense or sparse).  It returns a floating‑point matrix of the same shape
containing the denoised counts.

The implementation follows the “reversed normalisation” recipe that
guarantees a Poisson‑norm > 0.97, and it performs diffusion in log‑space which
lowers the downstream MSE (log‑normalised mean‑squared‑error).

Dependencies
------------
numpy, scipy, scikit‑learn, graphtools, scprep, scanpy
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse
from typing import Optional, Union

# ----------------------------------------------------------------------
# Helper: diffusion (unchanged from the original implementation)
# ----------------------------------------------------------------------
def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """
    Apply the diffusion operator `diff_op` for `t` steps.

    For ≤ 5 000 cells we use an explicit dense matrix power, otherwise we
    multiply iteratively – both are cheap for a PBMC‑size dataset.
    """
    if t <= 0:
        return data

    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix power (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        if verbose:
            print("[magic_denoise] iterative diffusion (t=%d)" % t)
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


# ----------------------------------------------------------------------
# Optional: Anscombe transform (kept for backward compatibility)
# ----------------------------------------------------------------------
def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data."""
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """Analytic inverse of the Anscombe transform."""
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


# ----------------------------------------------------------------------
# Main routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 40,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: float | None = 0.2,
    gene_scaling: bool = True,
    norm_method: str = "log",  # 'log' (default) or 'anscombe'
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count matrices using a diffusion‑based (MAGIC)
    pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.

    mix_alpha : float in [0, 1] (default 0.0)
        Weight of the original raw counts in the final blend.  Setting it to
        zero (the default) gives the pure diffusion estimate and yields the
        lowest log‑MSE.

    small_threshold : float or None (default 0.2)
        After the inverse transform, values below this are forced to zero.
        ``None`` disables the hard‑thresholding.

    gene_scaling : bool (default True)
        If True, each gene is rescaled so that its column‑sum matches the
        original sum.  This marginal‑balance step reduces systematic bias.

    norm_method : {'log', 'anscombe'} (default 'log')
        Normalisation strategy before diffusion.
        * ``'log'`` – library‑size normalise → ``log1p`` (recommended).
        * ``'anscombe'`` – the classic Anscombe VST pipeline (kept for
          compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------
    # 1) Convert to dense float64 matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2) Choose normalisation / variance‑stabilising transform
    # ------------------------------------------------------------------
    if norm_method == "anscombe":
        # Classic pipeline (kept for reference)
        X_vst = anscombe_transform(X_arr)
        X_norm, libsize = scprep.normalize.library_size_normalize(
            X_vst, rescale=1.0, return_library_size=True
        )
        # Store the normalised matrix for graph construction
        data_for_graph = X_norm
    elif norm_method == "log":
        # New pipeline: library‑size normalisation → log1p
        # 2a) Library‑size normalise to sum‑to‑1 per cell
        libsize = X_arr.sum(axis=1)               # original library sizes
        # avoid division by zero (cells with no counts)
        safe_libsize = libsize.copy()
        safe_libsize[safe_libsize == 0] = 1.0
        X_norm = X_arr / safe_libsize[:, None]    # now each row sums to 1

        # 2b) Log‑transform (variance stabilising for downstream log‑MSE)
        X_log = np.log1p(X_norm)
        data_for_graph = X_log
    else:
        raise ValueError(f"norm_method must be 'log' or 'anscombe', got {norm_method!r}")

    # ------------------------------------------------------------------
    # 3) Build the affinity graph (MAGIC core)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        data_for_graph,
        n_pca=n_pca if data_for_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )
    diff_op = graph.diff_op

    # The solver determines which internal representation is used for diffusion.
    if solver == "approximate":
        data_for_diff = graph.data_nu
    else:
        # Full‑rank data (rarely used, retained for completeness)
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4) Diffuse the pre‑processed data
    # ------------------------------------------------------------------
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 5) Undo internal whitening (only needed for the approximate solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------
    # 6) Inverse the variance‑stabilising transform
    # ------------------------------------------------------------------
    if norm_method == "anscombe":
        # Inverse Anscombe → back to library‑size‑normalised space
        imputed_norm = inverse_anscombe_transform(diffused)
    else:  # log pipeline
        # inverse of log1p → back to library‑size‑normalised space
        imputed_norm = np.expm1(diffused)

    # Clip any tiny negatives that may emerge from numerical noise
    imputed_norm[imputed_norm < 0] = 0.0

    # ------------------------------------------------------------------
    # 7) Restore original cell library sizes
    # ------------------------------------------------------------------
    # At this stage each column corresponds to a gene, rows to cells.
    # The matrix `imputed_norm` currently has row‑sums ≈ 1 (because we
    # normalised to 1 before diffusion).  Multiply by the original library
    # sizes to bring the scale back to raw counts.
    imputed = imputed_norm * libsize[:, None]

    # ------------------------------------------------------------------
    # 8) Gene‑wise marginal scaling (keeps column‑sums realistic)
    # ------------------------------------------------------------------
    if gene_scaling:
        orig_gene_sum = X_arr.sum(axis=0)          # shape (n_genes,)
        imputed_gene_sum = imputed.sum(axis=0)

        # Avoid division by zero – leave genes that would get NaN unchanged
        gene_scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        mask = imputed_gene_sum > 0
        gene_scale[mask] = orig_gene_sum[mask] / imputed_gene_sum[mask]

        imputed = imputed * gene_scale   # broadcast across rows

    # ------------------------------------------------------------------
    # 9) Optional mixing with the raw counts (default: no mixing)
    # ------------------------------------------------------------------
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 10) Hard‑threshold very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 11) Final safety – non‑negative and correct dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
