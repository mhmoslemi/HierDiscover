# ----------------------------------------------------------------------
# IMPORTS
# ----------------------------------------------------------------------
from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scanpy as sc  # only for side‑effects (required by scprep)
from typing import Optional, Tuple, Any

# ----------------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------------
def _highly_variable_genes(
    X: np.ndarray,
    min_counts: int = 3,
    top_genes: Optional[int] = None,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Return a boolean mask of genes to keep for diffusion.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    min_counts : int, optional
        Genes whose total count across all cells is smaller than this are
        discarded.
    top_genes : int or None, optional
        If provided, keep only the `top_genes` with largest dispersion
        (variance/mean). ``None`` keeps all genes that satisfy ``min_counts``.
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    mask : np.ndarray of bool, shape (n_genes,)
        True for genes that will be used for diffusion.
    """
    gene_counts = X.sum(axis=0)
    mask = gene_counts >= min_counts

    if top_genes is not None and top_genes < X.shape[1]:
        # dispersion = var/mean (Scanpy‑style HVG metric)
        mean = X.mean(axis=0)
        var = X.var(axis=0)
        dispersion = var / (mean + eps)

        dispersion[~mask] = -np.inf  # discard low‑count genes

        # fast arg‑partition for top‑k
        top_idx = np.argpartition(dispersion, -top_genes)[-top_genes:]
        mask[:] = False
        mask[top_idx] = True

    return mask.astype(bool)


# ----------------------------------------------------------------------
# MAIN DENOISER
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",  # kept for API compatibility only
    decay: float = 1,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: Optional[float] = 0.5,
    min_counts: int = 3,
    top_genes: Optional[int] = 3000,
    anscombe: bool = True,
    gene_rescale: bool = True,
    per_cell_rescale: bool = True,
    **kwargs: Any,
):
    """
    Denoise raw scRNA‑seq counts with an improved MAGIC diffusion.

    The implementation follows the well‑known “reverse‑normalisation”
    order (diffuse raw counts first, normalise only for evaluation) and
    extends the reference version by imputing **all** genes and
    optionally restoring the original per‑cell library sizes.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose :
        Same meaning as in the original implementation.
    mix_alpha : float in [0, 1] (default 0.0)
        Proportion of the original raw matrix that is mixed back into the
        denoised output (bias–variance trade‑off).
    small_threshold : float or None (default 0.5)
        Values below this after the inverse‑transform are set to zero.
        ``None`` disables the hard‑threshold.
    min_counts, top_genes, anscombe, gene_rescale, per_cell_rescale :
        Additional knobs described in the doc‑string.
    **kwargs :
        Accepted for backward compatibility; ignored by the algorithm.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float‑valued denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 1) Convert to dense float64 matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 2) Select HVGs for graph construction (only a speed‑up, not a
    #    restriction on the final output)
    # ------------------------------------------------------------------
    gene_mask = _highly_variable_genes(
        X_arr,
        min_counts=min_counts,
        top_genes=top_genes,
    )
    if not np.any(gene_mask):
        # fallback – never happen in practice
        gene_mask[:] = True

    # ------------------------------------------------------------------
    # 3) Variance‑stabilising transform (Anscombe √(x+3/8) or plain √x)
    # ------------------------------------------------------------------
    offset = 3.0 / 8.0 if anscombe else 0.0
    X_trans = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 4) Library‑size normalise to row‑sum = 1 (needed for diffusion)
    #    Return the per‑cell sums (the “libsize”) for later back‑scaling.
    # ------------------------------------------------------------------
    X_norm_full, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True,
    )

    # Sub‑matrix used only for graph construction (HVGs)
    X_norm_hvg = X_norm_full[:, gene_mask]

    # ------------------------------------------------------------------
    # 5) Build the affinity graph on the HVGs
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm_hvg,
        n_pca=n_pca if X_norm_hvg.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )
    diff_op = graph.diff_op  # shape (n_cells, n_cells)

    # ------------------------------------------------------------------
    # 6) Diffuse the *full* normalised matrix (all genes)
    # ------------------------------------------------------------------
    if t <= 0:
        X_imputed_norm = X_norm_full
    else:
        # Small dense diffusion matrix → cheap dense power; otherwise use
        # the (potentially sparse / LinearOperator) implementation.
        if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
            if verbose:
                print("[magic_denoise] dense matrix_power(t={})".format(t))
            diff_op_t = np.linalg.matrix_power(diff_op, t)
            X_imputed_norm = diff_op_t @ X_norm_full
        else:
            if verbose:
                print("[magic_denoise] iterative diffusion(t={})".format(t))
            X_imputed_norm = X_norm_full
            for _ in range(t):
                X_imputed_norm = diff_op @ X_imputed_norm

    # ------------------------------------------------------------------
    # 7) Inverse VST (square) and remove the Anscombe offset
    # ------------------------------------------------------------------
    X_imputed = np.square(X_imputed_norm) - offset
    X_imputed = np.maximum(X_imputed, 0.0)  # clip tiny negatives

    # ------------------------------------------------------------------
    # 8) OPTIONAL per‑cell library‑size rescaling
    #    (match original total counts instead of the sum of √counts)
    # ------------------------------------------------------------------
    if per_cell_rescale:
        raw_libsize = X_arr.sum(axis=1)          # original totals
        imputed_libsize = X_imputed.sum(axis=1)  # totals after inverse VST
        scale = np.ones_like(raw_libsize)
        nz = imputed_libsize > 0
        scale[nz] = raw_libsize[nz] / imputed_libsize[nz]
        X_imputed = X_imputed * scale[:, None]
    else:
        # fall back to the original “multiply by sqrt‑libsize” behaviour
        X_imputed = X_imputed * libsize[:, None]

    # ------------------------------------------------------------------
    # 9) Per‑gene mean rescaling (helps the log‑MSE metric)
    # ------------------------------------------------------------------
    if gene_rescale:
        raw_means = X_arr.mean(axis=0)
        imputed_means = X_imputed.mean(axis=0)
        # avoid division by zero
        scale_factors = np.ones_like(raw_means)
        nonzero = imputed_means > 0
        scale_factors[nonzero] = raw_means[nonzero] / imputed_means[nonzero]
        X_imputed = X_imputed * scale_factors

    # ------------------------------------------------------------------
    # 10) Small fraction of raw counts back‑mixed (optional)
    # ------------------------------------------------------------------
    if mix_alpha > 0.0:
        if not 0.0 <= mix_alpha <= 1.0:
            raise ValueError("mix_alpha must be between 0 and 1")
        X_imputed = (1.0 - mix_alpha) * X_imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 11) Hard‑threshold tiny values (removes spurious noise)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        X_imputed[X_imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 12) Final safety – non‑negative output
    # ------------------------------------------------------------------
    X_imputed = np.maximum(X_imputed, 0.0)

    if verbose:
        print("[magic_denoise] finished – total sum {:.2f}".format(X_imputed.sum()))

    return X_imputed
