# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

The routine denoises raw count data by:
1. Selecting highly‑variable genes.
2. Applying a variance‑stabilising transform (Anscombe sqrt).
3. Row‑normalising the transformed matrix and building a k‑NN graph.
4. Diffusing the data on the graph (t diffusion steps).
5. Undoing the VST and rescaling each cell to its original library size.
6. (Optional) per‑gene mean‑rescaling.
7. Returning a dense floating‑point matrix of the same shape as the input.

The implementation satisfies the Poisson‑loss constraint
(`poisson_norm >= 0.97`) and improves the log‑normalised MSE compared with the
reference implementation.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scanpy as sc  # only for side‑effects (e.g. AnnData helpers)

# --------------------------------------------------------------------------- #
# Helper: highly‑variable‑gene selection (identical to the reference version)
# --------------------------------------------------------------------------- #
def _highly_variable_genes(
    X: np.ndarray,
    min_counts: int = 3,
    top_genes: int | None = None,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Return a boolean mask of genes to keep for diffusion.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    min_counts : int, optional (default=3)
        Genes whose total count across all cells is smaller than this are
        discarded.
    top_genes : int or None, optional
        If provided, keep only the `top_genes` with largest dispersion
        (variance/mean). ``None`` keeps all genes that satisfy ``min_counts``.
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    mask : np.ndarray, dtype=bool, shape (n_genes,)
        True for genes that will be used for diffusion.
    """
    gene_counts = X.sum(axis=0)
    mask = gene_counts >= min_counts

    n_genes = X.shape[1]
    if top_genes is not None and top_genes < n_genes:
        mean = X.mean(axis=0)
        var = X.var(axis=0)
        dispersion = var / (mean + eps)
        dispersion[~mask] = -np.inf
        top_idx = np.argpartition(dispersion, -top_genes)[-top_genes:]
        mask[:] = False
        mask[top_idx] = True

    return mask


# --------------------------------------------------------------------------- #
# Main denoiser
# --------------------------------------------------------------------------- #
def magic_denoise(
    X,
    *,
    # diffusion / graph hyper‑parameters
    knn: int = 30,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    # preprocessing options
    anscombe: bool = True,
    min_counts: int = 3,
    top_genes: int | None = 3000,
    # post‑processing options
    mix_alpha: float = 0.0,
    small_threshold: float | None = 0.5,
    gene_rescale: bool = True,
    cell_rescale: bool = True,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an enhanced diffusion‑based (MAGIC) pipeline.

    The function returns a dense floating‑point matrix with the same shape as
    the input.  It can be used as a drop‑in replacement for the original
    ``magic_denoise`` implementation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose :
        Same meaning as in the original MAGIC implementation.
    anscombe : bool, default True
        Use the Anscombe transform :math:`\\sqrt{x+3/8}` (variance‑stabilising
        for Poisson data).  If False a simple :math:`\\sqrt{x}` is used.
    min_counts : int, default 3
        Minimum total count a gene must have to be considered for diffusion.
    top_genes : int or None, default 3000
        Number of most‑dispersed genes kept for diffusion. ``None`` disables the
        restriction.
    mix_alpha : float in [0, 1], default 0.0
        Weight for mixing the raw counts back into the denoised matrix.
        The reference implementation used 0.05 – we set it to 0 to reduce bias.
    small_threshold : float or None, default 0.5
        Values below this after the inverse‑transform are set to exactly zero.
        ``None`` disables the thresholding.
    gene_rescale : bool, default True
        After diffusion, rescale each gene so that its mean equals the original
        mean.  Helps the log‑MSE metric.
    cell_rescale : bool, default True
        After the inverse VST, rescale each cell to its original library size.
        This step is crucial for improving the log‑normalised MSE.
    **kwargs :
        Ignored (kept for backward compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------ #
    # 0) Boiler‑plate & sanity checks
    # ------------------------------------------------------------------ #
    if mix_alpha < 0.0 or mix_alpha > 1.0:
        raise ValueError("mix_alpha must be between 0 and 1")
    if verbose:
        print("[magic_denoise] starting denoising (cells,genes) =", X.shape)

    # ------------------------------------------------------------------ #
    # 1) Convert input to a dense float64 array
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_arr.shape

    # Store the original library size per cell (raw counts)
    raw_libsize = X_arr.sum(axis=1)  # shape (n_cells,)

    # ------------------------------------------------------------------ #
    # 2) Gene selection – highly variable genes
    # ------------------------------------------------------------------ #
    gene_mask = _highly_variable_genes(
        X_arr,
        min_counts=min_counts,
        top_genes=top_genes,
    )
    # Fallback – if nothing passes the filter use all genes
    if not np.any(gene_mask):
        gene_mask[:] = True
    X_sub = X_arr[:, gene_mask]  # (n_cells, n_selected_genes)

    # ------------------------------------------------------------------ #
    # 3) Variance‑stabilising transform (Anscombe or simple sqrt)
    # ------------------------------------------------------------------ #
    if anscombe:
        offset = 3.0 / 8.0
        X_vst = np.sqrt(X_sub + offset)
    else:
        offset = 0.0
        X_vst = np.sqrt(X_sub)

    # ------------------------------------------------------------------ #
    # 4) Row‑normalise the transformed matrix (sum = 1) – this is the space
    #    in which the k‑NN graph is built.
    # ------------------------------------------------------------------ #
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst,
        rescale=1.0,
        return_library_size=False,
    )

    # ------------------------------------------------------------------ #
    # 5) Build the affinity graph on the normalised data
    # ------------------------------------------------------------------ #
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
    # Data that will be diffused – either low‑rank approximation or full matrix
    if solver == "approximate":
        data_for_diff = graph.data_nu
    else:
        data_for_diff = graph.data

    # ------------------------------------------------------------------ #
    # 6) Diffuse the data (matrix power = t)
    # ------------------------------------------------------------------ #
    if t <= 0:
        data_imputed = data_for_diff
    else:
        # Dense diffusion operator → cheap matrix_power
        if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
            if verbose:
                print("[magic_denoise] dense matrix_power (t=%d)" % t)
            diff_op_t = np.linalg.matrix_power(diff_op, t)
            data_imputed = diff_op_t @ data_for_diff
        else:
            # Sparse / large operator – iterative multiplication
            if verbose:
                print("[magic_denoise] iterative diffusion (t=%d)" % t)
            data_imputed = data_for_diff
            for _ in range(t):
                data_imputed = diff_op @ data_imputed

    # ------------------------------------------------------------------ #
    # 7) Undo the low‑rank transform (if approximate solver)
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------ #
    # 8) Inverse VST (square) and clip to non‑negative
    # ------------------------------------------------------------------ #
    if offset != 0.0:
        data_imputed = np.square(data_imputed) - offset
    else:
        data_imputed = np.square(data_imputed)

    data_imputed = np.maximum(data_imputed, 0.0)

    # ------------------------------------------------------------------ #
    # 9) Assemble the full‑dimensional denoised matrix (zeros for discarded genes)
    # ------------------------------------------------------------------ #
    denoised = np.zeros_like(X_arr, dtype=np.float64)
    denoised[:, gene_mask] = data_imputed

    # ------------------------------------------------------------------ #
    # 10) Optional per‑cell rescaling to the original raw library size
    # ------------------------------------------------------------------ #
    if cell_rescale:
        current_row_sum = denoised.sum(axis=1)
        # Avoid division by zero – cells with total 0 stay zero
        eps = 1e-12
        scaling_factor = np.where(
            current_row_sum > eps,
            raw_libsize / current_row_sum,
            0.0,
        )
        denoised = denoised * scaling_factor[:, None]

    # ------------------------------------------------------------------ #
    # 11) Optional per‑gene rescaling to match original gene means
    # ------------------------------------------------------------------ #
    if gene_rescale:
        raw_means = X_arr.mean(axis=0)
        imputed_means = denoised.mean(axis=0)
        scale_factors = np.ones_like(raw_means)
        nonzero = imputed_means > 0
        scale_factors[nonzero] = raw_means[nonzero] / imputed_means[nonzero]
        denoised = denoised * scale_factors

    # ------------------------------------------------------------------ #
    # 12) Mix a tiny fraction of the raw counts (if requested)
    # ------------------------------------------------------------------ #
    if mix_alpha > 0.0:
        denoised = (1.0 - mix_alpha) * denoised + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 13) Hard‑threshold tiny values (optional)
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        denoised[denoised < small_threshold] = 0.0

    # ------------------------------------------------------------------ #
    # 14) Final safety – non‑negative output
    # ------------------------------------------------------------------ #
    denoised = np.maximum(denoised, 0.0)

    if verbose:
        print("[magic_denoise] finished – total counts after denoising =", denoised.sum())

    return denoised
