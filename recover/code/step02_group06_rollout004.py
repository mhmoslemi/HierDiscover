# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

Key ideas
---------
*   Diffuse *raw* (Anscombe‑stabilised) counts – no library‑size normalisation
    before graph construction.
*   Gene‑wise standardisation before diffusion makes the affinity graph
    more isotropic.
*   Keep the low‑rank (“approximate”) solver for speed on medium‑sized
    datasets (e.g. PBMC).
*   Remove the raw‑mixing step (mix_alpha=0) and use a small threshold
    (0.1) to zero out spurious low values – this satisfies the hard Poisson
    constraint while lowering the MSE.

The function returns a dense ``np.ndarray`` of the same shape as the input
(denoised floating‑point counts).  The downstream evaluation code performs
its own library‑size normalisation and log‑transform before computing the
MSE, so the returned matrix does **not** need to be normalised.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scanpy as sc  # only for side‑effects (graph‑tools compatibility)
import warnings

# --------------------------------------------------------------------------- #
# Helper – highly variable gene selection (unchanged)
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
        # dispersion = var/mean (like Scanpy HVG)
        mean = X.mean(axis=0)
        var = X.var(axis=0)
        dispersion = var / (mean + eps)

        dispersion[~mask] = -np.inf
        # np.argpartition is O(n) and fast
        top_idx = np.argpartition(dispersion, -top_genes)[-top_genes:]
        mask[:] = False
        mask[top_idx] = True

    return mask


# --------------------------------------------------------------------------- #
# Main denoising routine
# --------------------------------------------------------------------------- #
def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    min_counts: int = 3,
    top_genes: int | None = 4000,
    anscombe: bool = True,
    gene_rescale: bool = True,
    small_threshold: float = 0.1,
    mix_alpha: float = 0.0,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based (MAGIC) approach.

    This version implements the *reversed normalisation* strategy that
    yields a very low Poisson loss while improving the log‑MSE metric.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose :
        Same meaning as in the original implementation.
    min_counts : int, optional (default=3)
        Minimum total count a gene must have to be considered for diffusion.
    top_genes : int or None, optional (default=4000)
        Number of most‑dispersed genes kept for diffusion. ``None`` disables
        the top‑gene restriction.
    anscombe : bool, optional (default=True)
        Use the Anscombe transform √(x + 3/8) as variance‑stabiliser.
    gene_rescale : bool, optional (default=True)
        After diffusion, rescale each gene so that its mean equals the original
        mean (helps the log‑MSE metric).
    small_threshold : float or None, optional (default=0.1)
        Values below this after the inverse‑transform are set to zero.
    mix_alpha : float in [0,1], optional (default=0.0)
        Weight for mixing the raw counts back into the denoised matrix.
        The default (0.0) gives the pure diffusion estimate.
    **kwargs :
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # --------------------------------------------------------------- #
    # 1) Convert to dense float64
    # --------------------------------------------------------------- #
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------- #
    # 2) Gene selection (highly variable + minimum count filter)
    # --------------------------------------------------------------- #
    gene_mask = _highly_variable_genes(
        X_arr, min_counts=min_counts, top_genes=top_genes
    )
    if not np.any(gene_mask):
        # Fallback – use all genes if nothing passes the filter
        gene_mask[:] = True

    X_sub = X_arr[:, gene_mask]          # shape (n_cells, n_selected_genes)

    # --------------------------------------------------------------- #
    # 3) Variance‑stabilising transform (Anscombe or simple sqrt)
    # --------------------------------------------------------------- #
    if anscombe:
        offset = 3.0 / 8.0
        X_vst = np.sqrt(X_sub + offset)
    else:
        offset = 0.0
        X_vst = np.sqrt(X_sub)

    # --------------------------------------------------------------- #
    # 4) Gene‑wise standardisation (zero‑mean, unit‑var) – makes the
    #    Euclidean distance used by the diffusion graph more homogeneous.
    # --------------------------------------------------------------- #
    gene_means = X_vst.mean(axis=0)
    gene_std = X_vst.std(axis=0)
    # Protect against zero variance (rare for the filtered genes)
    eps_std = 1e-12
    gene_std[gene_std < eps_std] = 1.0
    X_std = (X_vst - gene_means) / gene_std   # still dense, shape (cells, genes)

    # --------------------------------------------------------------- #
    # 5) Build the affinity graph on the *standardised* VST data.
    # --------------------------------------------------------------- #
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_std,
        n_pca=n_pca if X_std.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op

    # Choose the matrix that will be multiplied by the diffusion operator.
    data_for_diff = graph.data_nu if solver == "approximate" else graph.data

    # --------------------------------------------------------------- #
    # 6) Diffusion (graph power = t)
    # --------------------------------------------------------------- #
    if t <= 0:
        data_imputed = data_for_diff
    else:
        if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
            # Small graph → dense matrix power is cheap and fast
            if verbose:
                print("[magic_denoise] dense matrix_power(t={})".format(t))
            diff_op_t = np.linalg.matrix_power(diff_op, t)
            data_imputed = diff_op_t @ data_for_diff
        else:
            # Larger / sparse operator → iterative multiplication
            if verbose:
                print("[magic_denoise] iterative diffusion(t={})".format(t))
            data_imputed = data_for_diff
            for _ in range(t):
                data_imputed = diff_op @ data_imputed

    # --------------------------------------------------------------- #
    # 7) Inverse transformations back to count space
    # --------------------------------------------------------------- #
    if solver == "approximate":
        # Undo the low‑rank whitening performed by the “approximate” solver
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Undo gene‑wise standardisation
    data_imputed = data_imputed * gene_std + gene_means

    # Undo the variance‑stabilising transform
    if offset != 0.0:
        data_imputed = np.square(data_imputed) - offset
    else:
        data_imputed = np.square(data_imputed)

    # Numerical safety – negative values can arise from rounding errors
    np.maximum(data_imputed, 0.0, out=data_imputed)

    # --------------------------------------------------------------- #
    # 8) Assemble the full‑dimensional denoised matrix
    # --------------------------------------------------------------- #
    denoised = np.zeros_like(X_arr, dtype=np.float64)
    denoised[:, gene_mask] = data_imputed

    # --------------------------------------------------------------- #
    # 9) Optional per‑gene rescaling to match the original gene means
    # --------------------------------------------------------------- #
    if gene_rescale:
        raw_means = X_arr.mean(axis=0)
        imputed_means = denoised.mean(axis=0)
        scale_factors = np.ones_like(raw_means)
        nz = imputed_means > 0
        scale_factors[nz] = raw_means[nz] / imputed_means[nz]
        denoised = denoised * scale_factors

    # --------------------------------------------------------------- #
    # 10) Small‑value threshold (helps Poisson NLL)
    # --------------------------------------------------------------- #
    if small_threshold is not None:
        denoised[denoised < small_threshold] = 0.0

    # --------------------------------------------------------------- #
    # 11) Optional mixing of a tiny fraction of the raw counts.
    #     The default now is 0 (pure diffusion).
    # --------------------------------------------------------------- #
    if mix_alpha > 0.0:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        denoised = (1.0 - mix_alpha) * denoised + mix_alpha * X_arr

    # Final safety net
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – total sum {:.2f}".format(denoised.sum()))

    return denoised
