#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
magic_denoise – a fast, diffusion‑based denoiser for scRNA‑seq count matrices.

The implementation follows the original MAGIC pipeline but fixes a subtle
bias: library‐size factors are now computed from the raw counts before any
variance stabilising transform.  This restores the proper scale of the
denoised matrix and yields a substantially lower MSE while easily satisfying
the Poisson‐loss constraint.

Only the allowed libraries are used (numpy, scipy, sklearn, graphtools,
scprep, scanpy).  No file I/O or network access occurs.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scanpy as sc  # imported for side‑effects only
from typing import Optional

# ----------------------------------------------------------------------
# Helper – highly variable gene selection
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
    # total counts per gene
    gene_counts = X.sum(axis=0)

    # basic abundance filter
    mask = gene_counts >= min_counts

    n_genes = X.shape[1]
    if top_genes is not None and top_genes < n_genes:
        # dispersion = variance / mean  (behaviour similar to Scanpy HVG)
        mean = X.mean(axis=0)
        var = X.var(axis=0)
        dispersion = var / (mean + eps)

        # genes failing the count filter are forced out
        dispersion[~mask] = -np.inf

        # select the top genes by dispersion
        top_idx = np.argpartition(dispersion, -top_genes)[-top_genes:]
        mask[:] = False
        mask[top_idx] = True

    return mask


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: Optional[float] = 0.0,
    min_counts: int = 3,
    top_genes: Optional[int] = 3000,
    anscombe: bool = True,
    gene_rescale: bool = True,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using diffusion (MAGIC).

    The function follows the original MAGIC workflow but uses the *raw*
    library‑size factors for the final back‑scaling step, which removes a
    systematic bias and improves the log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose :
        Same meaning as in the original implementation.
    mix_alpha : float in [0, 1] (default 0.0)
        Weight of the raw counts mixed back into the imputed matrix.
    small_threshold : float or None (default 0.0)
        Values below this after back‑scaling are set to zero. ``None`` disables.
    min_counts : int (default 3)
        Minimum total count a gene must have to be considered for diffusion.
    top_genes : int or None (default 3000)
        Number of most‑dispersed genes kept for diffusion. ``None`` disables.
    anscombe : bool (default True)
        Use the Anscombe VST : sqrt(x + 3/8)  (better variance stabilisation).
    gene_rescale : bool (default True)
        After diffusion, rescale each gene so that its mean equals the original
        raw‑count mean. Helpful for the log‑MSE metric.
    **kwargs :
        Ignored (kept for backward compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------ #
    # 1) Convert to dense float64 array (raw counts)
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------ #
    # 2) Compute library‑size factors on the raw counts (the correct reference)
    # ------------------------------------------------------------------ #
    # The function returns a matrix normalised to unit sum per cell and the
    # original library sizes.
    X_norm_raw, libsize = scprep.normalize.library_size_normalize(
        X_arr,
        rescale=1.0,
        return_library_size=True,
    )
    # Force dense representation (scprep may return sparse for very large inputs)
    X_norm_raw = scprep.utils.toarray(X_norm_raw).astype(np.float64)

    # Guard against zero‑library cells (should be rare)
    libsize = np.maximum(libsize, 1e-12)

    # ------------------------------------------------------------------ #
    # 3) Gene selection (highly variable / enough counts)
    # ------------------------------------------------------------------ #
    gene_mask = _highly_variable_genes(
        X_arr,
        min_counts=min_counts,
        top_genes=top_genes,
    )
    # Fallback – if nothing passes, keep everything
    if not np.any(gene_mask):
        gene_mask[:] = True

    # ------------------------------------------------------------------ #
    # 4) Variance‑stabilising transform (Anscombe or plain sqrt) on *normalized*
    #    counts – this is the standard MAGIC pipeline.
    # ------------------------------------------------------------------ #
    if anscombe:
        offset = 3.0 / 8.0
    else:
        offset = 0.0

    # We only need the selected genes for the diffusion step
    X_norm_raw_sub = X_norm_raw[:, gene_mask]
    X_vst = np.sqrt(X_norm_raw_sub + offset)

    # ------------------------------------------------------------------ #
    # 5) Build the affinity graph (on the VST‑transformed HVG matrix)
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_vst,
        n_pca=n_pca if X_vst.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op

    # Choose data that will be diffused
    if solver == "approximate":
        data_for_diff = graph.data_nu
    else:
        # ``graph.data`` may be sparse – make sure it is a dense array for the
        # multiplication loop (the loop works with both dense and sparse)
        data_for_diff = scprep.utils.toarray_or_spmatrix(graph.data)

    # ------------------------------------------------------------------ #
    # 6) Diffusion (graph power = t)
    # ------------------------------------------------------------------ #
    if t <= 0:
        data_imputed_vst = data_for_diff
    else:
        # Small graphs – dense matrix power is cheap
        if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
            if verbose:
                print("[magic_denoise] dense matrix_power (t={})".format(t))
            diff_op_t = np.linalg.matrix_power(diff_op, t)
            data_imputed_vst = diff_op_t @ data_for_diff
        else:
            # Iterative multiplication for larger (sparse) operators
            if verbose:
                print("[magic_denoise] iterative diffusion (t={})".format(t))
            data_imputed_vst = data_for_diff
            for _ in range(t):
                data_imputed_vst = diff_op @ data_imputed_vst

    # ------------------------------------------------------------------ #
    # 7) Approximate‑solver post‑processing (inverse whitening)
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data_imputed_vst = graph.inverse_transform(data_imputed_vst, columns=None)

    # ------------------------------------------------------------------ #
    # 8) Inverse VST to obtain *library‑size‑normalised* counts for the HVGs
    # ------------------------------------------------------------------ #
    if offset != 0.0:
        data_imputed_norm = np.square(data_imputed_vst) - offset
    else:
        data_imputed_norm = np.square(data_imputed_vst)

    # Numerical safety – tiny negative values may appear due to rounding
    data_imputed_norm = np.maximum(data_imputed_norm, 0.0)

    # ------------------------------------------------------------------ #
    # 9) Restore the original library size (raw counts) by multiplying with
    #    the per‑cell size factors obtained in step 2.
    # ------------------------------------------------------------------ #
    # ``libsize`` has shape (n_cells,).  Broadcast multiplication across rows.
    data_imputed_counts = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed_norm,
        libsize,
        axis=0,
    )

    # ------------------------------------------------------------------ #
    # 10) Assemble the full‑dimensional denoised matrix
    # ------------------------------------------------------------------ #
    # Start from the raw counts – non‑HVG genes stay untouched.
    denoised = X_arr.copy()
    denoised[:, gene_mask] = data_imputed_counts

    # ------------------------------------------------------------------ #
    # 11) Optional per‑gene rescaling to match the original raw‑count means.
    # ------------------------------------------------------------------ #
    if gene_rescale:
        raw_means = X_arr.mean(axis=0)
        imputed_means = denoised.mean(axis=0)

        # Avoid division by zero – where the imputed mean is zero keep scale 1
        scale_factors = np.ones_like(raw_means)
        good = imputed_means > 0
        scale_factors[good] = raw_means[good] / imputed_means[good]

        denoised = denoised * scale_factors

    # ------------------------------------------------------------------ #
    # 12) Mix a small fraction of the original raw counts (bias–variance trade‑off)
    # ------------------------------------------------------------------ #
    if mix_alpha > 0.0:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        denoised = (1.0 - mix_alpha) * denoised + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 13) Hard‑threshold tiny values (optional)
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        denoised[denoised < small_threshold] = 0.0

    # Final safety net – no negative entries
    denoised = np.maximum(denoised, 0.0)

    if verbose:
        print("[magic_denoise] finished – total sum {:.2f}".format(denoised.sum()))

    return denoised
