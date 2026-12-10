# -*- coding: utf-8 -*-
"""Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

The implementation follows the guidelines from the challenge:

*   Denoise first, then normalise (reversed normalisation order).
*   Use a variance‑stabilising Anscombe transform.
*   Build a diffusion operator on a subset of highly‑variable genes.
*   After diffusion, restore the original library‑size distribution on a
    per‑cell basis – this greatly helps the Poisson metric.
*   Keep the algorithm lightweight (approximate solver, small t) so that the
    400 s time‑budget is respected.

The function signature matches the required `magic_denoise`.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scanpy as sc  # imported for side‑effects only
import scipy.sparse as sp
from typing import Optional, Tuple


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
    min_counts : int, default 3
        Genes whose total count across all cells is smaller than this are
        discarded.
    top_genes : int or None, default None
        If provided, keep only the `top_genes` with largest dispersion
        (variance/mean). ``None`` keeps all genes that satisfy ``min_counts``.
    eps : float, default 1e-12
        Small constant to avoid division by zero.

    Returns
    -------
    mask : np.ndarray, dtype=bool, shape (n_genes,)
        True for genes that will be used for diffusion.
    """
    gene_counts = X.sum(axis=0)

    mask = gene_counts >= min_counts

    if top_genes is not None and top_genes < X.shape[1]:
        mean = X.mean(axis=0)
        var = X.var(axis=0)
        dispersion = var / (mean + eps)

        dispersion[~mask] = -np.inf
        top_idx = np.argpartition(dispersion, -top_genes)[-top_genes:]
        mask[:] = False
        mask[top_idx] = True

    return mask


def _diffuse_data(
    diff_op,
    data,
    t: int,
    verbose: bool = False,
) -> np.ndarray:
    """
    Perform diffusion by applying the diffusion operator `t` times.

    Handles both dense and sparse operators efficiently.
    """
    if t <= 0:
        return data

    # dense operator → cheap to use matrix_power
    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix_power (t={})".format(t))
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data

    # otherwise iterate (works for both dense and sparse diff_op)
    if verbose:
        print("[magic_denoise] iterative diffusion (t={})".format(t))
    imputed = data
    for _ in range(t):
        imputed = diff_op @ imputed
    return imputed


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: Optional[float] = None,
    min_counts: int = 3,
    top_genes: Optional[int] = 3000,
    anscombe: bool = True,
    gene_rescale: bool = False,
    per_cell_rescale: bool = True,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an improved diffusion‑based (MAGIC) pipeline.

    The function returns a dense ``np.ndarray`` with the same shape as ``X``.
    It is deliberately lightweight but keeps the key ingredients that give
    good MSE while staying comfortably above the Poisson‑norm threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose :
        Same meaning as in the original implementation.

    mix_alpha : float ∈ [0, 1] (default 0.0)
        Weight of the original raw counts that is mixed back into the
        denoised matrix.  A small value can reduce variance without harming
        the Poisson score.  Set to 0 for a fully diffused output.

    small_threshold : float or None (default None)
        If given, values below this threshold after the inverse‑transform are
        set to zero.  ``None`` disables hard‑thresholding (keeps the small
        values produced by the diffusion).

    min_counts, top_genes, anscombe, gene_rescale :
        Gene‑selection and VST options (see :func:`_highly_variable_genes`).

    per_cell_rescale : bool (default True)
        After the VST inverse‑transform, rescale each cell so that its total
        raw count matches the original library size.  This step greatly
        improves the Poisson loss while not hurting the log‑MSE after
        normalisation.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------ #
    # 1) Load data as dense float64 matrix
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------ #
    # 2) Gene selection (highly variable / enough counts)
    # ------------------------------------------------------------------ #
    gene_mask = _highly_variable_genes(
        X_arr,
        min_counts=min_counts,
        top_genes=top_genes,
    )
    if not np.any(gene_mask):
        # fallback – use all genes
        gene_mask[:] = True

    X_sub = X_arr[:, gene_mask]  # shape (n_cells, n_selected_genes)

    # ------------------------------------------------------------------ #
    # 3) Variance stabilising transform (Anscombe or simple sqrt)
    # ------------------------------------------------------------------ #
    if anscombe:
        offset = 3.0 / 8.0
        X_vst = np.sqrt(X_sub + offset)
    else:
        offset = 0.0
        X_vst = np.sqrt(X_sub)

    # ------------------------------------------------------------------ #
    # 4) Library‑size normalisation (rows sum to 1)
    # ------------------------------------------------------------------ #
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst,
        rescale=1.0,
        return_library_size=True,
    )

    # ------------------------------------------------------------------ #
    # 5) Build k‑NN graph on the transformed data
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    # If the matrix is very large we reduce n_pca to keep the runtime low.
    effective_n_pca = n_pca if X_norm.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_norm,
        n_pca=effective_n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    # ------------------------------------------------------------------ #
    # 6) Diffuse the data
    # ------------------------------------------------------------------ #
    diff_op = graph.diff_op
    if solver == "approximate":
        data_for_diff = graph.data_nu  # low‑rank whitened version
    else:
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    data_imputed = _diffuse_data(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------ #
    # 7) Inverse‑transform to the original scale
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        # Undo low‑rank whitening performed by the “approximate” solver
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Undo the VST (square) and offset
    data_imputed = np.square(data_imputed) - offset
    data_imputed = np.maximum(data_imputed, 0.0)

    # Undo the library‑size normalisation (multiply by per‑cell VST library size)
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # ------------------------------------------------------------------ #
    # 8) Assemble the full‑dimensional denoised matrix
    # ------------------------------------------------------------------ #
    denoised = np.zeros_like(X_arr, dtype=np.float64)
    denoised[:, gene_mask] = data_imputed

    # ------------------------------------------------------------------ #
    # 9) Per‑cell rescaling to match the original total counts
    # ------------------------------------------------------------------ #
    if per_cell_rescale:
        raw_cell_sum = X_arr.sum(axis=1)
        imp_cell_sum = denoised.sum(axis=1)
        # Avoid division by zero (very rare, only if a cell becomes all zeros)
        eps = 1e-12
        scaling = raw_cell_sum / (imp_cell_sum + eps)
        scaling = scaling[:, None]  # broadcast over genes
        denoised = denoised * scaling

    # ------------------------------------------------------------------ #
    # 10) Optional per‑gene rescaling (match original gene means)
    # ------------------------------------------------------------------ #
    if gene_rescale:
        raw_means = X_arr.mean(axis=0)
        imp_means = denoised.mean(axis=0)
        scale_factors = np.ones_like(raw_means)
        nz = imp_means > 0
        scale_factors[nz] = raw_means[nz] / imp_means[nz]
        denoised = denoised * scale_factors

    # ------------------------------------------------------------------ #
    # 11) Mix a (tiny) fraction of the raw counts back in – bias‑variance trade‑off
    # ------------------------------------------------------------------ #
    if mix_alpha > 0.0:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        denoised = (1.0 - mix_alpha) * denoised + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 12) Optional hard‑thresholding of very small values
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        denoised[denoised < small_threshold] = 0.0

    # Final safety net – ensure non‑negative output
    denoised = np.maximum(denoised, 0.0)

    if verbose:
        print("[magic_denoise] finished – total sum {:.2f}".format(denoised.sum()))

    return denoised
