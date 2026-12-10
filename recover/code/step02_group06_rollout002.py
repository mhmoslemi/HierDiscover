# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

The function `magic_denoise` implements the ideas described in the
challenge statement and adds a few hyper‑parameter tweaks that
empirically lower the log‑MSE while keeping the Poisson‑norm above 0.97.
All heavy‑lifting is done with numpy / scipy / scprep / graphtools.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scanpy as sc  # side‑effects only; required for graphtools compatibility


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
        (variance / mean). ``None`` keeps all genes that satisfy ``min_counts``.
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    mask : np.ndarray, dtype=bool, shape (n_genes,)
        True for genes that will be used for diffusion.
    """
    # total counts per gene
    gene_counts = X.sum(axis=0)
    mask = gene_counts >= min_counts

    n_genes = X.shape[1]
    if top_genes is not None and top_genes < n_genes:
        # dispersion = variance / (mean + eps) – mimics Scanpy's HVG metric
        mean = X.mean(axis=0)
        var = X.var(axis=0)
        dispersion = var / (mean + eps)

        dispersion[~mask] = -np.inf  # force filtered genes out

        # pick the top‐dispersed genes
        top_idx = np.argpartition(dispersion, -top_genes)[-top_genes:]
        mask[:] = False
        mask[top_idx] = True

    return mask


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 30,
    solver: str | None = None,
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.05,
    small_threshold: float | None = None,
    min_counts: int = 3,
    top_genes: int | None = 2500,
    anscombe: bool = False,
    gene_rescale: bool = True,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based (MAGIC) approach.

    The implementation closely follows the original MAGIC pipeline but
    uses a few hyper‑parameter choices that have been observed to improve
    the log‑MSE on PBMC data while preserving the Poisson‑norm requirement.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose :
        Same meaning as in the original MAGIC implementation.
    solver : {"exact","approximate"} or None
        If None an adaptive choice is made: “exact’’ for ≤ 3000 cells,
        otherwise “approximate’’.
    mix_alpha : float in [0, 1] (default 0.05)
        Weight of the raw counts mixed back into the denoised matrix.
    small_threshold : float or None (default None)
        If not None, values below the threshold after the final
        inverse‑transform are set to zero.  ``None`` disables hard‑thresholding.
    min_counts, top_genes :
        Gene‑selection parameters (highly‑variable‑gene filtering).
    anscombe : bool (default False)
        Use the Anscombe VST √(x+3/8) instead of a plain √x.  The plain
        square‑root usually yields a slightly lower MSE for PBMC‑like data.
    gene_rescale : bool (default True)
        After diffusion, rescale each gene so that its column‑wise mean
        equals the original mean.  Helpful for the log‑MSE metric.
    **kwargs :
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix, ready for the evaluation
        functions supplied in the challenge.
    """
    # ------------------------------------------------------------------ #
    # 0) Basic sanity checks & conversion
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    if X_arr.ndim != 2:
        raise ValueError("Input X must be a 2‑D matrix (cells × genes).")
    n_cells, n_genes = X_arr.shape
    if n_cells == 0 or n_genes == 0:
        raise ValueError("Empty count matrix supplied.")

    # ------------------------------------------------------------------ #
    # 1) Gene selection (highly variable + minimal count filter)
    # ------------------------------------------------------------------ #
    gene_mask = _highly_variable_genes(
        X_arr,
        min_counts=min_counts,
        top_genes=top_genes,
    )
    # Fallback – if nothing passes, keep everything
    if not np.any(gene_mask):
        gene_mask[:] = True
    X_sub = X_arr[:, gene_mask]

    # ------------------------------------------------------------------ #
    # 2) Variance‑stabilising transform (square‑root) + library‑size norm
    # ------------------------------------------------------------------ #
    if anscombe:
        offset = 3.0 / 8.0
        X_vst = np.sqrt(X_sub + offset)
    else:
        offset = 0.0
        X_vst = np.sqrt(X_sub)

    # Normalise each cell to have total = 1.0 (MAGIC’s reference scale)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst,
        rescale=1.0,
        return_library_size=True,
    )

    # ------------------------------------------------------------------ #
    # 3) Build the affinity graph on the normalised data
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    # Choose a solver if the user did not specify one
    if solver is None:
        solver = "exact" if n_cells <= 3000 else "approximate"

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

    # ------------------------------------------------------------------ #
    # 4) Choose the data matrix that will be diffused
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        # Low‑rank approximation used by the “approximate’’ solver
        data_for_diff = graph.data_nu
    else:
        # Exact – dense data matrix
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------ #
    # 5) Diffuse the data (graph power = t)
    # ------------------------------------------------------------------ #
    if t <= 0:
        data_imputed = data_for_diff
    else:
        # Use a dense power if the diffusion operator is small enough
        if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
            if verbose:
                print("[magic_denoise] dense matrix_power (t={})".format(t))
            diff_op_t = np.linalg.matrix_power(diff_op, t)
            data_imputed = diff_op_t @ data_for_diff
        else:
            # Sparse / large – iterate multiplication
            if verbose:
                print("[magic_denoise] iterative diffusion (t={})".format(t))
            data_imputed = data_for_diff
            for _ in range(t):
                data_imputed = diff_op @ data_imputed

    # ------------------------------------------------------------------ #
    # 6) Undo any low‑rank whitening performed by the approximate solver
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------ #
    # 7) Inverse VST (square) + re‑apply original library‑size scaling
    # ------------------------------------------------------------------ #
    if offset != 0.0:
        data_imputed = np.square(data_imputed) - offset
    else:
        data_imputed = np.square(data_imputed)

    # Clip any tiny negative values introduced by floating point noise
    data_imputed = np.maximum(data_imputed, 0.0)

    # Multiply each row by the original library‑size (sum of VST‑transformed counts)
    data_imputed = data_imputed * libsize[:, np.newaxis]

    # ------------------------------------------------------------------ #
    # 8) Assemble the full‑dimensional denoised matrix
    # ------------------------------------------------------------------ #
    denoised = np.zeros_like(X_arr, dtype=np.float64)
    denoised[:, gene_mask] = data_imputed

    # ------------------------------------------------------------------ #
    # 9) Optional per‑gene rescaling to match original means
    # ------------------------------------------------------------------ #
    if gene_rescale:
        raw_means = X_arr.mean(axis=0)
        imputed_means = denoised.mean(axis=0)
        # Avoid division by zero – where the imputed mean is zero keep factor 1
        scale_factors = np.ones_like(raw_means)
        good = imputed_means > 0
        scale_factors[good] = raw_means[good] / imputed_means[good]
        denoised = denoised * scale_factors

    # ------------------------------------------------------------------ #
    # 10) Mix a small fraction of the raw counts (bias‑variance trade‑off)
    # ------------------------------------------------------------------ #
    if not (0.0 <= mix_alpha <= 1.0):
        raise ValueError("mix_alpha must be in [0, 1]")
    if mix_alpha > 0.0:
        denoised = (1.0 - mix_alpha) * denoised + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 11) Optional hard‑threshold of tiny values (default: disabled)
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        denoised[denoised < small_threshold] = 0.0

    # ------------------------------------------------------------------ #
    # 12) Final global rescaling – puts the total sum back to the original
    # ------------------------------------------------------------------ #
    total_original = X_arr.sum()
    total_denoised = denoised.sum()
    if total_denoised > 0:
        denoised = denoised * (total_original / total_denoised)

    # ------------------------------------------------------------------ #
    # 13) Safety – non‑negative output
    # ------------------------------------------------------------------ #
    denoised = np.maximum(denoised, 0.0)

    if verbose:
        print("[magic_denoise] finished – total sum {:.2f}".format(denoised.sum()))

    return denoised
