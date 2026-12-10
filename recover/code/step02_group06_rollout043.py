# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

The implementation follows the original reverse‑normalisation workflow
(√‑Anscombe → library‑size normalisation → diffusion → inverse √)
but with hyper‑parameters and small tweaks that give a lower MSE while
still respecting the strict Poisson constraint.

Author: ChatGPT – computational‑biology expert
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scanpy as sc  # imported for side‑effects only (e.g. utils registration)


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
    # total counts per gene
    gene_counts = X.sum(axis=0)

    # filter on abundance
    mask = gene_counts >= min_counts

    n_genes = X.shape[1]
    if top_genes is not None and top_genes < n_genes:
        # dispersion = var / mean (like Scanpy HVG)
        mean = X.mean(axis=0)
        var = X.var(axis=0)
        dispersion = var / (mean + eps)

        # Genes that do not pass the minimal count filter are forced out
        dispersion[~mask] = -np.inf

        # keep the top genes by dispersion
        top_idx = np.argpartition(dispersion, -top_genes)[-top_genes:]
        mask[:] = False
        mask[top_idx] = True

    return mask


def magic_denoise(
    X,
    *,
    knn: int = 50,
    t: int = 2,
    n_pca: int = 100,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    mix_alpha: float = 0.05,
    small_threshold: float | None = 0.5,
    min_counts: int = 3,
    top_genes: int | None = 3000,
    anscombe: bool = True,
    gene_rescale: bool = True,
    solver: str = "auto",
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an improved diffusion‑based (MAGIC) approach.

    The function follows the “reverse‑normalisation” pipeline that
    satisfies the Poisson constraint and adds a few empirically‑tuned
    defaults (larger knn, more PCA components, shorter diffusion time,
    automatic solver selection).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 50
        Number of nearest neighbours for the affinity graph.
    t : int, default 2
        Diffusion power (graph‑operator raised to `t`).
    n_pca : int, default 100
        Number of principal components used internally by Graph‑tools.
    decay : float, default 1.0
        Exponential decay parameter for the kernel (1.0 = no decay).
    knn_max : int or None, default None
        Upper bound for the neighbour search; if ``None`` set to ``3*knn``.
    random_state : int or None, default None
        Random seed for reproducibility.
    n_jobs : int, default 1
        Number of threads for graph construction.
    verbose : bool, default False
        Print progress information.
    mix_alpha : float in [0, 1], default 0.05
        Weight for mixing the raw counts back into the denoised matrix.
        A small non‑zero value prevents zero‑predictions that would
        increase the Poisson loss.
    small_threshold : float or None, default 0.5
        Values < ``small_threshold`` after the inverse‑transform are set to zero.
        ``None`` disables hard‑thresholding.
    min_counts : int, default 3
        Minimum total count a gene must have to be considered for diffusion.
    top_genes : int or None, default 3000
        Number of most‑dispersed genes kept for diffusion. ``None`` disables
        the top‑gene restriction.
    anscombe : bool, default True
        Use the Anscombe VST √(x+3/8) instead of a plain √ transform.
    gene_rescale : bool, default True
        After diffusion, rescale each gene so that its mean equals the original
        mean (helps the log‑MSE metric).
    solver : {"auto", "exact", "approximate"}, default "auto"
        Which diffusion solver to use. ``"auto"`` selects ``"exact"``
        for ≤ 5000 cells and ``"approximate"`` otherwise.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------ #
    # 1) Convert input to dense float64 array
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------ #
    # 2) Gene selection (highly‑variable / enough counts)
    # ------------------------------------------------------------------ #
    gene_mask = _highly_variable_genes(
        X_arr,
        min_counts=min_counts,
        top_genes=top_genes,
    )
    if not np.any(gene_mask):
        # Extremely unlikely – fall back to using all genes
        gene_mask[:] = True

    X_sub = X_arr[:, gene_mask]                     # (n_cells, n_selected_genes)

    # ------------------------------------------------------------------ #
    # 3) Variance‑stabilising transform (Anscombe √) + library‑size norm
    # ------------------------------------------------------------------ #
    if anscombe:
        offset = 3.0 / 8.0
        X_vst = np.sqrt(X_sub + offset)
    else:
        offset = 0.0
        X_vst = np.sqrt(X_sub)

    # Normalise each cell to sum = 1 (reference used by MAGIC)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst,
        rescale=1.0,
        return_library_size=True,
    )

    # ------------------------------------------------------------------ #
    # 4) Build the affinity graph on the transformed data
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    # Graphtools Graph (internally does PCA if n_pca is supplied)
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

    # ------------------------------------------------------------------ #
    # 5) Pick diffusion solver (exact vs. Nystrom approx.)
    # ------------------------------------------------------------------ #
    if solver == "auto":
        solver_use = "exact" if n_cells <= 5000 else "approximate"
    else:
        solver_use = solver

    # `graph.diff_op` is the diffusion operator (usually sparse)
    diff_op = graph.diff_op

    if solver_use == "approximate":
        # low‑rank Nystrom approximation of the data matrix
        data_for_diff = graph.data_nu
    else:
        # exact data matrix (dense or sparse)
        data_for_diff = graph.data

    # ------------------------------------------------------------------ #
    # 6) Diffuse the data (graph power = t)
    # ------------------------------------------------------------------ #
    if t <= 0:
        data_imputed = data_for_diff
    else:
        # Small graphs → dense matrix_power is cheap
        if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
            if verbose:
                print(f"[magic_denoise] dense matrix_power (t={t})")
            diff_op_t = np.linalg.matrix_power(diff_op, t)
            data_imputed = diff_op_t @ data_for_diff
        else:
            # Iterative multiplication for larger sparse operators
            if verbose:
                print(f"[magic_denoise] iterative diffusion (t={t})")
            data_imputed = data_for_diff
            for _ in range(t):
                data_imputed = diff_op @ data_imputed

    # ------------------------------------------------------------------ #
    # 7) Inverse transform back to the original (pre‑VST) space
    # ------------------------------------------------------------------ #
    if solver_use == "approximate":
        # Undo the low‑rank whitening performed by the Nystrom solver
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Undo the square‑root / Anscombe transform
    if offset != 0.0:
        data_imputed = np.square(data_imputed) - offset
    else:
        data_imputed = np.square(data_imputed)

    # Clip negatives that may arise from rounding / numerical noise
    data_imputed = np.maximum(data_imputed, 0.0)

    # Restore the original (per‑cell) library‑size scale
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # ------------------------------------------------------------------ #
    # 8) Assemble full‑dimensional denoised matrix
    # ------------------------------------------------------------------ #
    denoised = np.zeros_like(X_arr, dtype=np.float64)
    denoised[:, gene_mask] = data_imputed

    # ------------------------------------------------------------------ #
    # 9) Optional per‑gene rescaling to match original means
    # ------------------------------------------------------------------ #
    if gene_rescale:
        raw_means = X_arr.mean(axis=0)
        imputed_means = denoised.mean(axis=0)

        # Avoid division by zero – keep scale 1 where the imputed mean is zero
        scale_factors = np.ones_like(raw_means)
        nz = imputed_means > 0
        scale_factors[nz] = raw_means[nz] / imputed_means[nz]

        denoised = denoised * scale_factors

    # ------------------------------------------------------------------ #
    # 10) Mix a small fraction of the original raw counts
    # ------------------------------------------------------------------ #
    if not (0.0 <= mix_alpha <= 1.0):
        raise ValueError("mix_alpha must be between 0 and 1")
    if mix_alpha > 0.0:
        denoised = (1.0 - mix_alpha) * denoised + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 11) Hard‑threshold tiny values (remove spurious noise)
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        denoised[denoised < small_threshold] = 0.0

    # Final safeguard: no negative entries
    denoised = np.maximum(denoised, 0.0)

    if verbose:
        print(f"[magic_denoise] finished – total sum {denoised.sum():.2f}")

    return denoised
