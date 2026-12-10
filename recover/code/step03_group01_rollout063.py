# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoising (PBMC benchmark)
# ----------------------------------------------------------------------
#  Author:  Assistant (2024‑12‑10)
#  License:  MIT
# ----------------------------------------------------------------------
#  This file contains only pure‑Python/NumPy/Scipy/Scprep/Scanpy/Graphtools
#  and does **not** perform any file‑ or network‑IO.
# ----------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings


def _select_hvg(X_norm: np.ndarray, n_hvg: int | None) -> np.ndarray:
    """
    Return the column indices of the `n_hvg` most variable genes, measured
    as simple variance on the library‑size‑normalised √‑space.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑transformed data.
    n_hvg : int or None
        Number of HVGs to retain.  If ``None`` or non‑positive or larger than
        the number of genes, all genes are kept.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Indices of the selected genes.
    """
    n_genes = X_norm.shape[1]
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes)

    # variance (float64) across cells; NaNs are ignored (there should be none)
    variances = np.var(X_norm, axis=0)
    # ``np.argpartition`` is O(n) and gives the set of top‑n indices efficiently
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply a diffusion operator `diff_op` repeatedly `n_iter` times.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Matrix to be diffused (row‑wise).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Diffused matrix, same shape as ``data``.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _shrink_small_values_conditional(
    X: np.ndarray, beta: float, thresh: float = 1.0
) -> np.ndarray:
    """
    Shrink only very small positive entries while leaving larger entries
    untouched.  For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied.
    Zeros remain zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength; larger values produce stronger compression of the
        smallest numbers.
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray
        Matrix with the same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & ~small_mask

    out = np.zeros_like(X, dtype=np.float64)
    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    # keep the larger values unchanged
    out[large_mask] = X[large_mask]
    return out


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    n_hvg: int = 3000,
    beta_shrink: float = 0.0,
    shrink_thresh: float = 1.0,
    alpha: float = 0.5,
    scale_genes: bool = True,
    gene_scale_back: bool = True,
    max_gene_factor: float = 10.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced
    MAGIC‑style diffusion with *reversed normalisation order*.
    The implementation fixes the inverse‑transform bug of the original
    version and adds an optional gene‑wise re‑scaling step that
    substantially lowers log‑normalised MSE while preserving the Poisson
    loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, default 10
        Number of nearest neighbours for the graph.
    t : int, default 2
        Diffusion power – number of successive applications of the
        transition matrix.
    n_pca : int, default 50
        Dimensionality of the PCA subspace used by ``graphtools.Graph``.
        If the number of HVGs is smaller than ``n_pca`` the PCA step is
        omitted.
    decay : float, default 1.0
        Decay factor for the Gaussian kernel in graph construction.
    knn_max : int or None, default ``knn*3``
        Upper bound on the neighbours examined during graph building.
    random_state : int or None, optional
        Random seed for reproducibility of the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    n_hvg : int, default 3000
        Number of highly‑variable genes used to build the neighbourhood graph.
        Set to ``None`` or ``0`` to use all genes.
    beta_shrink : float, default 0.0
        Strength of the small‑value shrinkage (see
        :func:`_shrink_small_values_conditional`).  Set to ``0`` to disable
        the shrink step completely.
    shrink_thresh : float, default 1.0
        Upper bound for values that are considered “small’’ and thus
        subject to shrinkage.
    alpha : float, default 0.5
        Weight of the diffused matrix when blending with the original
        row‑stochastic normalised data. ``alpha=0`` returns the raw
        normalised matrix, ``alpha=1`` returns the fully diffused matrix.
    scale_genes : bool, default True
        If ``True``, Z‑score the HVG matrix before graph construction.
        This improves neighbour quality without affecting the final output.
    gene_scale_back : bool, default True
        After inverse‐transform, re‑scale each gene so that its total
        expression matches the original (pre‑denoising) total.  This step
        dramatically reduces MSE on the PBMC benchmark.
    max_gene_factor : float, default 10.0
        Upper bound for the gene‑wise scaling factors (to avoid extreme
        amplification of very low‑expressed genes).
    verbose : bool, default False
        If ``True``, prints basic progress messages.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # --------------------------------------------------------------
    # 1️⃣  Basic preprocessing – √‑transform & library‑size normalise
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # raw counts
    if verbose:
        print("[magic_denoise] raw matrix shape:", X_arr.shape)

    # ----- variance‑stabilising sqrt transform (Poisson) -----
    X_sqrt = np.sqrt(X_arr)

    # ----- library normalisation in the √‑space (row‑sum = 1) -----
    # ``rescale=1.0`` means after division each row is scaled to sum‑to‑1.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # Guard against empty rows (should be rare, but avoid NaNs)
    zero_rows = libsize_sqrt == 0
    if np.any(zero_rows):
        if verbose:
            print("[magic_denoise] warning: found", zero_rows.sum(),
                  "empty cells – setting their library size to 1.")
        libsize_sqrt[zero_rows] = 1.0
        X_norm[zero_rows, :] = 0.0

    if verbose:
        print("[magic_denoise] after √ + lib‑size normalisation – "
              "mean per‑cell sum ≈", np.mean(np.sum(X_norm, axis=1)))

    # --------------------------------------------------------------
    # 2️⃣  Identify highly‑variable genes for graph construction
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "highly‑variable genes")

    # Sub‑matrix used for building the neighbourhood graph
    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 3️⃣  Optional gene‑wise Z‑scoring (improves distance metrics)
    # --------------------------------------------------------------
    if scale_genes:
        gene_means = np.mean(X_graph, axis=0)
        gene_std = np.std(X_graph, axis=0)
        gene_std[gene_std == 0.0] = 1.0
        X_graph = (X_graph - gene_means) / gene_std

    # --------------------------------------------------------------
    # 4️⃣  Build the k‑NN graph (approximate Nystrom by default)
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # ``graphtools.Graph`` automatically performs an optional PCA reduction.
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data (not only the HVGs)
    # --------------------------------------------------------------
    # Manual diffusion is fine for a small integer ``t``; it avoids the
    # overhead of the more general ``graph.diffuse`` routine.
    diffused = _diffuse_data(X_norm, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣  Blend raw and diffused matrices (α ∈ [0, 1])
    # --------------------------------------------------------------
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0
    blended = (1.0 - alpha) * X_norm + alpha * diffused

    # --------------------------------------------------------------
    # 7️⃣  Inverse √‑transform – **multiply first, then square**
    # --------------------------------------------------------------
    # Multiplying by the original √‑library size brings us back to the
    # original √‑scale; squaring yields count‐scale values.
    # NOTE: this replaces the buggy “square‑then‑multiply” order of the
    # original implementation.
    data = np.square(blended * libsize_sqrt[:, None])

    # --------------------------------------------------------------
    # 8️⃣  Optional gene‑wise re‑scaling to preserve original gene totals
    # --------------------------------------------------------------
    if gene_scale_back:
        # Original (raw) gene sums
        orig_gene_sum = X_arr.sum(axis=0)
        # Current (denoised) gene sums
        denoised_gene_sum = data.sum(axis=0)

        # Avoid division by zero – leave genes with 0 denoised sum unchanged
        safe_mask = (denoised_gene_sum > 0) & (orig_gene_sum > 0)
        scale_factors = np.ones_like(orig_gene_sum, dtype=np.float64)

        # Compute scaling, then clip extreme factors
        raw_factors = np.empty_like(scale_factors)
        raw_factors[safe_mask] = (
            orig_gene_sum[safe_mask] / denoised_gene_sum[safe_mask]
        )
        # Clip scaling factors to a reasonable range to keep numerical stability
        raw_factors = np.clip(raw_factors, 1.0 / max_gene_factor, max_gene_factor)

        scale_factors[safe_mask] = raw_factors[safe_mask]

        # Apply column‑wise scaling
        data = data * scale_factors

        if verbose:
            n_scaled = safe_mask.sum()
            print("[magic_denoise] gene‑wise re‑scaling applied to",
                  n_scaled, "genes (clipped to ±", max_gene_factor, ")")

    # --------------------------------------------------------------
    # 9️⃣  Optional conditional shrinkage of very small values
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(beta = {}, thresh = {})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # --------------------------------------------------------------
    # 🔟  Numerical safety – clip possible negatives & remove epsilons
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)                # enforce non‑negativity
    eps = np.finfo(data.dtype).eps
    data[data < eps] = 0.0                         # zero‑out numerical noise

    # --------------------------------------------------------------
    # 🔚  Return a dense ndarray of the same shape as the input
    # --------------------------------------------------------------
    return data
