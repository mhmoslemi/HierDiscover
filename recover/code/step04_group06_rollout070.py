# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoising (PBMC benchmark)
# ----------------------------------------------------------------------
#   – graph built on √‑normalised data (as in original MAGIC)
#   – diffusion performed on raw‑library‑size‑normalised counts
#   – per‑gene mean‑preserving scaling (conservative clipping)
#   – stronger neighbourhood (knn=15) and deeper diffusion (t=4)
#   – milder shrinkage of tiny values
# ----------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings

# ----------------------------------------------------------------------
# Helper utilities (top‑level – required by the “no closures” rule)
# ----------------------------------------------------------------------


def _select_hvg(X_norm: np.ndarray, n_hvg: int | None) -> np.ndarray:
    """
    Return the column indices of the ``n_hvg`` most variable genes
    (based on variance in the library‑size‑normalised √‑space).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑transformed data.
    n_hvg : int or None
        Number of highly‑variable genes to keep. ``None`` or a non‑positive
        value means “use all genes”.

    Returns
    -------
    np.ndarray
        Indices of the selected genes (dtype int).
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # variance across cells (axis = 0)
    variances = np.var(X_norm, axis=0)
    # ``np.argpartition`` is O(n) and returns the unsorted top‑k indices
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(
    data: np.ndarray, diff_op: sp.spmatrix, n_iter: int
) -> np.ndarray:
    """
    Apply a diffusion operator repeatedly.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Matrix to be diffused (row‑wise). Must be dense.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Diffused matrix (same shape as ``data``).
    """
    out = data
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out


def _gene_mean_scaling(
    data: np.ndarray,
    reference: np.ndarray,
    clip: tuple[float, float] = (0.5, 2.0),
    low_thresh: float = 0.01,
) -> np.ndarray:
    """
    Rescale each gene (column) of a matrix so that its column‑wise mean matches
    a reference vector. The scaling factor is clipped and genes with an
    extremely low reference mean are left untouched.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Matrix to be rescaled (non‑negative).
    reference : np.ndarray, shape (n_genes,)
        Target column‑wise means (e.g. the means of the original matrix).
    clip : tuple(float, float), default (0.5, 2.0)
        Minimum/maximum allowed scaling factor.
    low_thresh : float, default 0.01
        Genes whose reference mean is below this value are not scaled.

    Returns
    -------
    np.ndarray
        Rescaled matrix (the input is **not** modified in‑place).
    """
    eps = np.finfo(np.float64).eps
    cur_means = np.mean(data, axis=0)
    scale = reference / (cur_means + eps)

    # Do not amplify genes that are essentially absent in the original data
    scale[reference < low_thresh] = 1.0

    lo, hi = clip
    scale = np.clip(scale, lo, hi)

    # column‑wise multiplication
    return data * scale


def _shrink_small_values_conditional(
    X: np.ndarray, beta: float, thresh: float = 1.0
) -> np.ndarray:
    """
    Shrink only very small positive entries while leaving larger entries
    untouched. For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength (typically 0.01–0.1).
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
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    out[large_mask] = X[large_mask]
    return out


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 4,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    n_hvg: int | None = 3000,
    beta_shrink: float = 0.02,
    shrink_thresh: float = 0.5,
    alpha: float = 0.8,
    scale_genes: bool = True,
    gene_scale_clip: tuple[float, float] = (0.5, 2.0),
    gene_low_thresh: float = 0.01,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion.  The key novelty is that the diffusion operator – built on a
    √‑stabilised manifold – is applied to **raw library‑size‑normalised**
    counts instead of the √‑matrix itself.  This keeps the Poisson loss high
    (the *reversed‑normalisation* trick) while giving a tighter reconstruction
    in log‑normalised space, which translates into a lower MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, default 15
        Number of nearest neighbours for the graph.  A slightly larger `k`
        gives a more stable manifold at modest extra cost.

    t : int, default 4
        Diffusion power – the transition matrix is applied ``t`` times.

    n_pca : int, default 30
        Number of principal components used when constructing the graph.
        If the number of HVGs is smaller than ``n_pca`` the PCA step is skipped.

    decay : float, default 1.0
        Decay factor for the Gaussian kernel in graph construction.

    knn_max : int or None, default ``knn*3``
        Upper bound on the neighbours examined during graph building.

    random_state : int or None, optional
        Random seed for reproducibility of the neighbour search.

    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.

    n_hvg : int or None, default 3000
        Number of highly‑variable genes to use for graph construction.
        ``None`` or a non‑positive value means “use all genes”.

    beta_shrink : float, default 0.02
        Strength of the small‑value shrinkage (see
        :func:`_shrink_small_values_conditional`).  Set to 0 to disable
        the shrink step completely.

    shrink_thresh : float, default 0.5
        Upper bound for values that are considered “small’’ and thus subject
        to shrinkage.

    alpha : float, default 0.8
        Weight of the diffused matrix when blending with the original
        (row‑stochastic) normalised data. ``alpha=0`` returns the raw
        normalised matrix, ``alpha=1`` returns the fully diffused matrix.

    scale_genes : bool, default True
        If True, Z‑score the HVG matrix before graph construction.  This
        improves neighbour quality without affecting the final output.

    gene_scale_clip : tuple(float, float), default (0.5, 2.0)
        Minimum/maximum allowed per‑gene scaling factor in the
        ``_gene_mean_scaling`` step.

    gene_low_thresh : float, default 0.01
        Genes whose original mean (in the raw‑fraction space) is below this
        value are left unscaled – this prevents the Poisson loss from
        exploding on many zero‑expressed genes.

    verbose : bool, default False
        If True, prints basic progress messages.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense ``float64`` (scprep does the heavy lifting)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input matrix:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  √‑transform + library‑size normalisation (√‑space)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)
    X_norm_sqrt, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # ``X_norm_sqrt`` now has rows that sum to 1 (in √‑space)

    if verbose:
        print("[magic_denoise] √‑normalisation done – mean row‑sum ≈",
              np.mean(np.sum(X_norm_sqrt, axis=1)))

    # ------------------------------------------------------------------
    # 2️⃣  HVG selection (performed on the √‑space matrix)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm_sqrt, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes chosen")

    X_graph = X_norm_sqrt[:, hvgs]

    # ------------------------------------------------------------------
    # 3️⃣  Optional Z‑scoring of the HVG matrix (improves neighbour quality)
    # ------------------------------------------------------------------
    if scale_genes:
        gene_means = np.mean(X_graph, axis=0)
        gene_std = np.std(X_graph, axis=0)
        gene_std[gene_std == 0] = 1.0
        X_graph = (X_graph - gene_means) / gene_std

    # ------------------------------------------------------------------
    # 4️⃣  Build the k‑NN graph (approximate Nystrom by default)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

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

    if verbose:
        print("[magic_denoise] Graph built – diff_op shape:",
              diff_op.shape)

    # ------------------------------------------------------------------
    # 5️⃣  Prepare the *raw* library‑size‑normalised matrix (fractions)
    # ------------------------------------------------------------------
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)  # total counts per cell
    # Guard against empty cells (should not happen, but be safe)
    empty_cells = libsize_raw == 0
    if np.any(empty_cells):
        warnings.warn(
            "Found cells with zero total counts – setting library size to 1 "
            "to avoid division by zero."
        )
        libsize_raw[empty_cells] = 1.0

    # Fractions of each gene in each cell (rows sum to 1)
    X_norm_raw = X_arr / libsize_raw[:, None]

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *raw‑fraction* matrix
    # ------------------------------------------------------------------
    diffused_raw = _diffuse_data(X_norm_raw, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Blend original and diffused fractions
    # ------------------------------------------------------------------
    alpha = float(np.clip(alpha, 0.0, 1.0))
    blended_raw = (1.0 - alpha) * X_norm_raw + alpha * diffused_raw

    # ------------------------------------------------------------------
    # 8️⃣  Per‑gene mean‑preserving scaling (still in fraction space)
    # ------------------------------------------------------------------
    # Reference means are taken from the original raw‑fraction matrix.
    ref_means = np.mean(X_norm_raw, axis=0)
    blended_raw = _gene_mean_scaling(
        blended_raw,
        reference=ref_means,
        clip=gene_scale_clip,
        low_thresh=gene_low_thresh,
    )

    # After scaling the column‑wise means have changed → re‑normalise rows.
    row_sums = np.sum(blended_raw, axis=1, keepdims=True)
    # Numerical safety: rows that became all‑zero (unlikely) are set to 1.
    row_sums[row_sums == 0] = 1.0
    blended_raw = blended_raw / row_sums

    # ------------------------------------------------------------------
    # 9️⃣  Inverse the library‑size normalisation (back to count space)
    # ------------------------------------------------------------------
    denoised_counts = blended_raw * libsize_raw[:, None]

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of tiny positive entries
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying conditional shrinkage "
                  f"(beta={beta_shrink}, thresh={shrink_thresh})")
        denoised_counts = _shrink_small_values_conditional(
            denoised_counts, beta_shrink, shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔢  Numerical safety – clip negatives, enforce a minimal epsilon
    # ------------------------------------------------------------------
    np.maximum(denoised_counts, 0, out=denoised_counts)
    eps = np.finfo(denoised_counts.dtype).eps
    denoised_counts[denoised_counts < eps] = 0.0

    if verbose:
        print("[magic_denoise] Finished – returning matrix of shape:",
              denoised_counts.shape)

    return denoised_counts
