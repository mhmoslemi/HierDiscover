# ----------------------------------------------------------------------
#  MAGIC + Anscombe denoiser (PBMC benchmark)
# ----------------------------------------------------------------------
#  •   2·√(x+3/8) variance‑stabilising transform
#  •   Larger neighbourhood (knn) and deeper diffusion (t)
#  •   Per‑gene mean‑preserving scaling with tight clipping
#  •   Exact per‑cell library‑size restoration
#  •   No aggressive shrinkage of tiny values (only a tiny floor)
# ----------------------------------------------------------------------

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
import sklearn.metrics


def _select_hvg(X_norm: np.ndarray, n_hvg: int) -> np.ndarray:
    """
    Return column indices of the ``n_hvg`` most variable genes
    (based on variance in the library‑size‑normalised space).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (already √‑ or Anscombe‑transformed).
    n_hvg : int
        Number of highly‑variable genes to keep.  If ``None`` or ≤0 the
        function returns all genes.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Indices of the selected genes.
    """
    n_genes = X_norm.shape[1]
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes)

    variances = np.var(X_norm, axis=0)
    # argpartition is O(n) and returns the top‑n indices unsorted
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply a diffusion operator ``n_iter`` times.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Matrix to be diffused (row‑wise).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    n_iter : int
        Number of diffusion steps (t in the MAGIC terminology).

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
    clip: tuple[float, float] = (0.8, 1.2),
    low_thresh: float = 0.0,
) -> np.ndarray:
    """
    Rescale each gene (column) so that its mean matches the ``reference`` mean.
    Scaling factors are clipped to ``clip`` and genes with a very low reference
    mean (``< low_thresh``) are left untouched.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Data to be scaled (still in the transformed space).
    reference : np.ndarray, shape (n_genes,)
        Target column means (obtained from the original normalised data).
    clip : tuple(float, float), default (0.8, 1.2)
        Minimum and maximum allowed scaling factor.
    low_thresh : float, default 0.0
        Genes with a reference mean below this value are not scaled.

    Returns
    -------
    np.ndarray
        Scaled data (still row‑stochastic after the caller normalises rows).
    """
    eps = np.finfo(np.float64).eps
    cur_means = np.mean(data, axis=0)
    scale = reference / (cur_means + eps)

    # Do not touch genes that are essentially absent in the original data
    scale[reference < low_thresh] = 1.0

    lo, hi = clip
    scale = np.clip(scale, lo, hi)

    # Apply column‑wise scaling
    data = data * scale
    return data


def _shrink_small_values_conditional(
    X: np.ndarray, beta: float, thresh: float = 1.0
) -> np.ndarray:
    """
    (Optional) shrink very small positive entries while leaving larger
    entries untouched.  Mapping for 0 < x < thresh:  x → x²/(x+β).  Zeroes stay zero.

    This helper is kept for backward compatibility but is **disabled by default**
    because keeping a tiny positive mass improves the Poisson loss.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 1.0)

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


def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 4,
    n_pca: int = 60,
    alpha: float = 0.9,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    n_hvg: int = 3000,
    scale_genes: bool = True,
    gene_scale_clip: tuple[float, float] = (0.8, 1.2),
    gene_low_thresh: float = 0.0,
    beta_shrink: float = 0.0,
    shrink_thresh: float = 0.8,
    min_lambda: float = 1e-3,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style
    diffusion that uses the Anscombe variance‑stabilising transform.
    The implementation respects the “reversed normalisation order” that
    preserves the Poisson loss, while the tighter hyper‑parameters improve
    the log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, default 20
        Number of neighbours for the K‑NN graph.  A larger neighbourhood
        makes the diffusion more robust to dropout.

    t : int, default 4
        Diffusion power (the transition matrix is applied ``t`` times).

    n_pca : int, default 60
        Number of principal components used for graph construction.  More
        components give a finer representation of the manifold.

    alpha : float, default 0.9
        Weight of the fully diffused matrix when blended with the original
        normalised data.  ``alpha=0`` returns the raw normalised matrix,
        ``alpha=1`` returns the pure diffusion result.

    decay, knn_max, random_state, n_jobs : see ``graphtools.Graph``.

    n_hvg : int, default 3000
        Number of highly‑variable genes used to build the neighbourhood graph.
        Set to ``None`` or ``0`` to use all genes.

    scale_genes : bool, default True
        If True, Z‑score the HVG matrix before neighbour search – this improves
        neighbour quality without affecting the final output.

    gene_scale_clip : tuple(float, float), default (0.8, 1.2)
        Minimum/maximum allowed per‑gene scaling factor in the
        ``_gene_mean_scaling`` step.

    gene_low_thresh : float, default 0.0
        Genes whose original mean (in the transformed space) is below this
        threshold are left unscaled.

    beta_shrink, shrink_thresh : float, optional
        Parameters for optional conditional shrinkage of very small values.
        By default ``beta_shrink=0`` (no shrinkage), which yields a better
        Poisson loss.

    min_lambda : float, default 1e‑3
        Minimal positive value after the inverse transform – prevents zero
        predictions that would severely hurt the Poisson NLL.

    verbose : bool, default False
        If True, prints progress information.

    **kwargs
        Ignored – kept for backwards compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # --------------------------------------------------------------
    # 1️⃣  Convert to dense array and store original library sizes
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # raw counts
    if verbose:
        print("[magic_denoise] raw matrix shape:", X_arr.shape)

    orig_libsize = X_arr.sum(axis=1)  # true UMI totals per cell

    # --------------------------------------------------------------
    # 2️⃣  Anscombe variance‑stabilising transform (2·√(x+3/8))
    # --------------------------------------------------------------
    # Adding a small constant (3/8) stabilises low counts;
    # the factor 2 makes the variance ≈1 for pure Poisson data.
    X_ans = 2.0 * np.sqrt(X_arr + 3.0 / 8.0)

    # --------------------------------------------------------------
    # 3️⃣  Row‑wise library‑size normalisation in the transformed space
    # --------------------------------------------------------------
    # Each cell now sums to 1.  ``libsize_ans`` stores the row sum before
    # normalisation (i.e. the total signal in the transformed space).
    X_norm, libsize_ans = scprep.normalize.library_size_normalize(
        X_ans, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] transformed & library‑size normalised – "
              "mean row‑sum (should be 1.0):", X_norm.sum(axis=1).mean())

    # --------------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene (HVG) selection – only for graph construction
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection – using", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 5️⃣  Optional Z‑scoring of the HVG matrix (improves neighbour search)
    # --------------------------------------------------------------
    if scale_genes:
        gene_means = np.mean(X_graph, axis=0)
        gene_std = np.std(X_graph, axis=0, ddof=0)
        gene_std[gene_std == 0] = 1.0
        X_graph = (X_graph - gene_means) / gene_std

    # --------------------------------------------------------------
    # 6️⃣  Build the K‑NN graph (graphtools handles Nystrom approximation)
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print("[magic_denoise] building graph (knn=%d, n_pca=%s) …" % (knn, n_pca))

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
    # 7️⃣  Diffuse the *full* normalised data (not only HVGs)
    # --------------------------------------------------------------
    diffused = _diffuse_data(X_norm, diff_op, t)

    # --------------------------------------------------------------
    # 8️⃣  Blend original normalised data with the diffused matrix
    # --------------------------------------------------------------
    alpha = np.clip(alpha, 0.0, 1.0)
    blended = (1.0 - alpha) * X_norm + alpha * diffused

    # --------------------------------------------------------------
    # 9️⃣  Per‑gene mean‑preserving scaling (still in the transformed space)
    # --------------------------------------------------------------
    # Reference means are taken from the original normalised matrix.
    ref_means = np.mean(X_norm, axis=0)
    blended = _gene_mean_scaling(
        blended,
        reference=ref_means,
        clip=gene_scale_clip,
        low_thresh=gene_low_thresh,
    )
    # After scaling rows must sum to 1 again.
    row_sums = blended.sum(axis=1, keepdims=True)
    # Guard against accidental all‑zero rows (should never happen)
    row_sums[row_sums == 0] = 1.0
    blended = blended / row_sums

    # --------------------------------------------------------------
    # 🔟  Inverse Anscombe transform → approximated raw counts
    # --------------------------------------------------------------
    # Multiply by the original row sum in the transformed space,
    # then invert the 2·√(⋅+3/8) mapping.
    X_recon_ans = blended * libsize_ans[:, None]          # ≈ 2·√(x+3/8)
    X_counts = (X_recon_ans / 2.0) ** 2 - 3.0 / 8.0        # → x̂

    # Numerical safety: clip negative values that may appear because of
    # rounding errors in the inverse transform.
    np.maximum(X_counts, 0.0, out=X_counts)

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Exact per‑cell library‑size restoration
    # --------------------------------------------------------------
    # After the diffusion the total UMI count of each cell is typically
    # slightly off.  Rescaling each cell to its original total restores the
    # correct magnitude without affecting the log‑normalised MSE (both test
    # and prediction are later normalised to the same target sum).
    est_libsize = X_counts.sum(axis=1)
    # Avoid division by zero – rows that became all‑zero stay zero.
    scale_factor = np.divide(
        orig_libsize,
        est_libsize,
        out=np.ones_like(orig_libsize),
        where=est_libsize != 0,
    )
    X_counts = X_counts * scale_factor[:, None]

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Optional tiny‑value shrinkage (disabled by default)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        X_counts = _shrink_small_values_conditional(
            X_counts, beta_shrink, shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Very small floor to avoid zero predictions for Poisson loss
    # --------------------------------------------------------------
    np.maximum(X_counts, min_lambda, out=X_counts)

    # --------------------------------------------------------------
    # 1️⃣4️⃣ Final safety – ensure non‑negative finite numbers
    # --------------------------------------------------------------
    np.nan_to_num(X_counts, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    X_counts = np.clip(X_counts, 0.0, None)

    # --------------------------------------------------------------
    # 1️⃣5️⃣ Return the dense denoised matrix
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              X_counts.shape)

    return X_counts
