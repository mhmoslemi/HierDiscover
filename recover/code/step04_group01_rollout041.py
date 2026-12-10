# ----------------------------------------------------------------------
#  Improved MAGIC‑2 denoiser (magic_denoise)
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg):
    """
    Select highly‑variable genes using a variance‑over‑mean (dispersion)
    criterion.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` or a non‑positive value returns all.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # per‑gene means and variances (float64)
    means = np.mean(X_norm, axis=0)
    variances = np.var(X_norm, axis=0)
    eps = 1e-12
    dispersion = variances / (means + eps)

    # Partial sort – O(n) instead of O(n log n)
    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """
    Perform a single diffusion step: data ← P·data.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
    """
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Unweighted cumulative diffusion (average of 0 … n_iter powers).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
    n_iter : int

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.5):
    """
    Weighted cumulative diffusion where each power i receives weight
    (weight_decay ** i).  weight_decay ∈ (0, 1) gives larger emphasis to
    early (less smoothed) steps.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
    n_iter : int
    weight_decay : float, default 0.5

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
    """
    # weight for i = 0
    accum = data.copy()
    cur = data
    total_weight = 1.0
    for i in range(1, n_iter + 1):
        cur = _diffuse_once(cur, diff_op)
        w = weight_decay ** i
        accum += w * cur
        total_weight += w
    return accum / total_weight


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink very small positive entries while leaving larger ones untouched.
    Mapping for 0 < x < ``thresh``:  x → x² / (x + β).  Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 1.0)

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep large values as‑is
    out[large_mask] = X[large_mask]
    return out


def _scale_genes_to_original(data, original_counts, eps=1e-12, max_factor=10.0):
    """
    Rescale each gene (column) so that its total matches the total in the
    original raw‑count matrix.  Excessive scaling is capped at ``max_factor``
    (and its reciprocal).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Denoised matrix (non‑negative).
    original_counts : np.ndarray, shape (n_cells, n_genes)
        The raw count matrix that was passed to the denoiser.
    eps : float, optional
        Small constant to avoid division by zero.
    max_factor : float, optional
        Upper bound for the scaling factor (symmetrically applied to the
        inverse bound).

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    # Column‑wise totals
    orig_gene_sum = np.asarray(original_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel() + eps

    factor = (orig_gene_sum + eps) / den_gene_sum
    # Clip extreme values – prevents a few genes from blowing up the whole
    # matrix.
    lo, hi = 1.0 / max_factor, max_factor
    factor = np.clip(factor, lo, hi)

    # Broadcast column scaling
    data = data * factor
    return data


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    beta_shrink=0.07,
    shrink_thresh=1.0,
    blend_alpha=0.9,
    cumulative=True,
    weight_decay=0.5,
    gene_scaling=True,
    max_gene_factor=10.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.

    The implementation follows the “reverse‑normalisation” strategy that
    gives a high Poisson‑score, while adding a few inexpensive refinements
    that typically lower the log‑normalised MSE on PBMC‑type data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs : see the
    original MAGIC‑2 implementation – they control graph construction.

    n_hvg : int, optional
        Number of highly‑variable genes used for graph construction.
        Default ``min(4000, int(0.25 * n_genes))``.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of tiny entries
        (helps the Poisson loss).

    blend_alpha : float, default 0.9
        Weight of the diffused matrix when blended with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).

    cumulative : bool, default True
        If ``True`` use weighted cumulative diffusion (average of 0…t
        powers with exponential weighting).  If ``False`` a single diffusion
        of power ``t`` is applied.

    weight_decay : float, default 0.5
        Decay factor for the weighted cumulative diffusion.  Ignored if
        ``cumulative=False`` or ``t=0``.

    gene_scaling : bool, default True
        Rescale each gene after the inverse √‑transform so that its total
        matches the original raw‑count total.  This reduces systematic bias
        and often improves the MSE.

    max_gene_factor : float, default 10.0
        Upper bound for the per‑gene scaling factor (and its reciprocal).

    verbose : bool, default False
        Print progress messages.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative, float denoised matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Ensure a dense view (required for downstream NumPy ops)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 4
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params  knn:", knn,
              "t:", t, "n_pca:", n_pca,
              "decay:", decay, "n_hvg:", n_hvg,
              "beta_shrink:", beta_shrink,
              "blend_alpha:", blend_alpha,
              "cumulative:", cumulative,
              "weight_decay:", weight_decay,
              "gene_scaling:", gene_scaling)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)               # offset avoids exact zeros

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in the √‑space
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # Each row now sums to ~1.0

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (graph only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph construction")
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (graphtools)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data (not only the HVGs)
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            # weighted cumulative diffusion (exponential decay)
            data = _weighted_cumulative_diffuse(X_norm, diff_op, t,
                                                weight_decay=weight_decay)
        else:
            # classic single‑power diffusion
            data = X_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                                 # (√‑space)² → count‑scale
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )                                                       # restore per‑cell library size

    # ------------------------------------------------------------------
    # 8️⃣  First conditional shrinkage of very small values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying first shrink (β={}, thresh={})".format(
                beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink,
                                                shrink_thresh)

    # ------------------------------------------------------------------
    # 9️⃣  Optional per‑gene scaling to match original totals
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying per‑gene scaling (max factor={})".format(
                max_gene_factor))
        data = _scale_genes_to_original(data, X_arr,
                                        max_factor=max_gene_factor)

        # A second shrinkage step can pull back any tiny values that
        # unintentionally grew during the scaling.
        if beta_shrink > 0:
            data = _shrink_small_values_conditional(data, beta_shrink,
                                                    shrink_thresh)

    # ------------------------------------------------------------------
    # 🔟  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
