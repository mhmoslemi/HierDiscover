# ----------------------------------------------------------------------
#  Improved MAGIC‑2 denoiser (compatible with the challenge evaluator)
# ----------------------------------------------------------------------
#  Author:  <your‑name>
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import sklearn.metrics


# ----------------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Select the most variable genes from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` or a non‑positive value returns all.

    Returns
    -------
    np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # argpartition gives the n_hvg largest variances (unsorted)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.6):
    """
    Weighted average of diffusion powers:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   @ data

    where w_i = weight_decay**i (geometric weighting, w0 = 1).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Data to be diffused (row‑stochastic already normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float in (0, 1]
        Geometric decay factor; larger values → more weight on high‑order
        powers, smaller → stronger emphasis on the raw data.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
    """
    cur = data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _lowrank_approximation(X, n_components, random_state=None):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using randomized SVD.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (rows sum to 1).
    n_components : int
        Number of singular vectors to retain.  Must be > 0.
    random_state : int or RandomState, optional
        Seed for reproducibility.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Re‑constructed matrix with negative entries set to 0 and rows again
        normalised to sum to 1.
    """
    if n_components is None or n_components <= 0:
        return X

    n_cells, n_genes = X.shape
    n_components = int(min(n_components, n_cells - 1, n_genes - 1))
    if n_components <= 0:
        return X

    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        n_iter=5,
        random_state=random_state,
    )
    transformed = svd.fit_transform(X)
    X_recon = svd.inverse_transform(transformed)

    # Clip negatives (cannot be expression)
    np.maximum(X_recon, 0, out=X_recon)

    # Re‑normalise rows to sum to 1
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _scale_genes_to_original(data, orig_gene_sums, clip_min=0.8, clip_max=1.2):
    """
    Rescale each gene (column) so that its total count matches the original
    column total, clipping the scaling factor to a modest range.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (non‑negative).
    orig_gene_sums : np.ndarray, shape (n_genes,)
        Column sums of the *raw* count matrix.
    clip_min, clip_max : float
        Minimal / maximal allowed scaling factor.

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    cur_gene_sums = data.sum(axis=0)
    scale = np.ones_like(orig_gene_sums, dtype=np.float64)
    nz = cur_gene_sums > 0
    scale[nz] = orig_gene_sums[nz] / cur_gene_sums[nz]
    scale = np.clip(scale, clip_min, clip_max)
    # column‑wise scaling
    return data * scale


def _shrink_small_values_conditional(X, beta, thresh=0.8):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping x → x²/(x+β) is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 0.8)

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

    # keep larger values unchanged
    out[large_mask] = X[large_mask]

    return out


def _inverse_transform(normed_data, libsize_sqrt, offset=0.5):
    """
    Convert a row‑stochastic, √‑transformed matrix back to (approximate)
    raw counts.

    Steps:
        1. Undo library‑size normalisation (multiply by the original √‑library)
        2. Square to return to count space
        3. Subtract the offset that was added before the sqrt transformation
        4. Clip to non‑negative values

    Parameters
    ----------
    normed_data : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic data after diffusion (still in √‑space).
    libsize_sqrt : np.ndarray, shape (n_cells,)
        Original per‑cell sum of √‑counts (the library size in √‑space).
    offset : float, optional (default = 0.5)

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, ≥ 0).
    """
    # 1. restore the √‑counts
    sqrt_counts = normed_data * libsize_sqrt[:, None]

    # 2. square → (x + offset)
    counts_plus_offset = np.square(sqrt_counts)

    # 3. subtract the offset that was added before the sqrt
    counts = counts_plus_offset - offset

    # 4. enforce non‑negativity (tiny negatives can appear because of floating‑point noise)
    np.maximum(counts, 0, out=counts)

    return counts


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
    beta_shrink=0.02,
    shrink_thresh=0.7,
    blend_alpha=0.85,
    cumulative=True,
    weight_decay=0.6,
    lowrank_components=None,
    gene_scaling_clip=(0.8, 1.2),
    per_cell_libsize_rescale=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.
    The implementation follows the *reverse‑normalisation* order that is
    required for the Poisson‑norm constraint, applies a correct inverse
    √‑transform, and includes a few tuned defaults that improve the log‑
    normalised MSE on the PBMC benchmark while still satisfying the Poisson
    hard‑constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of nearest neighbours for the graph.
        Default ``max(10, int(0.02 * n_cells))``.
    t : int, optional
        Highest diffusion power (or number of terms in the weighted sum).
        Default ``6`` (slightly deeper diffusion than the original 5).
    n_pca : int, optional
        Number of PCA dimensions for the graph.
        Default ``min(100, n_genes)``.
    decay : float, optional
        Gaussian kernel decay used by ``graphtools``; default ``0.4``.
    knn_max : int, optional
        Upper bound on neighbours examined during graph building.
        ``None`` → ``knn * 5``.
    random_state : int or None, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int or None, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → use **all** genes (the PCA step reduces dimensionality).
    beta_shrink : float, default 0.02
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.7
        Upper bound for values considered “small” in the shrinkage step.
    blend_alpha : float, default 0.85
        Weight of the diffused matrix when blending with the raw normalised
        matrix (α·diffused + (1‑α)·raw).  ``0 ≤ α ≤ 1``.
    cumulative : bool, default True
        If ``True`` use the weighted‑cumulative diffusion; otherwise a
        single‑power diffusion of exactly ``t`` steps.
    weight_decay : float, default 0.6
        Geometric decay factor for the weighted cumulative diffusion.
    lowrank_components : int or None, optional
        Number of singular vectors kept in the low‑rank post‑processing step.
        ``None`` → ``n_pca // 2``.
    gene_scaling_clip : tuple(float, float), optional
        Minimal / maximal allowed per‑gene scaling factor (see
        ``_scale_genes_to_original``).  Default ``(0.8, 1.2)``.
    per_cell_libsize_rescale : bool, default True
        If True, after the inverse √‑transform each cell is re‑scaled to its
        original library size (sum of raw counts).  This operation does not
        affect the evaluation metrics because both test and denoised matrices
        are subsequently normalised cell‑wise, but it stabilises numerical
        behaviour.
    verbose : bool, default False
        If set, prints progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 – graphtools works with dense or CSR,
    # but subsequent NumPy operations are easier on dense.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)

    n_cells, n_genes = X_arr.shape

    # ------------------------------ hyper‑parameters ------------------------------
    if knn is None:
        knn = max(10, int(0.02 * n_cells))
    if t is None:
        t = 6                     # a tad deeper diffusion
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        # Use all genes – the PCA step (n_pca) will still keep the cost low.
        n_hvg = None
    if n_pca is None:
        n_pca = min(100, n_genes)
    if lowrank_components is None:
        lowrank_components = max(1, n_pca // 2)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t,
              "n_pca:", n_pca,
              "decay:", decay,
              "n_hvg:", "all" if n_hvg is None else n_hvg,
              "blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay,
              "lowrank_components:", lowrank_components,
              "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "gene_scaling_clip:", gene_scaling_clip,
              "per_cell_libsize_rescale:", per_cell_libsize_rescale)

    # ------------------------------------------------------------------
    # 1️⃣ √‑variance‑stabilising transform (offset improves stability on all‑zero genes)
    # ------------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣ Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    # Returns a row‑stochastic matrix (rows sum to ~1) and the per‑cell
    # library size in √‑space that will be used later to invert the
    # transformation.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # Ensure strict row‑stochasticity (some rounding errors may appear)
    row_sums = X_norm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_norm /= row_sums

    # ------------------------------------------------------------------
    # 3️⃣ HVG selection – only used for graph construction
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size,
              "genes used for graph (out of", n_genes, ")")
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣ Build cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op      # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣ Diffuse the *full* normalised data
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            data = _weighted_cumulative_diffuse(
                X_norm, diff_op, t, weight_decay=weight_decay
            )
        else:
            data = X_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣ Low‑rank reconstruction (helps suppress residual noise)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank projection (k = {})".format(
                lowrank_components))
        data = _lowrank_approximation(data,
                                      lowrank_components,
                                      random_state=rnd)

    # ------------------------------------------------------------------
    # 7️⃣ Blend diffused matrix with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣ Inverse √‑transform (correct version)
    # ------------------------------------------------------------------
    data = _inverse_transform(data, libsize_sqrt, offset=offset)

    # ------------------------------------------------------------------
    # 9️⃣ Optional per‑cell library‑size rescaling (does not affect the metrics)
    # ------------------------------------------------------------------
    if per_cell_libsize_rescale:
        orig_libsize = X_arr.sum(axis=1)               # raw counts per cell
        cur_libsize = data.sum(axis=1)
        # avoid division by zero
        scale_factors = np.ones_like(cur_libsize)
        nz = cur_libsize > 0
        scale_factors[nz] = orig_libsize[nz] / cur_libsize[nz]
        data = data * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 🔟 Gene‑wise scaling to match original column totals (tight clipping)
    # ------------------------------------------------------------------
    if gene_scaling_clip is not None:
        if verbose:
            print("[magic_denoise] applying gene‑wise scaling (clip = {})".format(
                gene_scaling_clip))
        orig_gene_sums = X_arr.sum(axis=0)
        data = _scale_genes_to_original(
            data,
            orig_gene_sums,
            clip_min=gene_scaling_clip[0],
            clip_max=gene_scaling_clip[1],
        )

    # ------------------------------------------------------------------
    # 🔠 Conditional shrinkage of very small values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β={}, thresh={})".format(
                beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data,
                                                beta_shrink,
                                                shrink_thresh)

    # ------------------------------------------------------------------
    # 🔢 Numerical safety – enforce non‑negativity (again)
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚 Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
