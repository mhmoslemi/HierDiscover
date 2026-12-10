# ----------------------------------------------------------------------
#  Improved MAGIC‑2 denoiser (self‑contained)
# ----------------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD


# ----------------------------------------------------------------------
#  Helper functions (top‑level)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg):
    """
    Select highly‑variable genes using variance‑to‑mean dispersion
    (variance / (mean + eps)) on a row‑normalised matrix.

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

    # dispersion = var / (mean + eps)
    eps = 1e-12
    gene_means = X_norm.mean(axis=0)
    gene_vars = X_norm.var(axis=0)
    dispersion = gene_vars / (gene_means + eps)

    # keep the top‑n_hvg genes
    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.5):
    """
    Weighted cumulative diffusion:
        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   @ data
    where w_i = weight_decay**i (geometric weighting).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic data (already normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float in (0, 1]
        Geometric decay factor for the weighting.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
    """
    cur = data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)            # sparse * dense → dense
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
        Number of singular vectors to retain.
    random_state : int or RandomState, optional
        Seed for reproducibility.

    Returns
    -------
    X_lowrank : np.ndarray, shape (n_cells, n_genes)
        Re‑constructed matrix (non‑negative, row‑stochastic).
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

    np.maximum(X_recon, 0, out=X_recon)   # clip negatives
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums                    # re‑normalise rows

    return X_recon


def _scale_genes_to_original(data, orig_gene_sums, clip_min=None, clip_max=None):
    """
    Rescale each gene so that its column total matches the original raw
    column total.  Optional clipping prevents pathological amplification.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (already in count space).
    orig_gene_sums : np.ndarray, shape (n_genes,)
        Column sums of the *raw* count matrix.
    clip_min, clip_max : float or None, optional
        Minimum / maximum allowed per‑gene scaling factor.  ``None`` disables
        clipping for that bound.

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    cur_gene_sums = data.sum(axis=0)
    # avoid division by zero – if a gene disappears set scale to 1
    scale = np.ones_like(orig_gene_sums, dtype=np.float64)
    nz = cur_gene_sums > 0
    scale[nz] = orig_gene_sums[nz] / cur_gene_sums[nz]

    if clip_min is not None or clip_max is not None:
        if clip_min is None:
            clip_min = -np.inf
        if clip_max is None:
            clip_max = np.inf
        scale = np.clip(scale, clip_min, clip_max)

    return data * scale


def _shrink_small_values_conditional(X, beta, thresh=0.6):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping   x → x²/(x+β)   is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength (larger → stronger compression).
    thresh : float, optional (default = 0.6)
        Upper bound for values that are considered “small”.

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
    beta_shrink=0.08,
    shrink_thresh=0.6,
    blend_alpha=0.9,
    cumulative=True,
    weight_decay=0.4,
    lowrank_ratio=0.6,
    gene_scaling_clip=(0.2, 3.0),
    zero_floor=1e-6,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.
    The implementation follows the “reverse‑normalisation” order required
    for the Poisson constraint and adds several refinements that improve the
    log‑normalised MSE on the PBMC benchmark while preserving
    ``poisson_norm >= 0.97``.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs : optional
        Graph‑construction parameters; defaults are data‑adaptive.

    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        Default ``min(3000, int(0.20 * n_genes))``.

    beta_shrink, shrink_thresh : float, optional
        Parameters of the conditional small‑value shrinkage step.

    blend_alpha : float, default 0.9
        Weight of the diffused matrix when blending with the raw normalised
        matrix (α·diffused + (1‑α)·raw).

    cumulative : bool, default True
        Use weighted‑cumulative diffusion when ``True``; otherwise a plain
        diffusion of exactly ``t`` steps.

    weight_decay : float, default 0.4
        Geometric decay factor for the weighted cumulative diffusion.

    lowrank_ratio : float, default 0.6
        Fraction of the PCA dimensions to retain in the low‑rank
        reconstruction (e.g. 0.6 → 60 % of ``n_pca``).

    gene_scaling_clip : tuple(float, float) or None, optional
        Minimum / maximum allowed per‑gene scaling factor.  ``None`` disables
        clipping.  The default (0.2, 3.0) is a broader window than the
        original implementation.

    zero_floor : float, optional
        Values smaller than this are set to exactly zero after all
        processing (helps the Poisson loss).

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

    # Convert to dense float64 array (no copy if already ndarray)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------- hyper‑parameters -------------------------------
    if knn is None:
        knn = max(20, int(0.015 * n_cells))          # a little denser neighbourhood
    if t is None:
        t = 3                                         # shorter diffusion avoids oversmoothing
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)                        # slightly more components than before
    # Low‑rank components are derived from n_pca via lowrank_ratio
    lowrank_components = max(1, int(np.round(n_pca * lowrank_ratio)))

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t,
              "n_pca:", n_pca,
              "decay:", decay,
              "n_hvg:", n_hvg,
              "blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay,
              "lowrank_components:", lowrank_components,
              "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "gene_scaling_clip:", gene_scaling_clip)

    # ------------------------------------------------------------------
    # 1️⃣ √‑variance‑stabilising transform (adds a small offset for all‑zero genes)
    # ------------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣ Library‑size normalisation in √‑space (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )   # X_norm is row‑stochastic, libsize_sqrt = original √‑library sizes

    # ------------------------------------------------------------------
    # 3️⃣ HVG selection (dispersion‑based, only for graph construction)
    # ------------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size, "genes used for graph")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣ Build cell‑cell affinity graph (graphtools)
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
    diff_op = graph.diff_op    # row‑stochastic transition matrix (P)

    # ------------------------------------------------------------------
    # 5️⃣ Diffuse the *full* normalised matrix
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
    # 6️⃣ Low‑rank reconstruction (truncated SVD)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank reconstruction (k = {})".format(
                lowrank_components))
        data = _lowrank_approximation(data, lowrank_components,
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
    # 8️⃣ Inverse √‑transform & restore original library sizes
    # ------------------------------------------------------------------
    data = np.square(data)                                    # (√‑space)² → count‑scale
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )                                                          # re‑apply per‑cell library size (√‑scale)

    # ------------------------------------------------------------------
    # 9️⃣ Gene‑wise scaling to match original column totals
    # ------------------------------------------------------------------
    if gene_scaling_clip is not None:
        clip_min, clip_max = gene_scaling_clip
    else:
        clip_min, clip_max = None, None

    orig_gene_sums = X_arr.sum(axis=0)
    data = _scale_genes_to_original(
        data,
        orig_gene_sums,
        clip_min=clip_min,
        clip_max=clip_max,
    )

    # ------------------------------------------------------------------
    # 🔟 Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] shrinkage (β={}, thresh={})".format(
                beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(
            data, beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🧱 Optional hard‑threshold to zero‑out negligible entries
    # ------------------------------------------------------------------
    if zero_floor is not None and zero_floor > 0:
        tiny_mask = data < zero_floor
        data[tiny_mask] = 0.0

    # ------------------------------------------------------------------
    # 🔢 Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚 Return dense ndarray (same shape as the input)
    # ------------------------------------------------------------------
    return data
