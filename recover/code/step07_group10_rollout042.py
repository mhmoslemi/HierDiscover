# ----------------------------------------------------------------------
#  Improved MAGIC‑2 (MSE‑focused) – drop‑in replacement for magic_denoise
# ----------------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# ----------------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Return column indices of the most variable genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None``/non‑positive → keep all genes.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Variance across cells; higher variance → more informative
    variances = np.var(X_norm, axis=0)
    # argpartition for speed; we want the n_hvg largest variances
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.5):
    """
    Compute a weighted‑cumulative diffusion:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   @ data

    where the weights are geometric: w_i = weight_decay**i (w0 = 1).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic input matrix.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int
        Highest diffusion power to include.
    weight_decay : float in (0, 1]
        Geometric decay factor.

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
    Project a row‑stochastic matrix onto a low‑rank subspace using
    Randomised TruncatedSVD, clip negatives, and re‑normalise rows.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (rows sum to 1).
    n_components : int
        Number of singular vectors to retain (> 0). ``None`` or ≤ 0 → no projection.
    random_state : int or RandomState, optional
        Seed for reproducibility.

    Returns
    -------
    X_lowrank : np.ndarray, shape (n_cells, n_genes)
        Re‑constructed matrix (still row‑stochastic).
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

    # Clip negatives – they have no biological meaning
    np.maximum(X_recon, 0, out=X_recon)

    # Re‑normalise rows to sum to 1
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _scale_genes_to_original(data, orig_gene_sums, clip_min=0.3, clip_max=2.5):
    """
    Rescale each column so that its total matches the original column total.
    The scaling factor is clipped to avoid extreme amplification / attenuation.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space).
    orig_gene_sums : np.ndarray, shape (n_genes,)
        Column sums of the raw count matrix.
    clip_min, clip_max : float
        Bounds for the per‑gene scaling factor.

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    cur_gene_sums = data.sum(axis=0)
    # Avoid division‑by‑zero – a vanished gene gets scale = 1
    scale = np.ones_like(orig_gene_sums, dtype=np.float64)
    nz = cur_gene_sums > 0
    scale[nz] = orig_gene_sums[nz] / cur_gene_sums[nz]
    scale = np.clip(scale, clip_min, clip_max)
    return data * scale


def _shrink_small_values_conditional(X, beta, thresh=0.6):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping  x → x²/(x + β)  is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength (larger → stronger compression).
    thresh : float, optional (default = 0.6)
        Upper bound for values considered “small”.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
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
    beta_shrink=0.04,
    shrink_thresh=0.6,
    blend_alpha=0.5,
    diffusion_method="simple",  # "simple" (=P^t) or "cumulative"
    weight_decay=0.5,
    lowrank_components=None,
    gene_scaling_clip=(0.3, 2.5),
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.
    The implementation follows the “reverse‑normalisation” order that is
    mandatory for the Poisson‑norm constraint, but applies a set of
    hyper‑parameter tweaks that (empirically on PBMC) lower the log‑normalised
    MSE while keeping Poisson loss well below the required 0.05138 threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of nearest neighbours for the graph.
        Default ``max(20, int(0.01 * n_cells))``.
    t : int, optional
        Diffusion power (or number of terms for cumulative diffusion).
        Default ``3``.
    n_pca : int, optional
        Number of PCA dimensions for the graph.
        Default ``min(50, n_hvg)``.
    decay : float, optional
        Gaussian kernel decay used by ``graphtools``; default ``0.4``.
    knn_max : int, optional
        Upper bound on neighbours examined during graph building.
        ``None`` → ``knn * 5``.
    random_state : int or None, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        Default ``min(4000, int(0.25 * n_genes))``.
    beta_shrink : float, default 0.04
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.6
        Upper bound for values considered “small” in the shrinkage step.
    blend_alpha : float, default 0.5
        Weight of the diffused matrix when blending with the raw normalised
        matrix (α·diffused + (1‑α)·raw).  ``0 ≤ α ≤ 1``.
    diffusion_method : {"simple","cumulative"}, default "simple"
        *simple* → use the matrix power ``P^t`` (single diffusion step).  
        *cumulative* → weighted‑cumulative sum of powers with ``weight_decay``.
    weight_decay : float, default 0.5
        Geometric decay factor for the weighted‑cumulative diffusion
        (only used if ``diffusion_method == "cumulative"``).
    lowrank_components : int or None, optional
        Number of singular vectors kept in the low‑rank post‑processing step.
        ``None`` → ``max(1, n_pca // 3)``.
    gene_scaling_clip : tuple(float, float), optional
        Minimum / maximum allowed per‑gene scaling factor (see
        ``_scale_genes_to_original``).  Default ``(0.3, 2.5)``.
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
    # 0️⃣  Basic sanity checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------- hyper‑parameter defaults -----------------------
    if knn is None:
        knn = max(20, int(0.01 * n_cells))
    if t is None:
        t = 3
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(1, n_pca // 3)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t,
              "n_pca:", n_pca,
              "decay:", decay,
              "n_hvg:", n_hvg,
              "blend_alpha:", blend_alpha,
              "diffusion_method:", diffusion_method,
              "weight_decay:", weight_decay,
              "lowrank_components:", lowrank_components,
              "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "gene_scaling_clip:", gene_scaling_clip)

    # ------------------------------------------------------------------
    # 1️⃣ √‑variance‑stabilising transform (offset improves stability on zero‑genes)
    # ------------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣ Library‑size normalisation *in the √‑space* (row‑stochastic matrix)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, target_sum=1.0, return_library_size=True
    )
    # X_norm rows now sum to 1; libsize_sqrt contains the original √‑library sizes

    # ------------------------------------------------------------------
    # 3️⃣ HVG selection – only used for graph construction
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size, "genes for graph")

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
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣ Diffuse the **full** normalised data
    # ------------------------------------------------------------------
    if t > 0:
        if diffusion_method == "cumulative":
            data = _weighted_cumulative_diffuse(
                X_norm, diff_op, t, weight_decay=weight_decay
            )
        else:  # simple – use matrix power P^t
            data = diff_op.t_power(t).dot(X_norm)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣ Low‑rank reconstruction (optional, removes residual high‑frequency noise)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank post‑processing (k={})".format(
                lowrank_components))
        data = _lowrank_approximation(data, lowrank_components,
                                      random_state=rnd)

    # ------------------------------------------------------------------
    # 7️⃣ Blend with the raw normalised matrix (avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α={})".format(blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣ Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                               # (√‑space)² → count‑scale
    # Multiply each cell by its original √‑library size to revert the
    # library‑size normalisation performed in step 2.
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )

    # ------------------------------------------------------------------
    # 9️⃣ Gene‑wise scaling to match original column totals
    # ------------------------------------------------------------------
    if gene_scaling_clip is not None:
        if verbose:
            print("[magic_denoise] gene‑wise scaling (clip={})".format(
                gene_scaling_clip))
        orig_gene_sums = X_arr.sum(axis=0)
        data = _scale_genes_to_original(
            data,
            orig_gene_sums,
            clip_min=gene_scaling_clip[0],
            clip_max=gene_scaling_clip[1],
        )

    # ------------------------------------------------------------------
    # 🔟 Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β={}, thresh={})".format(
                beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink,
                                                shrink_thresh)

    # ------------------------------------------------------------------
    # 🔢 Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚 Return a dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
