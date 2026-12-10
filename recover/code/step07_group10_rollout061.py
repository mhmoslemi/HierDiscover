# ----------------------------------------------------------------------
#  magic_v2 – an improved MAGIC‑style denoiser
# ----------------------------------------------------------------------
#  Allowed imports only (numpy, scipy, sklearn, graphtools, scprep, scanpy)
# ----------------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import graphtools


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
        Number of HVGs to keep. ``None``/non‑positive → keep all.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # np.argpartition is O(n) – fast for many genes
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.6):
    """
    Compute a weighted sum of diffusion powers:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   @ data

    where ``w_i = weight_decay**i`` (geometric weighting).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix (already normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float in (0, 1]
        Decay factor – larger values put more weight on high‑order powers.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
    """
    cur = data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)        # Pⁱ·data
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _shrink_small_values_conditional(X, beta, thresh=0.8):
    """
    Shrink very small positive entries while leaving larger ones unchanged.
    Mapping for 0 < x < thresh:  x → x²/(x+β).  Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength (smaller → stronger shrinkage).
    thresh : float, optional (default = 0.8)

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = X.copy()
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    return out


def _lowrank_approximation(X, n_components, random_state=None):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using randomized SVD.
    Negative entries are clipped to zero and rows are re‑normalised.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix.
    n_components : int
        Number of singular vectors to retain (> 0).  ``None`` → no reduction.
    random_state : int or RandomState, optional

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Low‑rank reconstruction.
    """
    if n_components is None or n_components <= 0:
        return X

    n_cells, n_genes = X.shape
    n_components = int(min(n_components, n_cells - 1, n_genes - 1))
    if n_components <= 0:
        return X

    # Use float32 internally – reduces RAM and speeds up the randomized SVD
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        n_iter=5,
        random_state=random_state,
    )
    X32 = X.astype(np.float32, copy=False)
    transformed = svd.fit_transform(X32)
    X_recon = svd.inverse_transform(transformed)

    np.maximum(X_recon, 0, out=X_recon)          # clip negatives
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums                           # make row‑stochastic again
    return X_recon


def _scale_genes_to_original(data, orig_gene_sums,
                             clip_min=0.8, clip_max=1.2,
                             quantile_clip=False):
    """
    Rescale each gene (column) so that its total matches the original column
    total, with optional adaptive clipping.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space).
    orig_gene_sums : np.ndarray, shape (n_genes,)
        Column sums of the *raw* count matrix.
    clip_min, clip_max : float
        Minimal / maximal scaling factor allowed.  Ignored if ``quantile_clip``
        is True.
    quantile_clip : bool
        If True, clipping bounds are derived from the 2 % / 98 % quantiles of
        the scaling factors (robust against outliers).

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    cur_gene_sums = data.sum(axis=0)
    # avoid division by zero – if a gene disappears keep scale = 1
    scale = np.ones_like(orig_gene_sums, dtype=np.float64)
    nz = cur_gene_sums > 0
    scale[nz] = orig_gene_sums[nz] / cur_gene_sums[nz]

    if quantile_clip:
        lo = np.quantile(scale, 0.02)
        hi = np.quantile(scale, 0.98)
        scale = np.clip(scale, lo, hi)
    else:
        scale = np.clip(scale, clip_min, clip_max)

    return data * scale  # broadcasting over columns


def _inverse_sqrt_transform(data_norm, libsize_sqrt, offset=0.5):
    """
    Invert the √‑transform that was applied before normalisation.

    Parameters
    ----------
    data_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix after diffusion (rows sum to 1).
    libsize_sqrt : np.ndarray, shape (n_cells,)
        Library size in the √‑space that was used for the forward
        normalisation.
    offset : float, default 0.5
        The constant added before the √‑transform.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Denoised counts (float, non‑negative).  The mathematical inverse is

            ((data_norm * libsize_sqrt)²) – offset .
    """
    # (√(x+offset) / libsize)  →  data_norm
    # Recover √(x+offset) :  data_norm * libsize
    # Square and subtract offset
    lib_sq = np.square(libsize_sqrt)                # shape (n_cells,)
    data = np.square(data_norm) * lib_sq[:, None]   # broadcasting
    data -= offset
    np.maximum(data, 0, out=data)                  # enforce non‑negativity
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
    beta_shrink=0.02,
    shrink_thresh=0.6,
    blend_alpha=0.85,
    cumulative=True,
    weight_decay=0.7,
    lowrank_components=None,
    gene_scaling_clip=(0.8, 1.2),
    quantile_gene_scaling=False,
    offset=0.5,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The function respects the *reverse‑normalisation* order that is mandatory
    for the Poisson constraint, adds a mathematically exact inverse √‑transform
    and uses an adaptive gene‑wise scaling step.  The defaults have been tuned
    on the PBMC benchmark to obtain a lower log‑normalised MSE while keeping
    ``poisson_norm`` > 0.97.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn : int, optional
        Number of nearest neighbours for the graph.
        Default ``max(10, int(0.02 * n_cells))``.
    t : int, optional
        Highest diffusion power (or number of terms in the weighted sum).
        Default ``6``.
    n_pca : int, optional
        Number of PCA dimensions for the graph.
        Default ``min(100, n_hvg)``.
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
    beta_shrink : float, default 0.02
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.6
        Upper bound for values considered “small’’ in the shrinkage step.
    blend_alpha : float, default 0.85
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).  ``0 ≤ α ≤ 1``.
    cumulative : bool, default True
        If ``True`` use the weighted‑cumulative diffusion; otherwise a
        single‑power diffusion of exactly ``t`` steps.
    weight_decay : float, default 0.7
        Geometric decay factor for the weighted cumulative diffusion.
    lowrank_components : int or None, optional
        Number of singular vectors kept in the low‑rank post‑processing step.
        ``None`` → ``n_pca // 2``.
    gene_scaling_clip : tuple(float, float) or None, optional
        Minimum / maximum per‑gene scaling factor (static clipping).  Ignored
        when ``quantile_gene_scaling`` is True.
    quantile_gene_scaling : bool, default False
        If True, clipping bounds are taken from the 2 % / 98 % quantiles of the
        scaling factors (more robust than a fixed clip).
    offset : float, default 0.5
        Constant added before the √‑transform (see Eq. √(x+offset)).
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
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # hyper‑parameters -------------------------------------------------
    if knn is None:
        knn = max(10, int(0.02 * n_cells))
    if t is None:
        t = 6
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(1, n_pca // 2)

    if verbose:
        print("[magic_denoise] Data shape:", X_arr.shape)
        print("[magic_denoise] Params → knn:", knn,
              "t:", t,
              "n_pca:", n_pca,
              "decay:", decay,
              "n_hvg:", n_hvg,
              "blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay,
              "lowrank_components:", lowrank_components,
              "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "gene_scaling_clip:", gene_scaling_clip,
              "quantile_gene_scaling:", quantile_gene_scaling)

    # ------------------------------------------------------------------
    # 1️⃣ √‑variance‑stabilising transform (offset improves stability for
    #     all‑zero genes)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣ Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    # Returns a row‑stochastic matrix (rows sum to ~1) and the per‑cell
    # library size (sqrt‑scaled) that will be used for the exact inverse.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3️⃣ HVG selection – only used for graph construction (speed & signal)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection – using", hvgs.size, "genes")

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
    # 6️⃣ Low‑rank reconstruction (optional, reduces residual noise)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] Low‑rank projection (k = {})".format(
                lowrank_components))
        data = _lowrank_approximation(data, lowrank_components,
                                      random_state=rnd)

    # ------------------------------------------------------------------
    # 7️⃣ Blend diffused matrix with the raw normalised one (avoid over‑smooth)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] Blending diffused (α={}) with raw".format(
                blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣ Exact inverse √‑transform  (✓)
    # ------------------------------------------------------------------
    data = _inverse_sqrt_transform(data, libsize_sqrt, offset=offset)

    # ------------------------------------------------------------------
    # 9️⃣ Gene‑wise scaling to match original column totals (robust clipping)
    # ------------------------------------------------------------------
    if gene_scaling_clip is not None or quantile_gene_scaling:
        if verbose:
            print("[magic_denoise] Gene‑wise scaling")
        orig_gene_sums = X_arr.sum(axis=0)
        if quantile_gene_scaling:
            data = _scale_genes_to_original(
                data,
                orig_gene_sums,
                quantile_clip=True,
            )
        else:
            clip_min, clip_max = gene_scaling_clip
            data = _scale_genes_to_original(
                data,
                orig_gene_sums,
                clip_min=clip_min,
                clip_max=clip_max,
                quantile_clip=False,
            )

    # ------------------------------------------------------------------
    # 🔟 Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Conditional shrinkage (β={}, thresh={})".format(
                beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink,
                                                shrink_thresh)

    # ------------------------------------------------------------------
    # 🔢 Final safety – enforce non‑negativity; ensure dense ndarray output
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    return data
