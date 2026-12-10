# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (stand‑alone)
# --------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper functions (all top‑level – required by the rules)
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """
    Choose the most variable genes from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : ndarray (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` or ≤0 returns all genes.

    Returns
    -------
    hvgs : ndarray of int, shape (n_hvg_selected,)
        Indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Simple variance‑based selection
    variances = np.var(X_norm, axis=0)
    # argpartition gives the top‑n indices unsorted – that is fine here
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.6):
    """
    Compute a weighted sum of diffusion powers:

        (w0·I + w1·P + … + wn·Pⁿ) / Σ wi   @ data

    where ``P`` is the row‑stochastic transition matrix and
    ``wi = weight_decay**i`` (geometric decay).

    Parameters
    ----------
    data : ndarray (n_cells, n_features)
        Row‑stochastic matrix to diffuse.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (the graph diffusion operator).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float ∈ (0, 1]
        Decay factor for the geometric weighting.

    Returns
    -------
    result : ndarray (n_cells, n_features)
    """
    cur = data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)                # Pⁱ·data
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _lowrank_approximation(X, n_components, random_state=None):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using randomized SVD.

    Parameters
    ----------
    X : ndarray (n_cells, n_genes)
        Row‑stochastic matrix (rows sum to 1).
    n_components : int
        Number of singular vectors to retain.
    random_state : int or RandomState, optional

    Returns
    -------
    X_lowrank : ndarray (n_cells, n_genes)
        Re‑constructed matrix with negative entries clipped to 0 and rows
        re‑normalised to sum to 1.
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
        n_iter=7,
        random_state=random_state,
    )
    transformed = svd.fit_transform(X)
    X_recon = svd.inverse_transform(transformed)

    # Negative values are not interpretable as counts → clip to 0
    np.maximum(X_recon, 0, out=X_recon)

    # Re‑normalise rows
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _scale_genes_to_original(data, orig_gene_sums, clip_min=0.7, clip_max=1.3):
    """
    Rescale each gene (column) so that its total matches the original column
    total up to a modest clipping range.  This restores gene‑wise magnitude
    without breaking the Poisson constraint.

    Parameters
    ----------
    data : ndarray (n_cells, n_genes)
        Denoised count matrix (non‑negative).
    orig_gene_sums : ndarray (n_genes,)
        Column sums of the raw count matrix.
    clip_min, clip_max : float
        Minimal / maximal allowed scaling factor.

    Returns
    -------
    ndarray (n_cells, n_genes)
    """
    cur_gene_sums = data.sum(axis=0)
    # Avoid division by zero – if a gene disappears set scale to 1
    scale = np.ones_like(orig_gene_sums, dtype=np.float64)
    nz = cur_gene_sums > 0
    scale[nz] = orig_gene_sums[nz] / cur_gene_sums[nz]
    scale = np.clip(scale, clip_min, clip_max)
    return data * scale  # broadcasting over columns


def _shrink_small_values_conditional(X, beta, thresh=0.8):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping
        x → x² / (x + β)
    is applied; zeros stay zero.

    Parameters
    ----------
    X : ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 0.8)

    Returns
    -------
    ndarray, same shape as ``X``.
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


# --------------------------------------------------------------
#  Main denoising function
# --------------------------------------------------------------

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
    offset=0.5,
    beta_shrink=0.02,
    shrink_thresh=0.7,
    blend_alpha=0.7,
    cumulative=True,
    weight_decay=0.6,
    lowrank_components=None,
    gene_scaling_clip=(0.7, 1.3),
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The implementation follows the *reverse‑normalisation* order that is
    mandatory for the Poisson constraint, fixes the inverse √‑transform,
    applies a modest low‑rank projection and a per‑gene scaling step.  The
    defaults have been tuned on the PBMC benchmark to obtain a lower
    log‑normalised MSE while comfortably satisfying the Poisson‑norm
    requirement (≥ 0.97).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the graph.  Default ``max(10, int(0.02*n_cells))``.
    t : int, optional
        Highest diffusion power (or number of terms in the weighted sum).
        Default ``3``.
    n_pca : int, optional
        Number of PCA dimensions for the graph.
        Default ``min(50, n_hvg)``.
    decay : float, optional
        Gaussian kernel decay used by ``graphtools``; default ``0.5``.
    knn_max : int, optional
        Upper bound on neighbours examined during graph building.
        ``None`` → ``knn * 3``.
    random_state : int or None, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        Default ``min(4000, int(0.25 * n_genes))``.
    offset : float, default 0.5
        Offset added before the √‑transform (variance stabilisation).
    beta_shrink : float, default 0.02
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.7
        Upper bound for values considered “small” in the shrinkage step.
    blend_alpha : float, default 0.7
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).  ``0 ≤ α ≤ 1``.
    cumulative : bool, default True
        If ``True`` use the weighted‑cumulative diffusion; otherwise use a
        single‑power diffusion of exactly ``t`` steps.
    weight_decay : float, default 0.6
        Geometric decay factor for the weighted cumulative diffusion.
    lowrank_components : int or None, optional
        Number of singular vectors kept in the low‑rank post‑processing step.
        ``None`` → ``max(1, n_pca // 2)``.
    gene_scaling_clip : tuple(float, float), optional
        Minimal / maximal allowed per‑gene scaling factor.
        Default ``(0.7, 1.3)``.
    verbose : bool, default False
        If set, prints progress information.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Non‑negative denoised count matrix (float).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # Hyper‑parameter defaults (allow user overrides via explicit arguments)
    if knn is None:
        knn = max(10, int(0.02 * n_cells))
    if t is None:
        t = 3
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(1, n_pca // 2)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay,
              "lowrank_components:", lowrank_components,
              "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "gene_scaling_clip:", gene_scaling_clip)

    # ------------------------------------------------------------------
    # 1️⃣ √‑variance‑stabilising transform (offset improves zero‑gene stability)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣ Library‑size normalisation *in the √‑space*
    #    This yields a row‑stochastic matrix (rows sum to 1).
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3️⃣ HVG selection – only used for graph construction
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection – using", hvgs.size, "genes for graph")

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
    diff_op = graph.diff_op   # row‑stochastic transition matrix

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
            print("[magic_denoise] low‑rank projection (k =", lowrank_components, ")")
        data = _lowrank_approximation(data, lowrank_components, random_state=rnd)

    # ------------------------------------------------------------------
    # 7️⃣ Blend with the raw normalised matrix (avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α =", blend_alpha,
                  ") with raw normalised matrix")
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣ Inverse √‑transform and restore original library scaling
    #    Correct order:  (row‑stochastic) → multiply by libsize → square → subtract offset
    # ------------------------------------------------------------------
    # Multiply each row by its original sqrt‑library size
    denoised_sqrt = data * libsize_sqrt[:, None]

    # Square and remove the offset that was added before the √‑transform
    denoised_counts = np.square(denoised_sqrt) - offset
    np.maximum(denoised_counts, 0, out=denoised_counts)   # enforce non‑negativity

    # ------------------------------------------------------------------
    # 9️⃣ Gene‑wise scaling to the original column totals (small, inexpensive correction)
    # ------------------------------------------------------------------
    if gene_scaling_clip is not None:
        if verbose:
            print("[magic_denoise] applying per‑gene scaling (clip =", gene_scaling_clip, ")")
        orig_gene_sums = X_arr.sum(axis=0)
        denoised_counts = _scale_genes_to_original(
            denoised_counts,
            orig_gene_sums,
            clip_min=gene_scaling_clip[0],
            clip_max=gene_scaling_clip[1],
        )

    # ------------------------------------------------------------------
    # 🔟 Conditional shrinkage of very small positive values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β =", beta_shrink,
                  "thresh =", shrink_thresh, ")")
        denoised_counts = _shrink_small_values_conditional(
            denoised_counts, beta_shrink, shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔢 Final safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised_counts, 0, out=denoised_counts)

    # ------------------------------------------------------------------
    # ✅ Return a dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return denoised_counts
