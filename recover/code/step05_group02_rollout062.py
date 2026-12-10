# ----------------------------------------------------------------------
#  Improved MAGIC‑style diffusion denoiser
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
#  Helper functions (must stay at top level)
# ----------------------------------------------------------------------


def _select_hvg_with_mean_filter(X_norm, n_hvg, min_mean=1e-4):
    """
    Select highly‑variable genes after discarding genes whose mean
    expression (in the √‑normalised space) is below ``min_mean``.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (√‑transformed and library‑size normalised).
    n_hvg : int
        Number of HVGs to keep.
    min_mean : float, optional (default = 1e‑4)
        Minimum gene mean required to be considered for HVG selection.

    Returns
    -------
    hvgs : np.ndarray of ints
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    gene_means = X_norm.mean(axis=0)
    keep_mask = gene_means >= min_mean
    if not np.any(keep_mask):
        # fall back to all genes if filter is too aggressive
        keep_mask = np.ones(X_norm.shape[1], dtype=bool)

    # variances only on the kept genes
    variances = np.var(X_norm[:, keep_mask], axis=0)

    n_keep = keep_mask.sum()
    if n_hvg >= n_keep:
        # keep everything that survived the mean filter
        hvgs = np.where(keep_mask)[0]
        return hvgs

    # partial sort to get the `n_hvg` largest variances
    top_idx = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    hvgs = np.where(keep_mask)[0][top_idx]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step: multiply by the transition matrix."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the average of the 0‑th … n_iter‑th diffusion powers:
        (I + P + P² + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping  x → x²/(x+β)  is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.2,
    clip_max=5.0,
):
    """
    Rescale every gene so that its global proportion matches the original data.

    The regularisation ``lam`` prevents division‑by‑zero and the clipping
    limits avoid extreme amplification of very low‑expressed genes.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (still in raw‑count scale).
    original : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix.
    lam : float, optional (default = 1.0)
        Pseudo‑count added to both numerator and denominator.
    clip_min, clip_max : float, optional
        Minimum / maximum allowed scaling factor per gene.

    Returns
    -------
    denoised : np.ndarray
        Scaled version of the input (modified in‑place and also returned).
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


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
    min_gene_mean=1e-4,
    beta_shrink=0.12,
    shrink_thresh=1.0,
    blend_alpha=0.8,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline with *reverse normalisation* and a few extra tricks that tend to
    lower the MSE on PBMC while still satisfying the stringent Poisson
    constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`. Reasonable defaults
        are chosen automatically (see the code for details).

    n_hvg : int or None, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(6000, int(0.30 * n_genes))``.

    min_gene_mean : float, optional (default = 1e‑4)
        Genes whose mean (after √‑normalisation) is below this threshold are
        ignored when selecting HVGs.

    beta_shrink : float, default 0.12
        Strength of the conditional shrinkage of tiny values.

    shrink_thresh : float, default 1.0
        Upper bound for values considered “small” in the shrinkage step.

    blend_alpha : float, default 0.8
        Weight of the diffused matrix when blending with the raw normalised
        matrix (α · diffused + (1‑α) · raw).  ``0 ≤ α ≤ 1``.

    cumulative : bool, default True
        If ``True`` use a cumulative‑average diffusion; otherwise a single
        diffusion of power ``t`` is applied.

    gene_scaling : bool, default True
        When ``True`` rescale each gene so that its total count matches the
        original data (crucial for keeping the Poisson loss low).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters controlling the regularisation and clipping of the gene‑wise
        scaling factors.

    verbose : bool, default ``False``
        If set, prints progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count‑like matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks and defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to a dense float64 array (scprep works with both dense & sparse)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset is too small – returning zeros")
        return np.zeros_like(X_arr)

    # --------------------------------------------------------------
    # Default hyper‑parameters (tuned for the PBMC benchmark)
    # --------------------------------------------------------------
    if knn is None:
        # a denser graph than the original implementation
        knn = max(30, int(0.05 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 4                         # a bit less smoothing than before

    if decay is None:
        decay = 0.5

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.30 * n_genes))

    if n_pca is None:
        # a compact embedding that works well for diffusion on HVGs
        n_pca = min(50, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, decay={decay}, n_hvg={n_hvg}")

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (row‑sum → 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0                 # safety for empty cells
    X_norm = X_sqrt / libsize_sqrt[:, None]               # each row now sums to 1

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (graph only) with a mean filter
    # ------------------------------------------------------------------
    hvgs = _select_hvg_with_mean_filter(X_norm, n_hvg, min_mean=min_gene_mean)
    if verbose:
        print("[magic_denoise] HVG selection ->", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]  # data used solely for graph construction

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph with graphtools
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
    diff_op = graph.diff_op                # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data (not only the HVGs)
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            data = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            data = X_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Blend diffused matrix with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending with α =", blend_alpha)
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑transform (back to a count‑like scale)
    # ------------------------------------------------------------------
    # Multiply back the per‑cell sqrt‑library factor, then square.
    # The “‑0.5” removes the offset that was added before the sqrt.
    data = data * libsize_sqrt[:, None]
    data = np.square(data) - 0.5
    np.maximum(data, 0, out=data)          # guard against negative values

    # ------------------------------------------------------------------
    # 8️⃣  OPTIONAL: gene‑wise proportion scaling (keeps global gene
    #    distribution identical to the original raw matrix)
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling")
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 🔟  Numerical safety – enforce non‑negativity (again, just in case)
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚  Return a dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
