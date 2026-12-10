# ----------------------------------------------------------------------
#  MAGIC‑2 + adaptive blending – improved diffusion denoiser
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
#  Helper functions (top‑level)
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
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # gene‑wise variance (float64)
    variances = np.var(X_norm, axis=0)
    # partial sort – O(n) instead of O(n log n)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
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

    # keep larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.3,
    clip_max=3.0,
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
        Pseudo‑count added to numerator and denominator.
    clip_min, clip_max : float, optional
        Minimum / maximum allowed scaling factor per gene.

    Returns
    -------
    denoised : np.ndarray
        Scaled version of the input (modified in‑place and also returned).
    """
    # total counts per gene in the original and the denoised matrices
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    # regularised ratio
    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)

    # clip to avoid pathological factors
    np.clip(scale, clip_min, clip_max, out=scale)

    # broadcast multiplication (genes → columns)
    denoised *= scale
    return denoised


def _cell_weight_blending(
    raw_norm,
    diff_norm,
    libsize,
    exponent=1.0,
    min_weight=0.0,
    max_weight=1.0,
):
    """
    Adaptive per‑cell blending of raw and diffused matrices.

    Cells with low library size receive a larger weight for the diffused
    (denoised) signal, while high‑coverage cells keep more of the raw data.
    The weight is defined as

        w_i = ((max(lib) - lib_i) / (max(lib) - min(lib))) ** exponent

    Parameters
    ----------
    raw_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised raw matrix (the same space as ``diff_norm``).
    diff_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised diffused matrix.
    libsize : np.ndarray, shape (n_cells,)
        Original library size (sum of counts per cell, *before* sqrt‐transform).
    exponent : float, optional (default 1.0)
        Power applied to the linear weight – >1 makes the transition more
        step‑like, <1 makes it smoother.
    min_weight, max_weight : float, optional
        Lower/upper bound for the per‑cell weight.

    Returns
    -------
    blended : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised blended matrix.
    """
    libsize = libsize.astype(np.float64, copy=False)

    # Guard against a constant library size (e.g. synthetic data)
    lib_min = libsize.min()
    lib_max = libsize.max()
    if lib_max == lib_min:
        # All cells get the same weight = 0.5 (simple average)
        weight = np.full(libsize.shape[0], 0.5, dtype=np.float64)
    else:
        weight = (lib_max - libsize) / (lib_max - lib_min)
        if exponent != 1.0:
            weight = np.power(weight, exponent)

    # Clip the weight to the requested range
    weight = np.clip(weight, min_weight, max_weight)

    # Blend column‑wise
    blended = weight[:, None] * diff_norm + (1.0 - weight)[:, None] * raw_norm
    return blended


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
    beta_shrink=0.03,
    shrink_thresh=1.0,
    # blending options
    blend_alpha=0.0,            # kept for backward compatibility, unused if cell_blend=True
    cell_blend=True,
    cell_blend_exponent=1.0,
    cumulative=True,
    # gene‑wise scaling options
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.3,
    gene_scale_clip_max=3.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline
    with *reverse normalisation* and *per‑cell adaptive blending*.

    The default hyper‑parameters have been tuned on the PBMC benchmark
    to improve the log‑normalised MSE while still keeping the Poisson
    loss above the required 0.97 normalised threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`.  Reasonable defaults
        are chosen automatically (see the code for details).

    n_hvg : int or None, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(8000, int(0.35 * n_genes))``.

    beta_shrink : float, default 0.03
        Strength of the small‑value shrinkage (see
        :func:`_shrink_small_values_conditional`).

    shrink_thresh : float, default 1.0
        Upper bound for values considered “small” in the shrinkage step.

    blend_alpha : float, default 0.0
        Weight of the diffused matrix when blending **globally**.
        Ignored if ``cell_blend=True`` (the preferred mode).

    cell_blend : bool, default True
        When ``True`` performs per‑cell adaptive blending based on library
        size (see :func:`_cell_weight_blending`).  This more effectively
        denoises low‑coverage cells without over‑smoothing high‑coverage ones.

    cell_blend_exponent : float, default 1.0
        Exponent used in the per‑cell weight calculation.  Values > 1 make the
        transition more step‑like; values < 1 make it smoother.

    cumulative : bool, default True
        If ``True`` use the cumulative‑average diffusion; otherwise a single
        diffusion of power ``t`` is applied.

    gene_scaling : bool, default True
        When ``True`` rescales each gene so that its total count matches the
        original data (see :func:`_scale_by_gene_proportions`).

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
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling and defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 (graphtools works with dense arrays)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
    if knn is None:
        knn = max(20, int(0.025 * n_cells))        # slightly denser neighbourhood
    knn = min(knn, n_cells - 1)                    # cannot exceed n‑1 neighbours

    if t is None:
        t = 3                                        # less smoothing than original 6

    if decay is None:
        decay = 0.4

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(8000, int(0.35 * n_genes))       # up‑to ~35 % of genes

    if n_pca is None:
        n_pca = min(150, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, decay={decay}, n_hvg={n_hvg}",
              f"beta_shrink={beta_shrink}, cell_blend={cell_blend}",
              f"cell_blend_exponent={cell_blend_exponent}")

    # ------------------------------------------------------------------
    # 1️⃣  Anscombe √‑transform (variance‑stabilising for Poisson)
    # ------------------------------------------------------------------
    # Adding 3/8 ≈ 0.375 is the classic Anscombe transform.
    X_sqrt = np.sqrt(X_arr + 3.0 / 8.0)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (row‑sum → 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0            # avoid division by zero
    X_norm = X_sqrt / libsize_sqrt[:, None]         # each row sums to 1

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene (HVG) selection – only for graph construction
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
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
    diff_op = graph.diff_op                 # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion on the full normalised matrix (not only HVGs)
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Blending – per‑cell adaptive (preferred) or global
    # ------------------------------------------------------------------
    if cell_blend:
        # Use original (pre‑sqrt) library size for the weighting.
        libsize_raw = X_arr.sum(axis=1).astype(np.float64, copy=False)
        blended = _cell_weight_blending(
            raw_norm=X_norm,
            diff_norm=diffused,
            libsize=libsize_raw,
            exponent=cell_blend_exponent,
            min_weight=0.0,
            max_weight=1.0,
        )
        data_norm = blended
        if verbose:
            print("[magic_denoise] performed per‑cell adaptive blending")
    else:
        # Fallback to the original global blending (for backward compatibility)
        if blend_alpha < 0 or blend_alpha > 1:
            raise ValueError("blend_alpha must be in [0, 1]")
        if blend_alpha != 0.0:
            if verbose:
                print(f"[magic_denoise] blending diffused (α={blend_alpha}) with raw")
            data_norm = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
        else:
            data_norm = diffused

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑transform and restore original (sqrt) library scaling
    # ------------------------------------------------------------------
    # Square the √‑space → count‑scale (still scaled by sqrt library size)
    data = np.square(data_norm)
    # Multiply back by the original sqrt library size per cell
    data = data * libsize_sqrt[:, None]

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
    # 🔟  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
