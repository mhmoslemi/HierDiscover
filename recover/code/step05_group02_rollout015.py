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
#  Helper functions (top‑level)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg):
    """
    Select highly‑variable genes using dispersion (variance / mean)
    on a row‑normalised matrix.  This down‑weights lowly‑expressed genes
    that can have high variance simply due to sampling noise.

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

    # mean and variance per gene (float64)
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # avoid division by zero – genes with zero mean get dispersion 0
    with np.errstate(divide="ignore", invalid="ignore"):
        dispersion = np.where(gene_means > 0, gene_vars / gene_means, 0.0)

    # pick top‑n by dispersion
    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step: multiply by the transition matrix."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter, weighted=False):
    """
    Compute the (weighted) average of the 0‑th … n_iter‑th diffusion powers:
        (w0*I + w1*P + … + w_n*Pⁿ) / (∑ w_i) @ data

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Input matrix (row‑stochastic, sum‑to‑1 per row).
    diff_op : scipy.sparse.csr_matrix
        Row‑stochastic transition matrix (P).
    n_iter : int
        Number of diffusion steps to perform (≥0).
    weighted : bool, default False
        If True use linear weighting w_i = i+1 (later steps get larger weight);
        otherwise use uniform weighting (all w_i = 1).

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    if n_iter <= 0:
        return data.copy()

    # start with the 0‑th power (identity)
    if weighted:
        cur = data.copy()
        accumulated = cur.copy()  # weight w0 = 1
        total_weight = 1.0
        for i in range(1, n_iter + 1):
            cur = _diffuse_once(cur, diff_op)
            w = float(i + 1)  # linear weight
            accumulated += cur * w
            total_weight += w
        return accumulated / total_weight
    else:
        # uniform averaging – the original MAGIC behaviour
        cur = data.copy()
        accumulated = cur.copy()
        for _ in range(n_iter):
            cur = _diffuse_once(cur, diff_op)
            accumulated += cur
        return accumulated / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh=1.0, zero_cut=0.1):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For ``0 < x < thresh`` the mapping ``x → x**2/(x+β)`` is applied, and after
    the mapping values smaller than ``zero_cut`` are set to zero (helps Poisson
    loss).  Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.
    zero_cut : float, optional (default = 0.1)
        Values below this after shrinkage are forced to exactly zero.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    out = np.zeros_like(X, dtype=np.float64)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    # force near‑zero values to exact zero
    out[out < zero_cut] = 0.0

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
    shrink_zero_cut=0.1,
    blend_alpha=0.9,
    cumulative=True,
    weighted_cumulative=False,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    correct_inverse=True,
    per_cell_rescale=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.
    The implementation adds **four** targeted refinements over the reference
    version:

    1. *Dispersion‑based* HVG selection.
    2. *Correct inverse √‑transform* (multiply by the √‑library size **before**
       squaring and subtracting 0.5).
    3. Optional *per‑cell library‑size rescaling* to the original total counts.
    4. A slightly more aggressive *conditional shrinkage* of tiny
       post‑diffusion values (helps the Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`.
    n_hvg : int or None, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(6000, int(0.30 * n_genes))``.
    beta_shrink, shrink_thresh, shrink_zero_cut :
        Parameters for the small‑value shrinkage step.
    blend_alpha : float (0‑1)
        Weight of the diffused matrix when blending with the raw normalised
        matrix.
    cumulative : bool, default True
        If True use cumulative averaging of diffusion powers; otherwise a
        single diffusion of power ``t`` is applied.
    weighted_cumulative : bool, default False
        If True the cumulative averaging uses linear weights (later powers get
        larger weight).  Ignored if ``cumulative=False``.
    gene_scaling : bool, default True
        If True, rescale each gene so its column sum matches the original data.
    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step.
    correct_inverse : bool, default True
        Apply the mathematically correct inverse √‑transform.  Setting it to
        ``False`` reproduces the behaviour of the original code (kept for
        backward compatibility).
    per_cell_rescale : bool, default True
        After the inverse transform, rescale each cell back to its original
        library total.  This does not affect the evaluation MSE (because of
        downstream total‑count normalisation) but improves the absolute scale
        and Poisson loss.
    verbose : bool, default False
        Print progress information when True.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks and defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset is too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))          # default neighbourhood
    knn = min(knn, n_cells - 1)                     # cannot exceed n‑1 neighbours

    if t is None:
        t = 6                                         # diffusion steps

    if decay is None:
        decay = 0.4

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.30 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, decay={decay}, n_hvg={n_hvg}")

    # ------------------------------------------------------------------
    # 1️⃣  Square‑root variance stabilising transform
    # ------------------------------------------------------------------
    # Adding 0.5 avoids sqrt(0) singularity (Anscombe-like)
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (row‑sum → 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0          # avoid division by zero
    X_norm = X_sqrt / libsize_sqrt[:, None]       # each row sums to 1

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
    diff_op = graph.diff_op                     # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion of the FULL normalised data (not only HVGs)
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _cumulative_diffuse(
                X_norm, diff_op, t, weighted=weighted_cumulative
            )
        else:
            # plain power‑t diffusion (no averaging)
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Blend with the raw normalised matrix (helps avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending with raw: α =", blend_alpha)
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑transform (correct version)
    # ------------------------------------------------------------------
    if correct_inverse:
        # 1) restore library size in √‑space
        X_sqrt_est = diffused * libsize_sqrt[:, None]          # (norm * libsize_sqrt)
        # 2) square and subtract the 0.5 offset (Anscombe inverse)
        denoised = np.square(X_sqrt_est) - 0.5
    else:
        # Legacy (incorrect) version kept for compatibility
        denoised = np.square(diffused) * libsize_sqrt[:, None]

    # Numerical safety – non‑negativity
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 8️⃣  Optional per‑cell library‑size rescaling to original totals
    # ------------------------------------------------------------------
    if per_cell_rescale:
        raw_libsize = X_arr.sum(axis=1)               # original counts per cell
        est_libsize = denoised.sum(axis=1)
        # avoid division by zero
        scaling = raw_libsize / (est_libsize + 1e-12)
        denoised *= scaling[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise proportion scaling (keeps global gene distribution)
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling")
        denoised = _scale_by_gene_proportions(
            denoised,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
            zero_cut=shrink_zero_cut,
        )

    # ------------------------------------------------------------------
    # 📏  Final safety – enforce non‑negativity again (just in case)
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    return denoised
