# ----------------------------------------------------------------------
#  MAGIC‑plus – enhanced diffusion denoiser for scRNA‑seq count data
# ----------------------------------------------------------------------
import warnings
import numpy as np
from scipy import sparse
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd


# ----------------------------------------------------------------------
#  Helper functions – keep them at module level
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Select the most variable genes (highly‑variable genes, HVGs).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (e.g. √‑space, library size normalised).
    n_hvg : int or None
        Number of HVGs to retain.  ``None`` or a non‑positive value returns all.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # argpartition gives the n_hvg largest variances (unsorted)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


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


def _pca_reconstruct_hvg(X_norm, hvgs, n_components, random_state):
    """
    Low‑rank reconstruction of the HVG sub‑matrix using a truncated SVD.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑space matrix.
    hvgs : np.ndarray of int
        Column indices of the selected HVGs.
    n_components : int
        Number of singular vectors to retain.
    random_state : np.random.RandomState
        Random state for the SVD.

    Returns
    -------
    X_rec : np.ndarray, shape (n_cells, len(hvgs))
        Non‑negative low‑rank reconstruction of the HVG sub‑matrix.
    """
    if n_components <= 0 or len(hvgs) == 0:
        return np.empty((X_norm.shape[0], 0), dtype=np.float64)

    X_hvg = X_norm[:, hvgs]

    # randomized SVD – fast for moderate rank
    U, S, VT = randomized_svd(
        X_hvg,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer='auto',
    )
    X_rec = np.dot(U, np.dot(np.diag(S), VT))
    np.maximum(X_rec, 0, out=X_rec)  # enforce non‑negativity
    return X_rec


def _diffuse_power(data, diff_op, n_iter, cumulative):
    """
    Apply diffusion to ``data`` using the transition matrix ``diff_op``.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Input matrix (row‑stochastic).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps (power of the operator).
    cumulative : bool
        If True, returns the cumulative‑average diffusion
        (I + P + … + Pⁿ)/(n+1) @ data.
        If False, returns Pⁿ @ data.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
    """
    if n_iter <= 0:
        return data.copy()

    if cumulative:
        accum = data.copy()
        cur = data
        for _ in range(n_iter):
            cur = diff_op.dot(cur)
            accum += cur
        return accum / (n_iter + 1)
    else:
        cur = data
        for _ in range(n_iter):
            cur = diff_op.dot(cur)
        return cur


def _ipf_scaling(
    X,
    target_row,
    target_col,
    n_iter=2,
    clip_min=0.3,
    clip_max=3.0,
):
    """
    Iterative Proportional Fitting (RAS) to align row‑ and column‑margins.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Matrix to be rescaled (non‑negative).
    target_row : np.ndarray, shape (n_cells,)
        Desired row sums (e.g. original library sizes).
    target_col : np.ndarray, shape (n_genes,)
        Desired column sums (e.g. original gene totals).
    n_iter : int, default 2
        Number of RAS iterations.
    clip_min, clip_max : float, default (0.3, 3.0)
        Limits for scaling factors to avoid extreme amplification.

    Returns
    -------
    np.ndarray, same shape as ``X`` (scaled in‑place and also returned).
    """
    X = X.copy()
    for _ in range(n_iter):
        # Row scaling
        row_sum = X.sum(axis=1)
        row_factor = np.divide(target_row, row_sum, out=np.ones_like(target_row), where=row_sum != 0)
        np.clip(row_factor, clip_min, clip_max, out=row_factor)
        X *= row_factor[:, None]

        # Column scaling
        col_sum = X.sum(axis=0)
        col_factor = np.divide(target_col, col_sum, out=np.ones_like(target_col), where=col_sum != 0)
        np.clip(col_factor, clip_min, clip_max, out=col_factor)
        X *= col_factor
    return X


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
    beta_shrink=0.05,
    shrink_thresh=0.8,
    blend_alpha=0.60,
    cumulative=False,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    # PCA‑augmentation
    pca_weight=0.20,
    pca_n_components=40,
    # IPF (optional – helps Poisson without hurting MSE)
    ipf_iters=2,
    ipf_clip_min=0.3,
    ipf_clip_max=3.0,
    # Anscombe offset (variance‑stabilising)
    anscombe_offset=3 / 8,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline with several proven refinements:

    * **Anscombe √‑transform** (instead of ``sqrt(x+0.5)``) – better variance
      stabilisation for Poisson data.
    * **Shorter diffusion walk** (default ``t=3``) and optional cumulative‑average.
    * **Weaker blending** (default ``blend_alpha=0.6``) – preserves more of the
      original signal.
    * **Low‑rank PCA augmentation** on the HVG sub‑matrix (default weight 0.2,
      40 components) – captures global structure missed by diffusion.
    * **Exact inverse transform** – restores the original count scale.
    * **Gene‑wise proportion rescaling** – crucial for the Poisson constraint.
    * **Optional IPF** (row‑/column‑margin fitting) – further reduces Poisson NLL.
    * **Conditional shrinkage** of very small values.

    The function returns a dense ``np.ndarray`` of the same shape as ``X``.
    All hyper‑parameters can be overridden via the arguments; any extra
    ``kwargs`` are ignored (kept for backward compatibility).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`. Reasonable defaults are
        chosen automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(6000, int(0.30 * n_genes))``.

    beta_shrink, shrink_thresh :
        Parameters for the conditional small‑value shrinkage (see
        ``_shrink_small_values_conditional``).

    blend_alpha : float in [0, 1] (default 0.60)
        Weight of the diffused matrix when blended with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).

    cumulative : bool, default False
        If ``True`` use the cumulative‑average diffusion; otherwise a single
        power diffusion ``Pᵗ`` is applied.

    gene_scaling, gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters for the gene‑wise proportion scaling step.

    pca_weight : float in [0, 1] (default 0.20)
        Fraction of the PCA‑reconstructed HVG signal that is mixed back into the
        blended diffusion matrix.  ``0`` disables the PCA augmentation.

    pca_n_components : int, default 40
        Number of singular vectors kept for the low‑rank reconstruction.

    ipf_iters, ipf_clip_min, ipf_clip_max :
        Controls the optional Iterative Proportional Fitting step that aligns
        both row‑ and column‑margins to the original counts.  Setting ``ipf_iters``
        to ``0`` skips this step (useful for speed).

    anscombe_offset : float, default 3/8
        Offset used in the variance‑stabilising square‑root transform.

    verbose : bool, default ``False``
        If set, prints progress information.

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
        knn = max(15, int(0.02 * n_cells))          # a reasonably dense neighbourhood
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 3                                          # shorter walk → less oversmoothing

    if decay is None:
        decay = 0.4

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.30 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    # sanity checks
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be between 0 and 1")
    if not (0.0 <= pca_weight <= 1.0):
        raise ValueError("pca_weight must be between 0 and 1")
    if pca_n_components < 0:
        raise ValueError("pca_n_components must be non‑negative")
    if ipf_iters < 0:
        raise ValueError("ipf_iters must be non‑negative")

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, decay={decay}, n_hvg={n_hvg}, "
              f"blend_alpha={blend_alpha}, cumulative={cumulative}, "
              f"pca_weight={pca_weight}, pca_n_components={pca_n_components}")

    # ------------------------------------------------------------------
    # 1️⃣  Anscombe variance‑stabilising transform (adds a small constant)
    # ------------------------------------------------------------------
    offset = float(anscombe_offset)
    X_sqrt = np.sqrt(X_arr + offset)          # √‑space, non‑negative

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    # Protect against empty cells
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # each row now sums to 1

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene (HVG) selection for the graph construction
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell affinity graph (graphtools)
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
    diff_op = graph.diff_op                 # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data (not just the HVGs)
    # ------------------------------------------------------------------
    diffused = _diffuse_power(X_norm, diff_op, t, cumulative)

    # ------------------------------------------------------------------
    # 6️⃣  Blend diffusion with raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
    else:
        blended = diffused

    # ------------------------------------------------------------------
    # 7️⃣  Optional PCA‑based low‑rank augmentation (on HVGs only)
    # ------------------------------------------------------------------
    if pca_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp = min(pca_n_components, max_possible)
        if n_comp > 0:
            if verbose:
                print("[magic_denoise] PCA reconstruction on", hvgs.size,
                      "HVGs with", n_comp, "components")
            pca_rec = _pca_reconstruct_hvg(X_norm, hvgs, n_comp, random_state=rnd)
            # Blend the reconstruction *only* for HVG columns
            blended[:, hvgs] = (1.0 - pca_weight) * blended[:, hvgs] + pca_weight * pca_rec
        else:
            if verbose:
                print("[magic_denoise] skipped PCA augmentation (n_comp=0)")

    # ------------------------------------------------------------------
    # 8️⃣  Exact inverse Anscombe transform (back to count‑scale)
    # ------------------------------------------------------------------
    # restore the original √‑scale magnitude using the per‑cell sqrt library size
    sqrt_est = blended * libsize_sqrt[:, None]          # (√‑space) restored
    # invert the sqrt transform
    data = np.square(sqrt_est) - offset
    # numerical safety – negative values can appear because of the subtraction
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise proportion scaling (keeps global gene distribution)
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] Applying gene‑wise proportion scaling")
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ------------------------------------------------------------------
    # 🔟  Optional IPF – align both cell‑ and gene‑totals to the originals
    # ------------------------------------------------------------------
    if ipf_iters > 0:
        if verbose:
            print("[magic_denoise] Running IPF (", ipf_iters, "iterations )")
        target_row = X_arr.sum(axis=1).astype(np.float64)
        target_col = X_arr.sum(axis=0).astype(np.float64)
        data = _ipf_scaling(
            data,
            target_row=target_row,
            target_col=target_col,
            n_iter=ipf_iters,
            clip_min=ipf_clip_min,
            clip_max=ipf_clip_max,
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Applying conditional shrinkage (β={:.3f}, thresh={:.2f})".format(
                beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Final safety – enforce non‑negativity (again)
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # ✅  Return dense denoised matrix
    # ------------------------------------------------------------------
    return data
