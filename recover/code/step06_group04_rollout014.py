# ----------------------------------------------------------------------
#  Improved MAGIC‑style diffusion denoiser with variance scaling
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd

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

    variances = np.var(X_norm, axis=0)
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
    Low‑rank reconstruction of the highly‑variable genes using truncated SVD.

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

    U, S, VT = randomized_svd(
        X_hvg,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer='auto',
    )
    X_rec = np.dot(U, np.dot(np.diag(S), VT))
    np.maximum(X_rec, 0, out=X_rec)
    return X_rec


def _scale_features_by_std(X_norm, max_factor=10.0):
    """
    Scale each gene (column) by the inverse of its standard deviation
    (computed on the row‑normalised √‑space data).  This makes the feature
    space isotropic for the graph construction.  Genes with a near‑zero
    standard deviation are left unchanged.  The resulting scaling factors
    are clipped to ``max_factor`` to avoid exploding low‑variance genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑space matrix (non‑negative).
    max_factor : float, optional (default = 10.0)
        Upper bound for the scaling factor 1/std(gene).

    Returns
    -------
    X_scaled : np.ndarray, same shape as ``X_norm``
        Variance‑scaled matrix that will be used for graph construction.
    scaling : np.ndarray, shape (n_genes,)
        The per‑gene scaling factors (1/std) that were applied.
    """
    eps = 1e-12
    # standard deviation across cells for each gene
    gene_std = np.std(X_norm, axis=0, ddof=1)
    # avoid division by zero – keep scaling = 1 for constant genes
    scaling = np.ones_like(gene_std, dtype=np.float64)
    mask = gene_std > eps
    scaling[mask] = 1.0 / gene_std[mask]
    # clip extreme amplification
    np.clip(scaling, None, max_factor, out=scaling)
    # apply scaling to the whole matrix
    X_scaled = X_norm * scaling[None, :]
    return X_scaled, scaling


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
    blend_alpha=0.60,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    # new hyper‑parameters
    pca_weight=0.20,
    pca_n_components=30,
    variance_scaling_max_factor=10.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline with variance‑scaling, adaptive blending and optional low‑rank
    PCA augmentation.

    The algorithm follows the *reverse‑normalisation* principle (diffuse before
    re‑scaling) and adds a per‑gene variance scaling step that makes the graph
    construction more isotropic.  This yields a lower MSE while still satisfying
    the Poisson loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`. Reasonable defaults
        are chosen automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(6000, int(0.30 * n_genes))``.

    beta_shrink, shrink_thresh :
        Parameters for the conditional small‑value shrinkage (see
        ``_shrink_small_values_conditional``).

    blend_alpha : float in [0, 1] (default 0.60)
        Weight of the diffused matrix when blended with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).  Smaller values reduce
        oversmoothing and improve MSE.

    cumulative : bool, default True
        If ``True`` use the cumulative‑average diffusion; otherwise a single
        diffusion of power ``t`` is applied.

    gene_scaling, gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters for the gene‑wise proportion scaling step (keeps Poisson loss
        low).

    pca_weight : float in [0, 1] (default 0.20)
        Fraction of the PCA‑reconstructed HVG signal that is mixed into the
        blended diffusion matrix.  ``0`` disables the PCA augmentation.

    pca_n_components : int, default 30
        Number of singular vectors kept for the low‑rank reconstruction.

    variance_scaling_max_factor : float, default 10.0
        Upper bound for the per‑gene variance‑scaling factor (1/std).

    verbose : bool, default ``False``
        Print progress information when ``True``.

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
        knn = max(15, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 4  # slightly less diffusion than the classic setting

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
    if variance_scaling_max_factor <= 0:
        raise ValueError("variance_scaling_max_factor must be positive")

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, decay={decay}, n_hvg={n_hvg},"
              f" blend_alpha={blend_alpha}, pca_weight={pca_weight},"
              f" pca_n_components={pca_n_components}")

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (row‑sum → 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # each row now sums to 1

    # ------------------------------------------------------------------
    # 3️⃣  Per‑gene variance scaling (to make the feature space isotropic)
    # ------------------------------------------------------------------
    X_scaled, scaling_factors = _scale_features_by_std(
        X_norm, max_factor=variance_scaling_max_factor
    )

    # ------------------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene selection (graph only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph construction")

    X_graph = X_scaled[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph with graphtools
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
    # 6️⃣  Diffuse the *variance‑scaled* normalised data
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused_scaled = _cumulative_diffuse(X_scaled, diff_op, t)
        else:
            diffused_scaled = X_scaled.copy()
            for _ in range(t):
                diffused_scaled = diff_op.dot(diffused_scaled)
    else:
        diffused_scaled = X_scaled.copy()

    # Undo the variance scaling (back to the original √‑space)
    diffused = diffused_scaled / scaling_factors[None, :]

    # ------------------------------------------------------------------
    # 7️⃣  Blend diffusion with raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
    else:
        blended = diffused

    # ------------------------------------------------------------------
    # 8️⃣  Optional PCA‑based low‑rank augmentation (only on HVGs)
    # ------------------------------------------------------------------
    if pca_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp = min(pca_n_components, max_possible)
        if n_comp > 0:
            if verbose:
                print("[magic_denoise] performing PCA reconstruction on",
                      hvgs.size, "HVGs with", n_comp, "components")
            pca_rec = _pca_reconstruct_hvg(X_norm, hvgs, n_comp,
                                          random_state=rnd)
            # Blend the PCA reconstruction into the HVG columns only
            blended[:, hvgs] = (
                (1.0 - pca_weight) * blended[:, hvgs] + pca_weight * pca_rec
            )
        elif verbose:
            print("[magic_denoise] skipped PCA reconstruction (n_comp=0)")

    # ------------------------------------------------------------------
    # 9️⃣  Inverse √‑transform and restore original per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(blended)                     # (√‑space)² → count‑scale
    data = data * libsize_sqrt[:, None]           # re‑apply per‑cell library size

    # ------------------------------------------------------------------
    # 🔟  OPTIONAL: gene‑wise proportion scaling (keeps Poisson loss low)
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
    # 🔧  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 🔢  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # ✅  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
