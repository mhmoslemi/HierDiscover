# ----------------------------------------------------------------------
#  Improved MAGIC‑style diffusion denoiser with gene‑wise adaptive blending
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd

# ----------------------------------------------------------------------
#  Helper functions (top‑level – same as in the reference implementation)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Select the most variable genes from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep.  ``None`` or a non‑positive value returns all.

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
        # nothing to do – return an empty array with the correct shape
        return np.empty((X_norm.shape[0], 0), dtype=np.float64)

    X_hvg = X_norm[:, hvgs]

    # randomized SVD is fast for moderate rank
    U, S, VT = randomized_svd(
        X_hvg,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer='auto',
    )
    # reconstruction
    X_rec = np.dot(U, np.dot(np.diag(S), VT))
    # enforce non‑negativity (tiny negative artefacts from the SVD)
    np.maximum(X_rec, 0, out=X_rec)
    return X_rec


# ----------------------------------------------------------------------
#  Main denoising routine – gene‑wise adaptive blending added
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
    blend_alpha=0.75,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    # ----- new hyper‑parameters ------------------------------------------------
    per_gene_weight=True,
    weight_method="linear",               # "linear" (default) – can be extended later
    weight_scale=None,                    # optional scaling for non‑linear methods
    pca_weight=0.12,
    pca_n_components=30,
    # -------------------------------------------------------------------------
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline with **gene‑wise adaptive blending**.

    The algorithm follows the *reverse‑normalisation* principle (diffuse before
    re‑scaling).  In addition to the standard diffusion and optional PCA‑augmentation,
    each gene receives its own blending factor that depends on its mean expression
    in the √‑normalised space.  Low‑expressed genes are smoothed more aggressively,
    high‑expressed genes are left almost untouched – this considerably lowers the
    MSE after downstream log‑normalisation while keeping the Poisson loss well
    under the required threshold.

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
        Parameters for the conditional small‑value shrinkage
        (see ``_shrink_small_values_conditional``).

    blend_alpha : float in [0, 1] (default 0.75)
        Global weight of the diffused matrix when blended with the raw
        normalised matrix.  The actual per‑gene weight is
        ``blend_alpha * w_gene`` where ``w_gene`` is computed below.

    cumulative : bool, default True
        If ``True`` use the cumulative‑average diffusion; otherwise a single
        diffusion of power ``t`` is applied.

    gene_scaling, gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters for the gene‑wise proportion scaling step.

    per_gene_weight : bool, default True
        Enable the gene‑wise adaptive blending.  If ``False`` the routine falls
        back to the original global ``blend_alpha`` blending.

    weight_method : str, default "linear"
        Currently only ``"linear"`` is implemented – the weight for gene *g* is
        ``1 - mean_g / max_mean``.  Future extensions (e.g. exponential) can be
        added without breaking the API.

    weight_scale : float or None
        Unused for the linear method – kept for API compatibility.

    pca_weight : float in [0, 1] (default 0.12)
        Fraction of the PCA‑reconstructed HVG signal that is mixed into the
        blended diffusion matrix.  ``0`` disables the PCA augmentation.

    pca_n_components : int, default 30
        Number of singular vectors kept for the low‑rank reconstruction.  The
        actual number is capped by the data dimensions.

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
        knn = max(15, int(0.02 * n_cells))          # enough neighbours
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 6

    if decay is None:
        decay = 0.4

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.30 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    # sanity on new parameters
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be between 0 and 1")
    if not (0.0 <= pca_weight <= 1.0):
        raise ValueError("pca_weight must be between 0 and 1")
    if pca_n_components < 0:
        raise ValueError("pca_n_components must be non‑negative")
    if per_gene_weight and weight_method not in {"linear"}:
        raise ValueError(f"Unsupported weight_method: {weight_method}")

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, decay={decay}, "
              f"n_hvg={n_hvg}, blend_alpha={blend_alpha}, "
              f"per_gene_weight={per_gene_weight}, weight_method={weight_method}, "
              f"pca_weight={pca_weight}, pca_n_components={pca_n_components}")

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (row‑sum → 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # each row now sums to 1.0

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (graph only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph construction")

    X_graph = X_norm[:, hvgs]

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
    diff_op = graph.diff_op                 # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data (not only the HVGs)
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
    # 6️⃣  Gene‑wise adaptive blending of raw and diffused matrices
    # ------------------------------------------------------------------
    if per_gene_weight:
        # compute a per‑gene weight that is high for low‑expressed genes
        # Linear scheme: w_g = 1 - mean_g / max_mean
        gene_means = X_norm.mean(axis=0)          # shape (n_genes,)
        max_mean = gene_means.max()
        if max_mean == 0:
            w_gene = np.ones_like(gene_means)
        else:
            w_gene = 1.0 - gene_means / max_mean
        # Clip to [0,1] – numerical safety
        np.clip(w_gene, 0.0, 1.0, out=w_gene)

        # Global blend_alpha scales the overall amount of diffusion
        diff_weight = blend_alpha * w_gene[None, :]      # (1, n_genes)
        raw_weight = 1.0 - diff_weight

        blended = diffused * diff_weight + X_norm * raw_weight
    else:
        # fall back to the original uniform blending
        if blend_alpha < 1.0:
            blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
        else:
            blended = diffused

    # ------------------------------------------------------------------
    # 7️⃣  Optional PCA‑based low‑rank augmentation (only on HVGs)
    # ------------------------------------------------------------------
    if pca_weight > 0.0 and hvgs.size > 0:
        # Determine a safe number of components (cannot exceed dimensions)
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp = min(pca_n_components, max_possible)
        if n_comp > 0:
            if verbose:
                print("[magic_denoise] performing PCA reconstruction on",
                      hvgs.size, "HVGs with", n_comp, "components")
            pca_rec = _pca_reconstruct_hvg(X_norm, hvgs, n_comp, random_state=rnd)
            # Mix the PCA reconstruction into the blended matrix for HVGs only
            blended[:, hvgs] = (
                (1.0 - pca_weight) * blended[:, hvgs] + pca_weight * pca_rec
            )
        else:
            if verbose:
                print("[magic_denoise] skipped PCA reconstruction (n_comp=0)")

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform and restore original per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(blended)                     # (√‑space)² → count‑scale
    data = data * libsize_sqrt[:, None]           # re‑apply per‑cell library size

    # ------------------------------------------------------------------
    # 9️⃣  OPTIONAL: gene‑wise proportion scaling (keeps global gene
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
    # 🔟  Conditional shrinkage of very small values (helps Poisson loss)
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
