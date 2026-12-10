# ----------------------------------------------------------------------
#  Improved MAGIC‑style diffusion denoiser with correct inverse transform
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
        Number of HVGs to keep.  ``None`` or a non‑positive value returns all.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # ``np.argpartition`` is O(n) and returns the indices of the *n_hvg*
    # largest variances (unsorted).  Sorting is not needed for downstream use.
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the cumulative‑average diffusion:

        (I + P + P² + … + Pⁿ) / (n+1)  @ data

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Input matrix (rows = cells).  Should be a dense ``float64`` array.
    diff_op : scipy.sparse matrix
        Row‑stochastic transition matrix (shape (n_cells, n_cells)).
    n_iter : int
        Number of diffusion steps to average over (``t`` in the original
        MAGIC formulation).

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        The cumulatively‑diffused matrix.
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (n_iter + 1)


def _pca_reconstruct_hvg(X_norm, hvgs, n_components, random_state):
    """
    Low‑rank reconstruction of the HVG sub‑matrix with a truncated SVD.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑space matrix.
    hvgs : np.ndarray of int
        Column indices of the selected HVGs.
    n_components : int
        Number of singular vectors to retain.
    random_state : np.random.RandomState
        Random state for reproducibility.

    Returns
    -------
    X_rec : np.ndarray, shape (n_cells, len(hvgs))
        Non‑negative low‑rank reconstruction of the HVG block.
    """
    if n_components <= 0 or hvgs.size == 0:
        return np.empty((X_norm.shape[0], 0), dtype=np.float64)

    X_hvg = X_norm[:, hvgs]

    U, S, VT = randomized_svd(
        X_hvg,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer="auto",
    )
    X_rec = (U @ np.diag(S) @ VT)
    np.maximum(X_rec, 0, out=X_rec)     # enforce non‑negativity
    return X_rec


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.5,
    clip_max=2.0,
):
    """
    Rescale every gene so that its global proportion matches the original data.

    The regularisation ``lam`` prevents division‑by‑zero and the clipping limits
    keep the scaling factors in a safe range (preventing extreme amplification).

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (still on the raw‑count scale).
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

    # keep larger non‑zero values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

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
    beta_shrink=0.07,
    shrink_thresh=1.0,
    blend_alpha=0.80,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=2.0,
    pca_weight=0.15,
    pca_n_components=30,
    sqrt_offset=0.5,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    pipeline with a **correct inverse sqrt‑transform** and tighter gene‑wise
    scaling.  The implementation follows the “reverse‑normalisation” principle
    (diffuse before re‑scaling) and is tuned for the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction parameters forwarded to :class:`graphtools.Graph`.
        Reasonable defaults are chosen automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(6000, int(0.30 * n_genes))``.

    beta_shrink, shrink_thresh :
        Parameters for the conditional small‑value shrinkage (see
        ``_shrink_small_values_conditional``).

    blend_alpha : float in [0, 1] (default = 0.80)
        Weight of the diffused matrix when blended with the raw normalised matrix:
        ``α * diffused + (1‑α) * raw``.  Larger values give stronger smoothing.

    cumulative : bool, default True
        If ``True`` use the cumulative‑average diffusion; otherwise a single
        diffusion of power ``t`` is applied.

    gene_scaling, gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters for the gene‑wise proportion scaling step.

    pca_weight : float in [0, 1] (default = 0.15)
        Fraction of the PCA‑reconstructed HVG signal that is mixed into the
        blended diffusion matrix.  ``0`` disables the PCA augmentation.

    pca_n_components : int, default 30
        Number of singular vectors kept for the low‑rank reconstruction.

    sqrt_offset : float, default = 0.5
        Offset added before the √‑transform (variance‑stabilising).  The same
        offset is subtracted after the inverse transform.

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
        knn = max(15, int(0.02 * n_cells))          # reasonable neighbourhood size
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 5                                         # slightly less smoothing than default 6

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
    if sqrt_offset < 0:
        raise ValueError("sqrt_offset must be non‑negative")

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, decay={decay}, n_hvg={n_hvg},"
              f" blend_alpha={blend_alpha}, pca_weight={pca_weight},"
              f" pca_n_components={pca_n_components}")

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (add offset to avoid sqrt(0))
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_offset)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (row‑sum → 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]      # each row now sums to 1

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
    # 6️⃣  Blend diffusion with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
    else:
        blended = diffused

    # ------------------------------------------------------------------
    # 7️⃣  Optional PCA‑based low‑rank augmentation (only on HVGs)
    # ------------------------------------------------------------------
    if pca_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp = min(pca_n_components, max_possible)
        if n_comp > 0:
            if verbose:
                print("[magic_denoise] performing PCA reconstruction on",
                      hvgs.size, "HVGs with", n_comp, "components")
            pca_rec = _pca_reconstruct_hvg(X_norm, hvgs, n_comp, random_state=rnd)
            blended[:, hvgs] = (
                (1.0 - pca_weight) * blended[:, hvgs] + pca_weight * pca_rec
            )
        elif verbose:
            print("[magic_denoise] skipped PCA reconstruction (n_comp=0)")

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform – **multiply before squaring** and subtract the offset
    # ------------------------------------------------------------------
    # undo per‑cell library normalisation in √‑space
    Y_hat = blended * libsize_sqrt[:, None]                # back to √‑counts
    data = np.square(Y_hat) - sqrt_offset                  # (sqrt(x+offset))² – offset = x
    # numerical safety – enforce non‑negativity (tiny negatives may appear after subtraction)
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 9️⃣  OPTIONAL: gene‑wise proportion scaling (keeps global gene distribution)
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
    # 🔢  Numerical safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # ✅  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
