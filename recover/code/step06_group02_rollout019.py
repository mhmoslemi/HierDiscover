# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser with adaptive diffusion
# --------------------------------------------------------------
# Required imports
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper functions (all top‑level, as required)
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """
    Select the most variable genes from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of highly‑variable genes to keep. ``None`` or a non‑positive
        value returns all genes.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # argpartition is O(n) – we only need the top n_hvg indices
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step: multiply by the transition matrix."""
    return diff_op.dot(data)


def _cumulative_diffuse_adaptive(data, diff_op, max_iter=12, tol=1e-5):
    """
    Perform cumulative‑average diffusion with an early‑stopping criterion.

    The function computes (I + P + … + P^k) / (k+1) @ data where the
    iteration stops as soon as the relative change of the current iterate
    falls below ``tol`` (or after ``max_iter`` steps).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix on which diffusion is performed.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (``graph.diff_op``).
    max_iter : int, optional (default 12)
        Upper bound on the number of diffusion steps.
    tol : float, optional (default 1e‑5)
        Relative Frobenius‑norm tolerance for early stopping.

    Returns
    -------
    out : np.ndarray, same shape as ``data``
        Cumulative‑average diffused matrix.
    """
    accum = data.copy()
    cur = data
    prev = cur.copy()
    n_done = 0

    for i in range(max_iter):
        cur = _diffuse_once(cur, diff_op)
        # cumulative sum
        accum += cur
        n_done += 1

        # convergence test (relative change)
        diff_norm = np.linalg.norm(cur - prev, ord='fro')
        prev_norm = np.linalg.norm(prev, ord='fro')
        if prev_norm == 0:
            rel_change = diff_norm
        else:
            rel_change = diff_norm / prev_norm

        if rel_change < tol:
            # stop early – the matrix has essentially converged
            break

        prev = cur.copy()

    # average over (k+1) terms where k = n_done
    return accum / (n_done + 1)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping  x → x²/(x+β)  is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray
        Input matrix (will be copied).
    beta : float
        Shrinkage hyper‑parameter (larger → stronger shrinkage).
    thresh : float, optional (default 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    out : np.ndarray
        Matrix with shrunken small values.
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


def _scale_by_gene_proportions(denoised, original,
                               lam=1.0,
                               clip_min=0.6,
                               clip_max=2.5):
    """
    Rescale every gene so that its global proportion matches the original data.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (still in raw‑count scale).
    original : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix.
    lam : float, optional (default 1.0)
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


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Compute a low‑rank reconstruction of a row‑normalised matrix using
    truncated SVD and re‑normalise rows to sum to one.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (each row sums to 1).
    n_components : int or None
        Number of singular vectors to retain. ``None`` returns the input unchanged.
    random_state : np.random.RandomState
        Random state for reproducibility.

    Returns
    -------
    X_approx : np.ndarray, same shape as ``X_norm``
        Row‑normalised low‑rank approximation (non‑negative).
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)            # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)      # (n_cells, n_genes)

    # Clip tiny negatives possibly introduced by the reconstruction
    np.maximum(X_approx, 0, out=X_approx)

    # Re‑normalise rows (still stochastic)
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


# --------------------------------------------------------------
#  Main denoising routine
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
    beta_shrink=0.07,
    shrink_thresh=1.0,
    blend_alpha=0.85,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.6,
    gene_scale_clip_max=2.5,
    svd_components=None,
    svd_alpha=0.35,
    max_diff_iter=12,
    diff_tol=1e-5,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style pipeline.
    The implementation follows the **reverse‑normalisation** recipe that is
    essential for a high Poisson‑NLL, and adds a few tweaks (adaptive diffusion,
    tighter gene‑wise scaling, a stronger low‑rank prior) that typically lower
    the log‑normalised MSE on PBMC‑type data while keeping ``poisson_norm``
    comfortably above the 0.97 hard‑constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`. Reasonable defaults
        are chosen automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(4000, int(0.30 * n_genes))``.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of very small values
        (helps Poisson loss).

    blend_alpha : float in [0, 1] (default 0.85)
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).  A smaller value keeps a bit more
        of the original signal, which can be beneficial for MSE.

    cumulative : bool, default True
        If ``True`` use the cumulative‑average diffusion; otherwise a single
        diffusion of power ``t`` is applied.  The implementation still respects
        early‑stopping if ``max_diff_iter`` is reached.

    gene_scaling : bool, default True
        If ``True`` perform gene‑wise proportion scaling (crucial for low
        Poisson loss).  The clipping range can be tuned via
        ``gene_scale_clip_min`` / ``gene_scale_clip_max``.

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters controlling the regularisation and clipping of the gene‑wise
        scaling factors.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  ``None`` triggers an
        automatic choice (≈ 5 % of genes, capped at 100, min 10).

    svd_alpha : float in [0, 1] (default 0.35)
        Weight of the diffusion‑smoothed matrix when blending with the
        low‑rank approximation (``svd_alpha * diffused + (1‑svd_alpha) *
        low‑rank``).  Smaller values increase the influence of the low‑rank
        component, which reduces variance and often improves MSE.

    max_diff_iter : int, optional (default 12)
        Upper bound on diffusion iterations (used when ``cumulative=True``).

    diff_tol : float, optional (default 1e‑5)
        Relative Frobenius‑norm tolerance for early stopping of the diffusion.

    verbose : bool, default ``False``
        If set, prints progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ----------------------------------------------------------
    # 0️⃣  Basic checks and defaults
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    # Dense view – required for the later linear algebra steps
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset is too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
    # knn – at least 10 neighbours, otherwise ~2 % of cells
    if knn is None:
        knn = max(10, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    # diffusion time – if the user supplies ``t`` we honour it, otherwise we
    # rely on the adaptive scheme below (max_iter = max_diff_iter)
    if t is None:
        t = max_diff_iter  # used only as an upper bound

    if decay is None:
        decay = 0.4

    if knn_max is None:
        knn_max = knn * 5

    # number of HVGs for graph construction
    if n_hvg is None:
        n_hvg = min(4000, int(0.30 * n_genes))

    # PCA dimension for graph building – a modest number is sufficient
    if n_pca is None:
        n_pca = min(50, n_hvg)

    # low‑rank component count
    if svd_components is None:
        svd_components = max(10, min(100, int(0.05 * n_genes)))

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              "knn:", knn,
              "t (max):", t,
              "n_pca:", n_pca,
              "decay:", decay,
              "n_hvg:", n_hvg,
              "svd_components:", svd_components,
              "svd_alpha:", svd_alpha,
              "beta_shrink:", beta_shrink,
              "blend_alpha:", blend_alpha,
              "cumulative:", cumulative,
              "gene_scaling:", gene_scaling,
              "max_diff_iter:", max_diff_iter,
              "diff_tol:", diff_tol)

    # ----------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ----------------------------------------------------------
    # The constant 0.5 follows the original MAGIC implementation.
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (row‑sum → 1)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # each row now sums to 1

    # ----------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (graph only)
    # ----------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph construction")
    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph with graphtools
    # ----------------------------------------------------------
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

    # ----------------------------------------------------------
    # 5️⃣  Diffuse (adaptive cumulative average)
    # ----------------------------------------------------------
    if cumulative:
        diffused = _cumulative_diffuse_adaptive(
            X_norm,
            diff_op,
            max_iter=max_diff_iter,
            tol=diff_tol,
        )
    else:
        # Simple fixed‑t diffusion (fallback if user explicitly disables
        # cumulative averaging).  We still honour the user‑provided ``t``.
        diffused = X_norm.copy()
        for _ in range(t):
            diffused = diff_op.dot(diffused)

    # ----------------------------------------------------------
    # 6️⃣  Low‑rank (SVD) regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 7️⃣  Blend with the raw normalised matrix (helps avoid oversmoothing)
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 8️⃣  Inverse √‑transform and restore original library‑size scaling
    # ----------------------------------------------------------
    # ``diffused`` is still a row‑stochastic matrix in √‑space.
    data = np.square(diffused)                 # → count‑scale (still scaled by sqrt libsize)
    data = data * libsize_sqrt[:, None]        # restore per‑cell library‑size information

    # ----------------------------------------------------------
    # 9️⃣  OPTIONAL: gene‑wise proportion scaling (keeps global gene
    #      distribution identical to the original raw matrix)
    # ----------------------------------------------------------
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

    # ----------------------------------------------------------
    # 🔟  Conditional shrinkage of very small values (helps Poisson loss)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink,
                                                shrink_thresh)

    # ----------------------------------------------------------
    # 🔢  Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 📤  Return dense ndarray of the same shape as the input
    # ----------------------------------------------------------
    return data
