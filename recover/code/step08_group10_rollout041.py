# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper functions – top‑level as required
# --------------------------------------------------------------

def _select_hvg_dispersion(X_counts, n_hvg=None, min_mean=0.1):
    """
    Select highly‑variable genes using a dispersion (variance/mean) metric
    computed on log‑normalised CPM values.  Genes with a very low mean are
    filtered out before ranking – this usually improves the neighbour graph.

    Parameters
    ----------
    X_counts : np.ndarray, shape (n_cells, n_genes)
        Raw integer count matrix.
    n_hvg : int or None
        Number of genes to keep.  ``None`` → keep all genes.
    min_mean : float
        Minimum mean (on log‑CPM) for a gene to be considered for HVG selection.

    Returns
    -------
    hvgs : np.ndarray of ints
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_counts.shape[1]:
        return np.arange(X_counts.shape[1])

    # 1) library‑size normalisation to 10 000 CPM
    libsize = X_counts.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    X_cpm = X_counts / libsize * 1e4

    # 2) log1p transform
    X_log = np.log1p(X_cpm)

    # 3) gene‑wise statistics
    gene_mean = np.mean(X_log, axis=0)
    gene_var = np.var(X_log, axis=0, ddof=1)

    # 4) filter low‑mean genes first
    mask_mean = gene_mean > min_mean
    if np.sum(mask_mean) == 0:
        # nothing passes the filter – fall back to all genes
        mask_mean = np.ones_like(gene_mean, dtype=bool)

    # 5) dispersion
    eps = np.finfo(np.float64).eps
    dispersion = gene_var / (gene_mean + eps)

    # 6) pick top‑n by dispersion among the filtered genes
    disp_filtered = dispersion[mask_mean]
    idx_filtered = np.where(mask_mean)[0]

    if disp_filtered.shape[0] <= n_hvg:
        hvgs = idx_filtered
    else:
        top_idx = np.argpartition(-disp_filtered, n_hvg - 1)[:n_hvg]
        hvgs = idx_filtered[top_idx]

    return hvgs


def _anscombe_transform(X):
    """
    Anscombe variance‑stabilising transform for Poisson data:
        y = 2·√(x + 3/8)
    """
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe_transform(Y):
    """
    Inverse of the Anscombe transform:
        x = (y / 2)² – 3/8
    Result is clipped at zero.
    """
    inv = (Y / 2.0) ** 2 - 3.0 / 8.0
    np.maximum(inv, 0.0, out=inv)
    return inv


def _diffuse_once(data, diff_op):
    """One diffusion step: data ← P @ data."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the cumulative‑average diffusion
        (I + P + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using truncated SVD.
    The result is forced back to a stochastic matrix (rows sum to 1).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (rows sum to one).
    n_components : int or None
        Number of singular vectors to retain.
    random_state : np.random.RandomState

    Returns
    -------
    X_approx : np.ndarray, same shape as X_norm
        Non‑negative, row‑stochastic low‑rank approximation.
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
    )
    low = svd.fit_transform(X_norm)           # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)     # (n_cells, n_genes)

    # Clip negatives that may appear due to numerical error
    np.maximum(X_approx, 0, out=X_approx)

    # Re‑normalise rows to sum to one
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.2,
    clip_max=5.0,
):
    """
    Rescale each gene so that its global proportion matches the original data.
    The same scaling used by the original MAGIC implementation – essential for
    a good Poisson loss.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised matrix (still in count‑like units).
    original : np.ndarray, shape (n_cells, n_genes)
        Raw count matrix.
    lam : float, default 1.0
        Pseudocount added to numerator/denominator for numerical stability.
    clip_min, clip_max : float
        Bounds on the per‑gene scaling factor.

    Returns
    -------
    denoised : np.ndarray
        Scaled version (modified in‑place and also returned).
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _shrink_small_values_conditional(X, beta, thresh=0.5):
    """
    Shrink tiny positive entries while keeping larger values untouched.
    Mapping for 0 < x < `thresh`:
        x → x² / (x + β)
    Zero stays zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger positive values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    # zeros remain zero
    return out


def _dropout_weighted_blend(diffused, raw_norm, dropout, base_alpha):
    """
    Blend the diffused matrix with the raw normalised matrix using a per‑gene
    weight that depends on the dropout rate of each gene.

    For a gene with dropout = 0 → weight = base_alpha (default 0.70);
    for dropout = 1 → weight = 1.0 (fully diffused).  The weight therefore
    lies in [base_alpha, 1].

    Parameters
    ----------
    diffused : np.ndarray, (n_cells, n_genes)
        Matrix after diffusion (row‑stochastic, transform‑space).
    raw_norm : np.ndarray, same shape
        Row‑normalised transform‑space representation of the raw counts.
    dropout : np.ndarray, shape (n_genes,)
        Fraction of zero entries per gene in the original count matrix.
    base_alpha : float in [0, 1]
        Global baseline blending factor (the original MAGIC default).

    Returns
    -------
    blended : np.ndarray, same shape as diffused
        Per‑gene weighted blend.
    """
    per_alpha = base_alpha + (1.0 - base_alpha) * dropout
    per_alpha = np.clip(per_alpha, base_alpha, 1.0)
    return per_alpha[None, :] * diffused + (1.0 - per_alpha)[None, :] * raw_norm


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
    min_hvg_mean=0.1,
    beta_shrink=0.10,
    shrink_thresh=0.5,
    blend_alpha=0.70,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=0.55,
    dropout_blend=True,
    use_anscombe=True,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    This version adds a few modest changes that have been found to lower
    the MSE while still comfortably satisfying the Poisson‑norm constraint:

    *   optional Anscombe VST (default) – more accurate variance stabilisation
    *   low‑mean gene filtering before HVG selection
    *   a few extra diffusion steps (t = 5) and cumulative averaging
    *   slightly stronger low‑rank SVD regularisation
    *   per‑gene dropout‑aware blending with a lower baseline weight
    *   more aggressive shrinkage of tiny values (β = 0.10, threshold = 0.5)

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`.  Reasonable defaults
        are chosen automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes for graph construction.  ``None`` → use
        all genes (the HVG selector will keep the most informative ones).

    min_hvg_mean : float, optional (default 0.1)
        Minimum mean (log‑CPM) for a gene to be considered for HVG selection.
        Low‑expressed genes are discarded before ranking – this yields a cleaner
        neighbour graph.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of very small positive entries
        (helps the Poisson loss).

    blend_alpha : float in [0, 1] (default 0.70)
        Baseline weight of the diffused matrix when blending with the raw
        normalised matrix.  The final blend becomes gene‑specific if
        ``dropout_blend=True``.

    cumulative : bool, default True
        Use cumulative‑average diffusion (more stable) instead of plain matrix
        powers.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  If ``None`` a
        heuristic of ≈4 % of genes (capped at 80, at least 10) is used.

    svd_alpha : float in [0, 1] (default 0.55)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).

    dropout_blend : bool, default True
        If True, perform the per‑gene dropout‑aware blending described above.

    use_anscombe : bool, default True
        Apply the Anscombe VST (recommended).  If ``False`` the original
        sqrt(x + 0.5) transform is used.

    verbose : bool, default False
        Print progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ----------------------------------------------------------
    # 0️⃣ Basic validation & defaults
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣ Hyper‑parameter defaults
    # ----------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.02 * n_cells))        # modest neighbour count
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 5                                      # a few more diffusion steps

    if decay is None:
        decay = 0.3

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = None                               # sentinel – use all genes in selector

    if n_pca is None:
        n_pca = min(80, n_genes)

    if svd_components is None:
        svd_components = max(10, min(80, int(0.04 * n_genes)))

    if verbose:
        print("[magic_denoise] dataset shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", "all" if n_hvg is None else n_hvg,
              "min_hvg_mean:", min_hvg_mean,
              "n_pca:", n_pca,
              "svd_components:", svd_components,
              "svd_alpha:", svd_alpha,
              "blend_alpha:", blend_alpha,
              "use_anscombe:", use_anscombe,
              "dropout_blend:", dropout_blend)

    # ----------------------------------------------------------
    # 2️⃣ Transform (Anscombe or √) – variance stabilisation
    # ----------------------------------------------------------
    if use_anscombe:
        X_trans = _anscombe_transform(X_arr)
    else:
        X_trans = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣ Library‑size normalisation *in the transform space*
    # ----------------------------------------------------------
    libsize_trans = X_trans.sum(axis=1)
    libsize_trans[libsize_trans == 0] = 1.0
    X_norm = X_trans / libsize_trans[:, None]          # row‑stochastic

    # ----------------------------------------------------------
    # 4️⃣ HVG selection (dispersion‑based) – only for graph construction
    # ----------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_arr, n_hvg=n_hvg, min_mean=min_hvg_mean)
    if verbose:
        print("[magic_denoise] HVG selection – using", hvgs.size, "genes for the graph")
    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 5️⃣ Build cell‑cell graph with graphtools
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
    diff_op = graph.diff_op          # row‑stochastic transition matrix (sparse)

    # ----------------------------------------------------------
    # 6️⃣ Diffuse the *full* normalised matrix
    # ----------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_norm.copy()

    # ----------------------------------------------------------
    # 7️⃣ Low‑rank (SVD) regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 8️⃣ Dropout‑aware per‑gene blending
    # ----------------------------------------------------------
    if dropout_blend:
        dropout = np.mean(X_arr == 0, axis=0, dtype=np.float64)   # per‑gene dropout
        diffused = _dropout_weighted_blend(
            diffused=diffused,
            raw_norm=X_norm,
            dropout=dropout,
            base_alpha=blend_alpha,
        )
    else:
        if blend_alpha < 1.0:
            diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣ Inverse transform & restore original per‑cell library size
    # ----------------------------------------------------------
    # Re‑inject the original total (in transform space)
    back_trans = diffused * libsize_trans[:, None]

    if use_anscombe:
        data = _inverse_anscombe_transform(back_trans)
    else:
        data = np.square(back_trans)          # √‑space inverse

    # ----------------------------------------------------------
    # 🔟 Gene‑wise proportion scaling (keeps global gene distribution)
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
    # 1️⃣1️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
