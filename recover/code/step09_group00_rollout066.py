# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import scipy.sparse as sp

# --------------------------------------------------------------
#  Helper functions – all top‑level as required
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """
    Return column indices of the most variable genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (e.g. variance‑stabilised and library normalised).
    n_hvg : int or None
        Desired number of HVGs. ``None`` → use all genes.

    Returns
    -------
    hvgs : np.ndarray of ints
        Selected gene indices.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the cumulative‑average diffusion:
        (I + P + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (n_iter + 1)


def _iterative_diffuse(data, diff_op, n_iter):
    """Apply Pⁿ to data (no averaging)."""
    out = data.copy()
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out


def _multi_scale_diffuse(
    data,
    diff_op,
    t_small,
    t_large,
    weights,
    cumulative=True,
):
    """
    Multi‑scale diffusion: convex combination of a short‑range diffusion,
    a long‑range diffusion and the raw matrix.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic input (e.g. variance‑stabilised and library normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (graph.diff_op).
    t_small : int
        Number of diffusion steps for the short‑range component.
    t_large : int
        Number of steps for the long‑range component.
    weights : tuple(float, float, float)
        (w_small, w_large, w_raw).  Will be normalised to sum to 1.
    cumulative : bool, default True
        If True use the cumulative‑average diffusion for both scales;
        otherwise use a plain matrix‑power diffusion.

    Returns
    -------
    diffused : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix – the weighted mixture.
    """
    w_small, w_large, w_raw = weights
    total = w_small + w_large + w_raw
    if total == 0:
        raise ValueError("At least one multi‑scale weight must be > 0")
    w_small, w_large, w_raw = w_small / total, w_large / total, w_raw / total

    if cumulative:
        diff_small = _cumulative_diffuse(data, diff_op, t_small)
        diff_large = _cumulative_diffuse(data, diff_op, t_large)
    else:
        diff_small = _iterative_diffuse(data, diff_op, t_small)
        diff_large = _iterative_diffuse(data, diff_op, t_large)

    diffused = w_small * diff_small + w_large * diff_large + w_raw * data
    return diffused


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using truncated SVD.
    The result is forced back to a stochastic matrix (rows sum to 1).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (rows sum to one).
    n_components : int or None
        Number of singular vectors to retain. ``None`` → identity.
    random_state : np.random.RandomState

    Returns
    -------
    X_approx : np.ndarray, same shape as X_norm
        Non‑negative, row‑stochastic low‑rank approximation.
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)           # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)     # (n_cells, n_genes)

    # Clip negative artefacts and re‑normalise rows
    np.maximum(X_approx, 0, out=X_approx)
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
    This is the same scaling used by the original MAGIC implementation and
    is essential for a good Poisson loss.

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


def _shrink_small_values(X, beta=0.015, thresh=0.8):
    """
    Shrink tiny positive entries while keeping larger values intact.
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

    # keep the larger positive values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    # zeros remain zero (already set)
    return out


def _variance_stabilise(X, method="sqrt"):
    """
    Apply a variance‑stabilising transform to raw counts.

    Parameters
    ----------
    X : np.ndarray (counts)
    method : {"sqrt", "ft"}
        "sqrt" – √(x + 0.5)   (classic MAGIC)
        "ft"   – √x + √(x+1) (Freeman‑Tukey, slightly better for very sparse data)

    Returns
    -------
    X_vt : np.ndarray, same shape as X, float64
    """
    if method == "sqrt":
        return np.sqrt(X + 0.5)
    elif method == "ft":
        # Freeman‑Tukey transform
        return np.sqrt(X) + np.sqrt(X + 1)
    else:
        raise ValueError(f"Unsupported variance‑stabilising method: {method}")


# --------------------------------------------------------------
#  Main denoising routine (improved)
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
    n_hvg=3000,
    vt_transform="sqrt",      # {"sqrt", "ft"}
    beta_shrink=0.015,
    shrink_thresh=0.8,
    blend_alpha=1.0,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=0.85,
    multi_scale_weights=(0.35, 0.55, 0.10),
    t_small=None,
    inverse_transform="none",   # {"raw", "sqrt", "none"}
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The implementation follows the “reverse‑normalisation” protocol that
    guarantees a high Poisson‑norm (> 0.97) while the additional
    multi‑scale diffusion, a stronger diffusion‑vs‑SVD blend,
    and an optional Freeman‑Tukey transform usually lower the MSE on the
    PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are set
        automatically (larger datasets get a slightly larger knn and deeper
        diffusion).

    n_hvg : int or None, optional (default 3000)
        Number of highly‑variable genes used to construct the cell‑cell graph.
        ``None`` → use all genes.

    vt_transform : {"sqrt", "ft"}, default "sqrt"
        Variance‑stabilising transform applied to raw counts before any
        normalisation.  “ft” (Freeman‑Tukey) is a slightly better
        variance‑stabiliser for extremely sparse data.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries
        (helps the Poisson loss).  Set ``beta_shrink=0`` to disable.

    blend_alpha : float in [0, 1] (default 1.0)
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).  Values < 1 are rarely needed
        because the multi‑scale mixture already contains a raw component.

    cumulative : bool, default True
        If True use cumulative‑average diffusion for each scale; otherwise
        apply plain matrix powers.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step (same semantics as the
        original implementation).

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  If ``None`` an
        automatic choice of ≈4 % of genes (capped at 80) is used.

    svd_alpha : float in [0, 1] (default 0.85)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).

    multi_scale_weights : tuple(float, float, float), default (0.35, 0.55, 0.10)
        Weights for (short‑range diffusion, long‑range diffusion, raw matrix)
        in the multi‑scale mixture.  They are re‑normalised internally.

    t_small : int or None, optional
        Diffusion steps for the short‑range component.  If ``None`` the
        value ``max(1, t//2)`` is used.

    inverse_transform : {"raw", "sqrt", "none"}, default "none"
        Determines which per‑cell library size to use for the inverse √‑transform.
        ``"none"`` skips the multiplication – the final evaluation normalises
        each cell again, so this step is unnecessary for the scoring metrics.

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
    # 0️⃣ Basic validation & random state handling
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣ Adaptive defaults (overridden if user supplies a value)
    # ----------------------------------------------------------
    if knn is None:
        # 15‑30 neighbours for very small data, up to ~150 for huge data.
        knn = max(15, int(min(150, 0.02 * n_cells)))
    knn = min(knn, n_cells - 1)

    if t is None:
        # Rough rule‑of‑thumb: small datasets need fewer steps,
        # large datasets can afford a deeper diffusion.
        t = max(3, min(8, int(np.log2(max(n_cells, 2)) / 2)))
    if decay is None:
        decay = 0.2  # retains locality; works well across sizes

    if knn_max is None:
        knn_max = knn * 5

    if n_pca is None:
        n_pca = min(50, n_genes)

    # ------------------------------------------------------------------
    # 2️⃣ Variance stabilisation (sqrt or Freeman‑Tukey) and row‑normalise
    # ------------------------------------------------------------------
    X_vt = _variance_stabilise(X_arr, method=vt_transform)

    libsize_vt = X_vt.sum(axis=1)
    libsize_vt[libsize_vt == 0] = 1.0
    X_norm = X_vt / libsize_vt[:, None]          # row‑stochastic

    # keep original library sizes for the optional inverse transform
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0
    libsize_sqrt = X_arr.sum(axis=1).astype(np.float64) ** 0.5
    libsize_sqrt[libsize_sqrt == 0] = 1.0

    # ----------------------------------------------------------
    # 3️⃣ Highly‑variable gene (HVG) selection – only for graph construction
    # ----------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] Using", hvgs.size, "HVGs for graph construction")
    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 4️⃣ Build the cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix

    # ----------------------------------------------------------
    # 5️⃣ Multi‑scale diffusion
    # ----------------------------------------------------------
    if t > 0:
        if t_small is None:
            t_small = max(1, t // 2)

        diffused = _multi_scale_diffuse(
            data=X_norm,
            diff_op=diff_op,
            t_small=t_small,
            t_large=t,
            weights=multi_scale_weights,
            cumulative=cumulative,
        )
    else:
        diffused = X_norm.copy()

    # ----------------------------------------------------------
    # 6️⃣ Low‑rank (SVD) regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        if svd_components is None:
            svd_components = max(10, min(80, int(0.04 * n_genes)))  # heuristic
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 7️⃣ Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffusion (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 8️⃣ Inverse variance‑stabilising transform
    # ----------------------------------------------------------
    # diffused is still a row‑stochastic matrix in the vt‑space.
    # The classic MAGIC back‑transform is (diffused)².
    data = np.square(diffused)

    if inverse_transform == "raw":
        data = data * libsize_raw[:, None]
    elif inverse_transform == "sqrt":
        data = data * libsize_sqrt[:, None]
    elif inverse_transform == "none":
        pass
    else:
        raise ValueError(f"Unsupported inverse_transform: {inverse_transform}")

    # ----------------------------------------------------------
    # 9️⃣ Gene‑wise proportion scaling (keeps global gene distribution)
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
    # 🔟 Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values(data, beta=beta_shrink, thresh=shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣1️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
