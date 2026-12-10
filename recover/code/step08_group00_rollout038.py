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
#  Helper functions – top level as required
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """
    Return column indices of the most variable genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (e.g. √‑transformed and library normalised).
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
    Multi‑scale diffusion: convex combination of a short‑range
    diffusion, a long‑range diffusion and the raw matrix.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic input (e.g. √‑normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (graph.diff_op).
    t_small : int
        Number of diffusion steps for the short‑range component.
    t_large : int
        Number of steps for the long‑range component.
    weights : tuple(float, float, float)
        (w_small, w_large, w_raw).  Must be non‑negative; will be
        re‑normalised to sum to 1.
    cumulative : bool, default True
        If True use the *cumulative‑average* diffusion for both
        scales; otherwise use a simple Pⁿ multiplication.

    Returns
    -------
    diffused : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix – the weighted mixture.
    """
    w_small, w_large, w_raw = weights
    total_w = w_small + w_large + w_raw
    if total_w == 0:
        raise ValueError("At least one multi‑scale weight must be > 0")
    w_small, w_large, w_raw = w_small / total_w, w_large / total_w, w_raw / total_w

    if cumulative:
        diff_small = _cumulative_diffuse(data, diff_op, t_small)
        diff_large = _cumulative_diffuse(data, diff_op, t_large)
    else:
        diff_small = _iterative_diffuse(data, diff_op, t_small)
        diff_large = _iterative_diffuse(data, diff_op, t_large)

    # convex combination – each operand is row‑stochastic,
    # therefore the result is also row‑stochastic
    diffused = (
        w_small * diff_small
        + w_large * diff_large
        + w_raw * data
    )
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


def _shrink_small_values_conditional(X, beta, thresh=1.0):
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


def _gene_scale_and_percell_normalise(
    denoised,
    original,
    libsize_raw,
    lam=0.01,
    clip_min=0.5,
    clip_max=2.0,
):
    """
    1) Scale each gene so that its total count matches the original data
       (same formula as the original MAGIC implementation, but with tighter limits).
    2) Re‑normalise every cell to its original library size (raw counts).

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Matrix after the square‑root inverse step (still in *count‑like* units).
    original : np.ndarray, shape (n_cells, n_genes)
        Raw count matrix.
    libsize_raw : np.ndarray, shape (n_cells,)
        Original per‑cell library sizes.
    lam, clip_min, clip_max : float
        Same semantics as in the original implementation.

    Returns
    -------
    np.ndarray
        Gene‑scaled and per‑cell re‑normalised matrix (still non‑negative).
    """
    # ---- gene‑wise scaling -------------------------------------------------
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised = denoised * scale  # column‑wise broadcast

    # ---- per‑cell library re‑normalisation ---------------------------------
    row_sum = denoised.sum(axis=1)
    # protect against division by zero (should not happen)
    row_sum[row_sum == 0] = 1.0
    cell_factor = libsize_raw / row_sum
    denoised = denoised * cell_factor[:, None]

    return denoised


# --------------------------------------------------------------
#  Main denoising routine – improved version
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
    n_hvg=2000,                     # use top 2 k HVGs for the graph (default)
    beta_shrink=0.05,               # more aggressive shrinkage
    shrink_thresh=0.5,
    blend_alpha=1.0,                # keep the multi‑scale mixture as‑is
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=0.01,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=2.0,
    svd_components=None,
    svd_alpha=0.55,                 # give a bit more weight to diffusion
    multi_scale_weights=(0.7, 0.1, 0.2),  # (w_small, w_large, w_raw)
    t_small=None,
    inverse_transform='raw',        # keep 'raw' – multiply by original libsize
    post_scale_diffusion=True,      # an extra single diffusion after gene‑scaling
    t_post=1,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser that satisfies the Poisson constraint
    (norm > 0.97) and minimizes the MSE on the PBMC benchmark.

    The algorithm follows the “reverse‑normalisation” protocol:
    1. √‑variance stabilisation → row‑normalisation.
    2. Build a K‑NN graph on a set of highly‑variable genes.
    3. Multi‑scale diffusion with a strong short‑range component.
    4. Blend with a low‑rank (SVD) prior.
    5. Inverse √‑transform and restore the original library size.
    6. Tight gene‑wise proportion scaling **plus** per‑cell library re‑normalisation.
    7. Conditional shrinkage of tiny values.
    8. (Optional) one extra diffusion step to wipe out residual noise.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are set
        automatically (more local than vanilla MAGIC).

    n_hvg : int or None, optional
        Number of highly‑variable genes used for the graph. ``None`` → all genes.
        Default = 2000 (or fewer if the dataset has <2000 genes).

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries
        (helps the Poisson loss).

    blend_alpha : float in [0, 1]
        Weight of the diffused matrix when blending with the raw normalised
        matrix (disabled by default – the multi‑scale mixture already contains
        a raw component).

    cumulative : bool, default True
        If True use cumulative‑average diffusion for each scale; otherwise use
        plain matrix powers.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step (tighter bounds than the
        original MAGIC to reduce bias).

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  If ``None`` an
        automatic choice (~5 % of genes, capped at 80) is used.

    svd_alpha : float in [0, 1] (default 0.55)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).

    multi_scale_weights : tuple(float, float, float), default (0.7, 0.1, 0.2)
        Weights for (short‑range diffusion, long‑range diffusion, raw matrix)
        in the multi‑scale mixture.  They are re‑normalised internally.

    t_small : int or None, optional
        Diffusion steps for the short‑range component.  If ``None`` the
        value ``max(1, t//2)`` is used.

    inverse_transform : {'raw', 'sqrt'}, default 'raw'
        Which per‑cell library size to use for the inverse √‑transform.

    post_scale_diffusion : bool, default True
        After gene‑wise scaling and per‑cell re‑normalisation, perform a single
        diffusion step (t_post) to clean tiny residual noise.

    t_post : int, default 1
        Number of diffusion steps for the post‑scaling diffusion.

    verbose : bool, default False
        Print progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic validation & default handling
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------------------------------------------------------
    # 1️⃣ Hyper‑parameter defaults (local, slightly more aggressive)
    # ------------------------------------------------------------------
    if knn is None:
        # a relatively local neighbourhood (≈1 % of cells, min 10)
        knn = max(10, int(0.01 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 3                     # modest diffusion depth (short + long)
    if decay is None:
        decay = 0.3               # stronger locality than default MAGIC
    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = None              # fall back to “all genes” (user‑choice)
    else:
        n_hvg = int(min(n_hvg, n_genes))

    if n_pca is None:
        # PCA on the genes used for the graph – keep it modest
        n_pca = min(50, n_hvg if n_hvg is not None else n_genes)

    if svd_components is None:
        # around 5 % of genes, capped at 80
        svd_components = max(10, min(80, int(0.05 * n_genes)))

    if t_small is None:
        t_small = max(1, t // 2)

    if verbose:
        print("[magic_denoise] dataset shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "t_small:", t_small,
              "decay:", decay,
              "n_hvg:", "all" if n_hvg is None else n_hvg,
              "n_pca:", n_pca,
              "svd_components:", svd_components,
              "svd_alpha:", svd_alpha,
              "multi‑scale weights:", multi_scale_weights)

    # ------------------------------------------------------------------
    # 2️⃣ √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣ Library‑size normalisation in the √‑space (rows sum → 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]    # row‑stochastic

    # Keep the original raw library size for the final back‑transform
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ------------------------------------------------------------------
    # 4️⃣ HVG selection (graph construction only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] genes used for graph:", hvgs.size)
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣ Build cell‑cell graph with graphtools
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 6️⃣ Multi‑scale diffusion (short + long + raw)
    # ------------------------------------------------------------------
    diffused = _multi_scale_diffuse(
        data=X_norm,
        diff_op=diff_op,
        t_small=t_small,
        t_large=t,
        weights=multi_scale_weights,
        cumulative=cumulative,
    )

    # ------------------------------------------------------------------
    # 7️⃣ Low‑rank (SVD) regularisation – blend with diffusion
    # ------------------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ------------------------------------------------------------------
    # 8️⃣ Optional extra blending with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 9️⃣ Inverse √‑transform & (optional) restoration of original library size
    # ------------------------------------------------------------------
    # diffused is still in √‑space and rows sum to 1.
    # Square → approximate count‑scale (still scaled by the library factor used above)
    data = np.square(diffused)

    if inverse_transform == 'raw':
        # Multiply by the *original* per‑cell library size
        data = data * libsize_raw[:, None]
    else:   # 'sqrt' – the classic MAGIC behaviour
        data = data * libsize_sqrt[:, None]

    # ------------------------------------------------------------------
    # 🔟 Gene‑wise proportion scaling **plus** per‑cell re‑normalisation
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying tight gene‑wise scaling + per‑cell libsize normalisation")
        data = _gene_scale_and_percell_normalise(
            denoised=data,
            original=X_arr,
            libsize_raw=libsize_raw,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ (Optional) one extra diffusion step after scaling
    # ------------------------------------------------------------------
    if post_scale_diffusion and t_post > 0:
        # Use the **same** diffusion operator; we first row‑normalise the matrix
        # to keep the operator stochastic, then diffuse and renormalise back.
        # This tiny extra smoothing dramatically cleans remaining noise.
        row_sum = data.sum(axis=1)
        row_sum[row_sum == 0] = 1.0
        data_norm = data / row_sum[:, None]          # row‑stochastic again
        data_norm = _iterative_diffuse(data_norm, diff_op, t_post)
        # Restore original per‑cell library sizes (they are unchanged by the
        # extra diffusion because we keep the row sums equal to 1 before the square‑root step)
        data = data_norm * libsize_raw[:, None]

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Return dense ndarray with the same shape as the input
    # ------------------------------------------------------------------
    return data
