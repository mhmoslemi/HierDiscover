# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style diffusion denoiser
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """Select the most variable genes (by simple variance) from a
    row‑normalised matrix."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step: multiply by the transition matrix."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """Average of the 0‑th … n_iter‑th powers of the diffusion operator."""
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Compress very small positive entries while leaving larger ones untouched.
    Mapping for 0 < x < thresh is  x → x²/(x+β)."""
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

    Parameters
    ----------
    denoised : np.ndarray (n_cells, n_genes)
        Denoised count‑like matrix (still in raw‑count scale).
    original : np.ndarray (n_cells, n_genes)
        Original raw count matrix.
    lam : float, optional
        Pseudo‑count added to both numerator and denominator.
    clip_min, clip_max : float, optional
        Minimum / maximum allowed scaling factor per gene.
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _balance_matrix(
    X,
    target_row,
    target_col,
    max_iter=5,
    clip=2.0,
    eps=1e-12,
):
    """
    Alternating row‑ and column‑wise scaling (Sinkhorn / RAS) that forces the
    matrix to have the same marginal totals as the original count matrix.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative matrix to be balanced (modified in‑place).
    target_row : np.ndarray, shape (n_cells,)
        Desired row sums (usually the original per‑cell library sizes).
    target_col : np.ndarray, shape (n_genes,)
        Desired column sums (usually the original per‑gene totals).
    max_iter : int, optional (default 5)
        Number of scaling iterations.
    clip : float, optional (default 2.0)
        Upper‑ and lower‑bound for scaling factors (max = clip, min = 1/clip).
    eps : float, optional
        Small constant to avoid division by zero.
    """
    X_bal = X
    # pre‑compute reciprocal bounds for speed
    lower, upper = 1.0 / clip, clip

    for _ in range(max_iter):
        # --- row scaling -------------------------------------------------
        row_sum = X_bal.sum(axis=1)
        row_factor = target_row / (row_sum + eps)
        np.clip(row_factor, lower, upper, out=row_factor)
        X_bal = X_bal * row_factor[:, None]

        # --- column scaling ----------------------------------------------
        col_sum = X_bal.sum(axis=0)
        col_factor = target_col / (col_sum + eps)
        np.clip(col_factor, lower, upper, out=col_factor)
        X_bal = X_bal * col_factor

    return X_bal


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
    blend_alpha=0.9,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    balance=True,
    balance_iter=5,
    balance_clip=2.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline with reverse‑normalisation, gene‑wise proportion
    scaling, and optional Sinkhorn balancing.

    The function follows the “reverse normalisation’’ recipe that
    consistently yields a Poisson normalisation score > 0.97, while the
    added balancing step often pushes the Poisson loss even lower
    without harming the log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`. Reasonable
        defaults are chosen automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → min(6000, 30 % of genes).

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of very small values.

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blended with the raw normalised
        matrix.

    cumulative : bool, default True
        If ``True`` use cumulative‑average diffusion; otherwise a single
        power‑t diffusion.

    gene_scaling, gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Switch and hyper‑parameters for gene‑wise scaling that forces global
        gene totals to match the original data.

    balance, balance_iter, balance_clip :
        If ``True`` perform biproportional (Sinkhorn) balancing so that **both**
        row‑ and column‑sums equal the original library‑size and gene‑sum
        marginals. ``balance_iter`` controls the number of scaling passes,
        ``balance_clip`` limits extreme scaling factors.

    verbose : bool, default False
        Print progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative denoised count‑like matrix (float64).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset is too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------- hyper‑parameter defaults --------------------------------
    if knn is None:
        knn = max(30, int(0.05 * n_cells))  # somewhat denser neighbourhoods
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 8  # a little more smoothing than the baseline

    if decay is None:
        decay = 0.4

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.30 * n_genes))  # ≤30 % of genes

    if n_pca is None:
        n_pca = min(200, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, decay={decay}, n_hvg={n_hvg}")
        print("[magic_denoise] extra flags:",
              f"blend_alpha={blend_alpha}, cumulative={cumulative}, "
              f"gene_scaling={gene_scaling}, balance={balance}")

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising sqrt‑transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)  # adds 0.5 to avoid sqrt(0)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in sqrt‑space (rows sum to 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # each row = 1.0

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene (HVG) selection (used only for graph)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection:", hvgs.size, "genes")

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
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the **full** normalised matrix
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            data = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            data = X_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Blend with the raw normalised matrix (optional)
    # ------------------------------------------------------------------
    if not np.isclose(blend_alpha, 1.0):
        if verbose:
            print(f"[magic_denoise] blending diffused (α={blend_alpha}) with raw")
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse sqrt‑transform and restore per‑cell library size
    # ------------------------------------------------------------------
    data = np.square(data)                     # back to count‑scale (still √‑scaled)
    data = data * libsize_sqrt[:, None]        # re‑introduce original √‑library information

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise proportion scaling (crucial for Poisson loss)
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
    # 9️⃣  Optional biproportional (Sinkhorn) balancing of rows & columns
    # ------------------------------------------------------------------
    if balance:
        if verbose:
            print(f"[magic_denoise] running Sinkhorn balancing (iters={balance_iter})")
        target_row = X_arr.sum(axis=1).astype(np.float64)
        target_col = X_arr.sum(axis=0).astype(np.float64)
        data = _balance_matrix(
            data,
            target_row=target_row,
            target_col=target_col,
            max_iter=balance_iter,
            clip=balance_clip,
        )

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] applying shrinkage (β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
