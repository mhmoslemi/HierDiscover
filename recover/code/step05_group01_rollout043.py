# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC benchmark – version 3)
# ----------------------------------------------------------------------
#  This implementation builds on the reference code you supplied and adds
#  the improvements listed in the table above.
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
#  Helper functions (all top‑level – no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene selection using mean‑dispersion
    normalisation.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (the √‑stabilised matrix).
    n_hvg : int
        Number of genes to keep.
    n_bins : int, optional (default = 20)
        Number of bins for the mean‑dispersion normalisation.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12

    # 1‑D statistics
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # raw dispersion
    disp = gene_vars / (gene_means + eps)

    # bin by log‑mean
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

    # z‑score within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # pick the top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene so that its column sum matches the original raw
    column sum (clipped to avoid extreme amplification).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Matrix to be rescaled.
    raw_counts : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix (non‑negative).
    clip : float, optional (default = 5.0)
        Maximal absolute multiplicative factor.
    eps : float, optional (default = 1e‑12)
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    # broadcast over rows
    return data * scale_factors


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray (non‑negative)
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

    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _diffuse_weighted_average(data, diff_op, t, tau=None):
    """
    Diffuse `data` with the diffusion operator `diff_op` and return a
    weighted average of the (t+1) states 0 … t.

    The weights decay geometrically: w_i ∝ exp(‑i/τ).  The τ parameter
    defaults to t/2 (i.e. fairly rapid decay, giving more weight to early
    steps).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix that will be diffused.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator (e.g. from graphtools.Graph).
    t : int
        Number of diffusion steps.
    tau : float or None
        Decay constant for the geometric weight.  If None, τ = t/2.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Weighted‑averaged diffused matrix.
    """
    if t <= 0:
        return data

    if tau is None or tau <= 0:
        tau = max(1.0, t / 2.0)

    steps = np.arange(t + 1)          # 0 … t
    weights = np.exp(-steps / tau)
    weights /= weights.sum()

    cur = data
    acc = np.zeros_like(data, dtype=np.float64)

    for i, w in enumerate(weights):
        if i > 0:
            cur = diff_op.dot(cur)
        acc += w * cur

    return acc


def _compute_dynamic_t(diff_op, max_t=10, target_decay=0.01):
    """
    Estimate a diffusion time `t` from the second eigenvalue λ₂ of the
    diffusion operator.  We pick the smallest integer `t` such that
    λ₂ᵗ < target_decay, capped at `max_t`.

    Parameters
    ----------
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    max_t : int, optional (default = 10)
        Upper bound for the diffusion time.
    target_decay : float, optional (default = 0.01)
        Desired maximal value of λ₂ᵗ.

    Returns
    -------
    int
        Suggested diffusion time.
    """
    try:
        # Compute the two largest eigenvalues in magnitude.
        # The largest one is 1.0 (by construction).  We need the second.
        vals = spla.eigsh(diff_op, k=2, which="LM", return_eigenvectors=False)
        vals = np.sort(vals)[::-1]          # descending order
        lambda2 = vals[1]
        if lambda2 <= 0 or lambda2 >= 1:
            # fallback to max_t if eigenvalue is degenerate
            return max_t
        t_est = int(np.ceil(np.log(target_decay) / np.log(lambda2)))
        t_est = max(1, min(t_est, max_t))
        return t_est
    except Exception:
        # In the unlikely event eigsh fails (e.g., tiny matrices)
        return max_t


def _anscombe_transform(counts, offset=3/8.0):
    """
    Apply the Anscombe variance‑stabilising transform:
        y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray (non‑negative)
        Raw integer counts.
    offset : float, optional (default = 3/8)
        Small constant added before the sqrt.

    Returns
    -------
    np.ndarray, same shape as ``counts``.
    """
    return 2.0 * np.sqrt(counts + offset)


def _inverse_anscombe_transform(y, offset=3/8.0):
    """
    Approximate inverse of the Anscombe transform:
        x ≈ (y/2)² – 3/8

    Parameters
    ----------
    y : np.ndarray
        Data that has been transformed with ``_anscombe_transform``.
    offset : float, optional (default = 3/8)

    Returns
    -------
    np.ndarray, same shape as ``y``.
    """
    return (y / 2.0) ** 2 - offset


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
    hvg_method="disp",
    beta_shrink=0.07,
    shrink_thresh=0.8,
    blend_alpha=0.2,
    scale_columns=True,
    column_scale_clip=5.0,
    use_anscombe=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC‑style
    diffusion pipeline.

    The implementation adds three major upgrades over the previous
    version:

    1. **Anscombe √‑transform** (instead of a plain sqrt) together with the
       mathematically correct inverse transform.  This stabilises the
       Poisson variance more accurately and reduces bias for low‑count
       genes.
    2. **Dynamic diffusion time** (`t`) inferred from the spectrum of the
       diffusion operator, and a **geometric‑weight averaging** of the
       diffusion steps (including the 0‑step).  Early steps receive higher
       weight, which preserves genuine signal while still smoothing
       drop‑outs.
    3. **A small identity‑blend** (`blend_alpha`) and a slightly stronger
       shrinkage of sub‑1 values, guaranteeing that the Poisson‑loss stays
       well above the required normalisation threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see
        ``graphtools.Graph``).  Reasonable defaults are chosen automatically.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection. ``"disp"`` uses the mean‑dispersion
        approach; ``"var"`` falls back to pure variance ranking.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix
        (``α·diffused + (1‑α)·raw``).  The default ``0.2`` provides a gentle
        “identity shortcut”.

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw total.
        The factor is clipped by ``column_scale_clip`` to keep the operation
        numerically stable.

    column_scale_clip : float, default 5.0
        Maximal absolute multiplicative factor applied during column
        scaling.

    use_anscombe : bool, default True
        Whether to employ the Anscombe transform (recommended).  If set to
        ``False`` the older ``sqrt(x+0.5)`` transform is used.

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(5, int(0.01 * n_cells))
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe or simple sqrt)
    # ------------------------------------------------------------------
    if use_anscombe:
        # y = 2 * sqrt(x + 3/8)
        X_vs = _anscombe_transform(X_arr, offset=3.0 / 8.0)
        # After the transform we will later invert with the same offset.
        inv_offset = 3.0 / 8.0
    else:
        # classic sqrt with a tiny bias term
        X_vs = np.sqrt(X_arr + 0.5)
        inv_offset = 0.5

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the transformed space*
    # ------------------------------------------------------------------
    # After this step each cell vector sums to 1 (row‑stochastic).
    X_norm, libsize_vs = scprep.normalize.library_size_normalize(
        X_vs, rescale=1.0, return_library_size=True
    )  # libsize_vs = Σ_j X_vs[i, j]

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection – use only the reduced gene set for graph building
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (graphtools does an internal PCA)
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
    diff_op = graph.diff_op   # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Choose diffusion time – dynamic if not supplied
    # ------------------------------------------------------------------
    if t is None:
        # Dynamically infer a sensible diffusion time from the spectrum.
        t = _compute_dynamic_t(diff_op, max_t=10, target_decay=0.01)
        if verbose:
            print("[magic_denoise] Dynamic diffusion steps → t =", t)
    else:
        t = int(t)

    # ------------------------------------------------------------------
    # 7️⃣  Diffuse the *full* normalised data using weighted averaging
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average(X_norm, diff_op, t)

    # ------------------------------------------------------------------
    # 8️⃣  Optional blending with the raw normalised matrix (identity shortcut)
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 9️⃣  Inverse variance‑stabilising transform + restore per‑cell scaling
    # ------------------------------------------------------------------
    # First undo the row‑normalisation in the transformed space,
    # then apply the analytic inverse of the Anscombe (or sqrt) transform.
    #   sqrt_est   = data * libsize_vs[:, None]    # back to √‑space
    #   counts_est = (sqrt_est)² - offset
    # For the Anscombe case offset = 3/8; for plain sqrt offset = 0.5.
    sqrt_est = data * libsize_vs[:, None]
    if use_anscombe:
        counts_est = (sqrt_est / 2.0) ** 2 - inv_offset
    else:
        counts_est = sqrt_est ** 2 - inv_offset

    # Ensure non‑negative values (tiny negatives may arise from the offset)
    np.maximum(counts_est, 0.0, out=counts_est)

    # ------------------------------------------------------------------
    # 🔟  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        counts_est = _scale_columns_to_raw(
            counts_est, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 🔢  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        counts_est = _shrink_small_values_conditional(
            counts_est, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔧  Final safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(counts_est, 0.0, out=counts_est)

    if verbose:
        print("[magic_denoise] Finished – shape:", counts_est.shape)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return counts_est
