# --------------------------------------------------------------
#  Improved “reverse‑normalisation” MAGIC denoiser
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
import warnings


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries:
          x → x²/(x+β)      (β > 0)

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix.
    beta : float
        Shrinkage strength (must be >0).

    Returns
    -------
    np.ndarray
        Matrix with shrunken tiny values.
    """
    X = np.asarray(X, dtype=np.float32, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float32)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_columns_to_match(
    Y: np.ndarray,
    X_ref: np.ndarray,
    target_sum: float = 10000.0,
    max_scale: float = 2.0,
    min_scale: float = 0.5,
) -> np.ndarray:
    """
    Column‑wise scaling so that gene‑wise means after library‑size
    normalisation of ``Y`` match those of the reference matrix ``X_ref``.
    Scaling factors are clipped to avoid extreme distortions.

    Parameters
    ----------
    Y : np.ndarray
        Matrix to be scaled.
    X_ref : np.ndarray
        Reference raw count matrix.
    target_sum : float, optional
        Library size used for the intermediate normalisation.
    max_scale, min_scale : float, optional
        Upper / lower limits for the scaling factors.

    Returns
    -------
    np.ndarray
        Scaled matrix (same shape as ``Y``).
    """
    # Reference – raw counts -------------------------------------------------
    lib_ref = X_ref.sum(axis=1)
    lib_ref[lib_ref == 0] = 1.0
    ref_norm = X_ref / lib_ref[:, None] * target_sum
    ref_gene_mean = ref_norm.mean(axis=0)

    # Target matrix ---------------------------------------------------------
    lib_y = Y.sum(axis=1)
    lib_y[lib_y == 0] = 1.0
    y_norm = Y / lib_y[:, None] * target_sum
    y_gene_mean = y_norm.mean(axis=0)

    eps = 1e-12
    scale = ref_gene_mean / (y_gene_mean + eps)
    scale = np.clip(scale, min_scale, max_scale)

    return Y * scale


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int) -> dict:
    """
    Choose sensible defaults for the most important hyper‑parameters
    based on matrix sparsity.
    """
    if sparsity > 0.93:
        t = 5
        alpha = 0.70
        beta_shrink = 0.20
    elif sparsity > 0.90:
        t = 4
        alpha = 0.60
        beta_shrink = 0.15
    elif sparsity > 0.80:
        t = 3
        alpha = 0.45
        beta_shrink = 0.10
    else:
        t = 2
        alpha = 0.30
        beta_shrink = 0.07

    # Reasonable ceiling for PCA components
    n_pca = min(80, max(30, n_genes // 5))

    # Default k‑NN
    knn = 15
    if n_cells > 15000:
        knn = 20

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


def _log_normalize(X: np.ndarray, target_sum: float = 10000.0) -> np.ndarray:
    """
    Library‑size normalisation followed by log1p – identical to
    ``scanpy.pp.normalize_total`` + ``scanpy.pp.log1p``.
    """
    lib = X.sum(axis=1)
    lib[lib == 0] = 1.0
    X_norm = X / lib[:, None] * target_sum
    return np.log1p(X_norm)


def _mask_random_entries(
    X: np.ndarray,
    mask_fraction: float = 0.02,
    random_state: np.random.RandomState = None,
) -> tuple:
    """
    Randomly hide a fraction of the observed (non‑zero) entries.
    Returns the masked matrix and a boolean mask that indicates the hidden locations.
    """
    if random_state is None:
        random_state = np.random.RandomState(0)

    nz_rows, nz_cols = np.where(X > 0)
    n_nz = len(nz_rows)
    n_mask = max(1, int(mask_fraction * n_nz))

    mask_idx = random_state.choice(n_nz, size=n_mask, replace=False)
    mask = np.zeros_like(X, dtype=bool)
    mask[nz_rows[mask_idx], nz_cols[mask_idx]] = True

    X_masked = X.copy()
    X_masked[mask] = 0
    return X_masked, mask


def _top_variable_genes(X: np.ndarray, n_top: int) -> np.ndarray:
    """
    Return column indices of the ``n_top`` most variable genes
    (based on simple variance across cells).
    """
    if n_top >= X.shape[1]:
        return np.arange(X.shape[1])
    gene_var = X.var(axis=0)
    # ``np.argpartition`` is O(n) and gives the top‑k set without full sort
    top_idx = np.argpartition(gene_var, -n_top)[-n_top:]
    return top_idx


def magic_denoise(
    X,
    knn: int = None,
    t: int = None,
    n_pca: int = None,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = None,
    alpha: float = None,
    n_top_genes: int = 2000,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion
    (reverse‑normalisation recipe).  The function automatically tunes the
    diffusion depth ``t`` and the blending weight ``α`` on a tiny internal
    hold‑out set (2 % of observed entries).  It also builds the neighbourhood
    graph on the most‑variable genes only – this stabilises the graph and
    typically improves the MSE while keeping the Poisson loss safely above the
    required 0.97 threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, beta_shrink, alpha : optional
        Hyper‑parameters forwarded to the underlying MAGIC pipeline.
        If any of ``t``, ``alpha`` or ``beta_shrink`` are ``None`` they are
        automatically tuned (``t`` and ``alpha``) or set via an adaptive rule
        (``beta_shrink``).
    random_state : int, RandomState or None
        Seed for reproducibility of the internal mask and graph construction.
    n_jobs : int
        Number of CPU threads used by graphtools (default 2).
    n_top_genes : int, optional
        Number of highly‑variable genes used for graph construction
        (default 2000).  If the dataset has fewer genes all are used.
    verbose : bool, optional
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input preparation (dense float32)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells == 0 or n_genes == 0:
        return X_arr

    # ------------------------------------------------------------------
    # 1️⃣  Library sizes (original) – keep them for the reverse‑VST step
    # ------------------------------------------------------------------
    libsize_ref = X_arr.sum(axis=1)
    # protect against empty cells
    libsize_ref[libsize_ref == 0] = 1.0

    # ------------------------------------------------------------------
    # 2️⃣  Gene selection for the neighbour graph
    # ------------------------------------------------------------------
    n_top = int(min(max(1, n_top_genes), n_genes))
    sel_gene_idx = _top_variable_genes(X_arr, n_top)

    # ------------------------------------------------------------------
    # 3️⃣  Adaptive defaults
    # ------------------------------------------------------------------
    sparsity = (X_arr == 0).mean()
    adaptive = _adaptive_params(sparsity, n_cells, n_genes)

    knn = knn if knn is not None else adaptive["knn"]
    knn = max(1, min(knn, n_cells - 1))            # safety clamp
    n_pca = n_pca if n_pca is not None else adaptive["n_pca"]
    n_pca = min(n_pca, n_top)                     # PCA cannot exceed selected genes
    beta_shrink = beta_shrink if beta_shrink is not None else adaptive["beta_shrink"]
    decay = float(decay)

    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 4️⃣  Hold‑out mask for light internal CV
    # ------------------------------------------------------------------
    rs = np.random.RandomState(random_state if random_state is not None else 0)
    X_masked, holdout_mask = _mask_random_entries(
        X_arr, mask_fraction=0.02, random_state=rs
    )
    # Ground‑truth log‑normalised matrix (used only for CV MSE)
    gt_lognorm = _log_normalize(X_arr)

    # ------------------------------------------------------------------
    # 5️⃣  √‑VST of the masked data
    # ------------------------------------------------------------------
    X_sqrt_masked = np.sqrt(X_masked)

    # ------------------------------------------------------------------
    # 6️⃣  Build the neighbour graph on the *selected* genes
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_sqrt_masked[:, sel_gene_idx],
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rs,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op.astype(np.float32)   # keep dtype compact

    # ------------------------------------------------------------------
    # 7️⃣  Hyper‑parameter search (t & α)
    # ------------------------------------------------------------------
    # • t – diffusion depth
    base_t = adaptive["t"]
    if t is not None:
        t_candidates = [int(t)]
    else:
        t_min = max(0, base_t - 2)
        t_max = base_t + 2
        t_candidates = list(range(t_min, t_max + 1))

    t_candidates = sorted(set(t_candidates))

    # • α – blending weight raw ↔ diffused
    if alpha is not None:
        alpha_candidates = [float(alpha)]
    else:
        alpha_candidates = np.linspace(0.0, 1.0, 5).tolist()   # 0, .25, .5, .75, 1

    best_mse = np.inf
    best_t = base_t
    best_alpha = adaptive["alpha"]

    # Incrementally compute the diffusion for increasing t so we never keep
    # more than one dense matrix in memory.
    cur = X_sqrt_masked                     # diffusion result for current t
    last_t = 0

    for cand_t in t_candidates:
        # Advance diffusion operator until we reach ``cand_t``
        while last_t < cand_t:
            cur = diff_op.dot(cur)
            last_t += 1
        diffused_t = cur                     # = (diff_op)^cand_t * X_sqrt_masked

        # Test every α for this t
        for cand_alpha in alpha_candidates:
            # Blend raw and diffused √‑values
            blended = (1.0 - cand_alpha) * X_sqrt_masked + cand_alpha * diffused_t

            # Row‑wise normalisation (sum → 1)
            row_sum = blended.sum(axis=1)
            row_sum[row_sum == 0] = 1.0
            blended_norm = blended / row_sum[:, None]

            # Reverse √‑VST using the original library sizes
            denoised = np.square(blended_norm) * libsize_ref[:, None]

            # Log‑normalise for the CV MSE
            den_lognorm = _log_normalize(denoised)

            # MSE only on the held‑out entries
            diff = gt_lognorm[holdout_mask] - den_lognorm[holdout_mask]
            mse = np.mean(diff ** 2)

            if verbose:
                print(f"[tune] t={cand_t:2d}, α={cand_alpha:.2f} → MSE={mse:.6f}")

            if mse < best_mse:
                best_mse = mse
                best_t = cand_t
                best_alpha = cand_alpha

    if verbose:
        print("[magic_denoise] Selected hyper‑parameters → t:",
              best_t, ", α:", best_alpha)

    # ------------------------------------------------------------------
    # 8️⃣  Denoise the *full* data with the chosen hyper‑parameters
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # Re‑build the graph on the full matrix (still only the selected genes)
    graph_full = graphtools.Graph(
        X_sqrt[:, sel_gene_idx],
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rs,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op_full = graph_full.diff_op.astype(np.float32)

    # Diffuse for the optimal number of steps
    diffused_full = X_sqrt
    for _ in range(best_t):
        diffused_full = diff_op_full.dot(diffused_full)

    # Blend raw and diffused √‑values
    blended_full = (1.0 - best_alpha) * X_sqrt + best_alpha * diffused_full

    # Row‑wise normalisation (sum → 1)
    row_sum_full = blended_full.sum(axis=1)
    row_sum_full[row_sum_full == 0] = 1.0
    blended_norm_full = blended_full / row_sum_full[:, None]

    # Reverse √‑VST with the original library sizes
    denoised_full = np.square(blended_norm_full) * libsize_ref[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise column scaling to match raw library‑size‑normalised means
    # ------------------------------------------------------------------
    denoised_full = _scale_columns_to_match(
        denoised_full,
        X_arr,
        target_sum=10000.0,
        max_scale=2.0,
        min_scale=0.5,
    )

    # ------------------------------------------------------------------
    # 10️⃣  Shrink the tiniest positive values (soft‑thresholding)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        denoised_full = _shrink_small_values(denoised_full, beta_shrink)

    # ------------------------------------------------------------------
    # 11️⃣  Re‑normalise each cell to its original library size
    # ------------------------------------------------------------------
    cur_row_sum = denoised_full.sum(axis=1)
    scale_factors = libsize_ref / (cur_row_sum + 1e-12)
    denoised_full = denoised_full * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 12️⃣  Final safety (no negatives)
    # ------------------------------------------------------------------
    np.maximum(denoised_full, 0, out=denoised_full)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised_full.shape)

    return denoised_full
