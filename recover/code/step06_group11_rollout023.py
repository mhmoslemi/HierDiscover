# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
import warnings


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress tiny positive entries:
        x  →  x² / (x + β)      (β > 0)

    Parameters
    ----------
    X : np.ndarray, non‑negative
        Input matrix.
    beta : float
        Shrinkage strength (β > 0).

    Returns
    -------
    np.ndarray
        Matrix with very small values pushed toward zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _log_normalize(X: np.ndarray, target_sum: float = 10000.0) -> np.ndarray:
    """
    Library‑size normalisation followed by log1p – identical to
    ``scanpy.pp.normalize_total`` + ``scanpy.pp.log1p``.

    Parameters
    ----------
    X : np.ndarray
        Raw (or denoised) counts.
    target_sum : float, optional
        Library size after normalisation.

    Returns
    -------
    np.ndarray
        Log‑normalised matrix.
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

    Returns
    -------
    X_masked : np.ndarray
        Copy of ``X`` with the selected non‑zero entries set to zero.
    mask : np.ndarray (bool)
        ``True`` where an entry was masked.
    """
    if random_state is None:
        random_state = np.random.RandomState(0)

    nz_rows, nz_cols = np.where(X > 0)
    n_nz = len(nz_rows)
    n_mask = max(1, int(mask_fraction * n_nz))

    mask_indices = random_state.choice(n_nz, size=n_mask, replace=False)
    mask = np.zeros_like(X, dtype=bool)
    mask[nz_rows[mask_indices], nz_cols[mask_indices]] = True

    X_masked = X.copy()
    X_masked[mask] = 0
    return X_masked, mask


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int) -> dict:
    """
    Roughly tune the most influential hyper‑parameters from the
    global sparsity of the matrix.
    """
    # diffusion depth (t)
    if sparsity > 0.93:
        t = 5
    elif sparsity > 0.90:
        t = 4
    elif sparsity > 0.80:
        t = 3
    else:
        t = 2

    # blending weight α (fraction of diffused signal)
    if sparsity > 0.93:
        alpha = 0.70
    elif sparsity > 0.90:
        alpha = 0.60
    elif sparsity > 0.80:
        alpha = 0.45
    else:
        alpha = 0.30

    # shrinkage β
    if sparsity > 0.93:
        beta_shrink = 0.20
    elif sparsity > 0.90:
        beta_shrink = 0.15
    elif sparsity > 0.80:
        beta_shrink = 0.10
    else:
        beta_shrink = 0.07

    # number of PCA components (capped)
    n_pca = min(80, max(30, n_genes // 5))

    # k‑NN
    knn = 15
    if n_cells > 15000:
        knn = 20

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


def _iterative_gene_scaling(
    Y: np.ndarray,
    X_ref: np.ndarray,
    target_sum: float = 10000.0,
    n_iter: int = 2,
    min_scale: float = 0.2,
    max_scale: float = 5.0,
) -> np.ndarray:
    """
    Align the gene‑wise means of ``Y`` to those of ``X_ref`` after
    library‑size normalisation.  The operation is repeated ``n_iter``
    times; each iteration re‑computes the scaling factors.
    """
    # reference gene means (once)
    lib_ref = X_ref.sum(axis=1)
    lib_ref[lib_ref == 0] = 1.0
    X_ref_norm = X_ref / lib_ref[:, None] * target_sum
    ref_gene_mean = X_ref_norm.mean(axis=0)

    Y_scaled = Y
    eps = 1e-12
    for _ in range(n_iter):
        lib_y = Y_scaled.sum(axis=1)
        lib_y[lib_y == 0] = 1.0
        Y_norm = Y_scaled / lib_y[:, None] * target_sum
        y_gene_mean = Y_norm.mean(axis=0)

        scale = ref_gene_mean / (y_gene_mean + eps)
        scale = np.clip(scale, min_scale, max_scale)
        Y_scaled = Y_scaled * scale
    return Y_scaled


def magic_denoise(
    X,
    knn: int = None,
    t: int = None,
    n_pca: int = None,
    solver: str = "exact",        # kept for API compatibility
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = None,
    alpha: float = None,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion
    while respecting the “reverse‑normalisation” recipe that gives a
    high Poisson score.  The function automatically (lightly) tunes the
    diffusion depth ``t`` and the blending weight ``α`` on a tiny
    internal hold‑out set (2 % of observed entries).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, beta_shrink, alpha : optional
        Hyper‑parameters for the underlying diffusion.  If ``None`` they
        are chosen adaptively (see ``_adaptive_params``).  ``t`` and
        ``alpha`` are additionally tuned on a hold‑out set.
    random_state : int, ``np.random.RandomState`` or ``None``
        Seed for reproducibility.
    n_jobs : int
        Number of threads for graph construction.
    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Normalise input & compute basic statistics
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    sparsity = (X_arr == 0).mean()
    if verbose:
        print("[magic_denoise] shape =", X_arr.shape, "sparsity =", sparsity)

    adaptive = _adaptive_params(sparsity, n_cells, n_genes)

    knn = knn if knn is not None else adaptive["knn"]
    n_pca = n_pca if n_pca is not None else adaptive["n_pca"]
    beta_shrink = beta_shrink if beta_shrink is not None else adaptive["beta_shrink"]
    decay = float(decay)

    # reproducible RNG
    rs = np.random.RandomState(random_state if random_state is not None else 0)

    # ------------------------------------------------------------------
    # 1️⃣  Hold‑out mask (2 % of observed entries) for light CV
    # ------------------------------------------------------------------
    X_masked, holdout_mask = _mask_random_entries(
        X_arr, mask_fraction=0.02, random_state=rs
    )
    gt_lognorm = _log_normalize(X_arr)          # ground‑truth (log‑normalised)

    # ------------------------------------------------------------------
    # 2️⃣  Build neighbour graph on √‑VST of the masked data
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    X_sqrt_masked = np.sqrt(X_masked)

    graph_masked = graphtools.Graph(
        X_sqrt_masked,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rs,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph_masked.diff_op  # row‑stochastic sparse matrix

    # ------------------------------------------------------------------
    # 3️⃣  Hyper‑parameter grids
    # ------------------------------------------------------------------
    default_t = adaptive["t"]
    # explore a slightly larger window
    t_candidates = sorted(set([
        max(0, default_t - 2),
        max(0, default_t - 1),
        default_t,
        default_t + 1,
        default_t + 2,
    ]))
    t_max = max(t_candidates)

    # pre‑compute diffusion results for all t up to t_max
    diffusion_steps = [X_sqrt_masked]          # t = 0
    cur = X_sqrt_masked
    for _ in range(1, t_max + 1):
        cur = diff_op.dot(cur)
        diffusion_steps.append(cur)

    # α grid (if user did not set a fixed value)
    if alpha is None:
        alpha_candidates = np.linspace(0.0, 1.0, 5)  # 0, .25, .5, .75, 1
    else:
        alpha_candidates = [float(alpha)]

    # ------------------------------------------------------------------
    # 4️⃣  Light internal CV – pick (t, α) with lowest MSE on hold‑out
    # ------------------------------------------------------------------
    libsize_ref = X_arr.sum(axis=1)   # original library sizes (row sums)

    best_mse = np.inf
    best_t = default_t
    best_alpha = adaptive["alpha"]

    for cand_t in t_candidates:
        diffused_sqrt = diffusion_steps[cand_t]   # already diffused for this t
        for cand_alpha in alpha_candidates:
            # blend raw √ values and the diffused version
            blended = (1.0 - cand_alpha) * X_sqrt_masked + cand_alpha * diffused_sqrt

            # row‑wise normalisation (sum → 1)
            row_sum = blended.sum(axis=1)
            row_sum[row_sum == 0] = 1.0
            blended_norm = blended / row_sum[:, None]

            # reverse the √‑VST using the original library sizes
            denoised = np.square(blended_norm) * libsize_ref[:, None]

            # iterative gene‑wise scaling (2 iterations, generous clip)
            denoised = _iterative_gene_scaling(
                denoised,
                X_arr,
                target_sum=10000.0,
                n_iter=2,
                min_scale=0.2,
                max_scale=5.0,
            )

            # shrink tiny positive entries
            denoised = _shrink_small_values(denoised, beta_shrink)

            # log‑normalise for MSE comparison
            den_lognorm = _log_normalize(denoised)

            # MSE on the held‑out entries (identical to the official metric)
            diff = gt_lognorm[holdout_mask] - den_lognorm[holdout_mask]
            mse = np.mean(diff ** 2)

            if verbose:
                print(
                    f"[tune] t={cand_t:2d}, α={cand_alpha:.2f} → MSE={mse:.6f}"
                )
            if mse < best_mse:
                best_mse = mse
                best_t = cand_t
                best_alpha = cand_alpha

    if verbose:
        print(
            f"[magic_denoise] selected hyper‑parameters → t={best_t}, α={best_alpha:.2f}, "
            f"hold‑out MSE={best_mse:.6f}"
        )

    # ------------------------------------------------------------------
    # 5️⃣  Re‑run the pipeline on the *full* data with the chosen params
    # ------------------------------------------------------------------
    X_sqrt_full = np.sqrt(X_arr)

    graph_full = graphtools.Graph(
        X_sqrt_full,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rs,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op_full = graph_full.diff_op

    # diffuse for the selected number of steps
    diffused_full = X_sqrt_full
    for _ in range(best_t):
        diffused_full = diff_op_full.dot(diffused_full)

    # blend raw and diffused √‑values
    blended_full = (1.0 - best_alpha) * X_sqrt_full + best_alpha * diffused_full

    # row‑wise normalisation (sum → 1)
    row_sum_full = blended_full.sum(axis=1)
    row_sum_full[row_sum_full == 0] = 1.0
    blended_norm_full = blended_full / row_sum_full[:, None]

    # reverse √‑VST using the original library sizes
    denoised_full = np.square(blended_norm_full) * libsize_ref[:, None]

    # gene‑wise scaling (2 iterations, wide clipping)
    denoised_full = _iterative_gene_scaling(
        denoised_full,
        X_arr,
        target_sum=10000.0,
        n_iter=2,
        min_scale=0.2,
        max_scale=5.0,
    )

    # final shrinkage of extremely small values
    if beta_shrink > 0:
        denoised_full = _shrink_small_values(denoised_full, beta_shrink)

    # safety – no negatives
    np.maximum(denoised_full, 0, out=denoised_full)

    if verbose:
        print("[magic_denoise] done – output shape:", denoised_full.shape)

    return denoised_full
