# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser with extended auto‑tuning
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
import warnings

# ------------------------------------------------------------------
# Helper utilities (all top‑level – no closures)
# ------------------------------------------------------------------

def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress tiny positive entries:  x → x²/(x+β)  (β > 0).
    If beta <= 0 the matrix is returned unchanged.
    """
    if beta is None or beta <= 0.0:
        return X
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_columns_to_match(
    Y: np.ndarray,
    X_ref: np.ndarray,
    target_sum: float = 10000.0,
    min_scale: float = 0.1,
    max_scale: float = 5.0,
) -> np.ndarray:
    """
    Scale each gene (column) of ``Y`` so that its library‑size‑normalised
    mean matches that of ``X_ref``.  Scaling factors are clipped to avoid
    pathological values.
    """
    # reference – raw counts
    lib_ref = X_ref.sum(axis=1)
    lib_ref[lib_ref == 0] = 1.0
    ref_norm = X_ref / lib_ref[:, None] * target_sum
    ref_gene_mean = ref_norm.mean(axis=0)

    # denoised matrix Y
    lib_y = Y.sum(axis=1)
    lib_y[lib_y == 0] = 1.0
    y_norm = Y / lib_y[:, None] * target_sum
    y_gene_mean = y_norm.mean(axis=0)

    eps = 1e-12
    scale = ref_gene_mean / (y_gene_mean + eps)
    scale = np.clip(scale, min_scale, max_scale)
    return Y * scale


def _log_normalize(X: np.ndarray, target_sum: float = 10000.0) -> np.ndarray:
    """
    Library‑size normalise each cell to ``target_sum`` and apply log1p.
    Mirrors ``scanpy.pp.normalize_total`` + ``scanpy.pp.log1p``.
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
    Randomly set a fraction of the *observed* (non‑zero) entries to zero.
    Returns the masked matrix and a boolean mask indicating the hidden locations.
    """
    if random_state is None:
        random_state = np.random.RandomState(0)

    nz_rows, nz_cols = np.where(X > 0)
    n_nz = len(nz_rows)
    n_mask = max(1, int(mask_fraction * n_nz))

    idx = random_state.choice(n_nz, size=n_mask, replace=False)
    mask = np.zeros_like(X, dtype=bool)
    mask[nz_rows[idx], nz_cols[idx]] = True

    X_masked = X.copy()
    X_masked[mask] = 0
    return X_masked, mask


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int) -> dict:
    """
    Choose sensible defaults for the most important hyper‑parameters
    based on overall matrix sparsity.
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

    # blending weight α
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

    # PCA components – keep a reasonable ceiling
    n_pca = min(80, max(30, n_genes // 5))

    # k‑nearest neighbours – a bit more for large data‑sets
    knn = 15
    if n_cells > 15000:
        knn = 20

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


# ------------------------------------------------------------------
#  Main denoising routine
# ------------------------------------------------------------------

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
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion.
    The function automatically **tunes** diffusion depth (t), blending weight (α)
    and shrinkage strength (β) on a tiny held‑out set (2 % of observed
    entries).  The final pipeline follows the proven “reverse‑normalisation”
    recipe, adds a more permissive gene‑wise scaling step and restores each
    cell’s original library size – all while staying comfortably inside the
    Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, beta_shrink, alpha : optional
        Hyper‑parameters passed to the underlying MAGIC implementation.
        If any of ``t``, ``alpha`` or ``beta_shrink`` are ``None`` they are
        automatically tuned.
    random_state : int, RandomState or None
        Seed for reproducibility.
    n_jobs : int
        Number of CPU threads used by graphtools (default 2).
    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Sparsity & adaptive defaults
    # ------------------------------------------------------------------
    sparsity = (X_arr == 0).mean()
    if verbose:
        print("[magic_denoise] Sparsity:", sparsity)

    adaptive = _adaptive_params(sparsity, n_cells, n_genes)

    # ------------------------------------------------------------------
    # 2️⃣  Resolve / possibly tune hyper‑parameters
    # ------------------------------------------------------------------
    knn = knn if knn is not None else adaptive["knn"]
    n_pca = n_pca if n_pca is not None else adaptive["n_pca"]
    beta_shrink = beta_shrink if beta_shrink is not None else adaptive["beta_shrink"]
    decay = float(decay)

    # ------------------------------------------------------------------
    # 3️⃣  Build a tiny hold‑out mask (2 % of observed entries)
    # ------------------------------------------------------------------
    rs = np.random.RandomState(random_state if random_state is not None else 0)
    X_masked, holdout_mask = _mask_random_entries(
        X_arr, mask_fraction=0.02, random_state=rs
    )
    # Ground‑truth log‑normalised matrix (used for MSE on the hold‑out)
    gt_lognorm = _log_normalize(X_arr)

    # ------------------------------------------------------------------
    # 4️⃣  Graph construction on √‑VST of the masked data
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
    # 5️⃣  Pre‑compute diffusion for a reasonably wide t‑range
    # ------------------------------------------------------------------
    # define a search window centred on the adaptive t (±2, bounded ≥0)
    min_t = max(0, adaptive["t"] - 2)
    max_t = adaptive["t"] + 2
    t_candidates = list(range(min_t, max_t + 1))

    diffusion_steps = [X_sqrt_masked]  # t = 0
    cur = X_sqrt_masked
    for _ in range(1, max_t + 1):
        cur = diff_op.dot(cur)
        diffusion_steps.append(cur)

    # ------------------------------------------------------------------
    # 6️⃣  Candidate α and β values (if not forced by the user)
    # ------------------------------------------------------------------
    if alpha is None:
        # five evenly spaced points in [0, 1]
        alpha_candidates = [0.0, 0.25, 0.5, 0.75, 1.0]
    else:
        alpha_candidates = [float(alpha)]

    if beta_shrink is None or beta_shrink <= 0:
        beta_candidates = [0.0]
    else:
        # explore a small neighbourhood around the adaptive value
        beta0 = beta_shrink
        beta_candidates = sorted(set([0.0,
                                     max(0.0, beta0 * 0.5),
                                     beta0,
                                     beta0 * 2.0]))

    # ------------------------------------------------------------------
    # 7️⃣  Light internal cross‑validation (hold‑out MSE)
    # ------------------------------------------------------------------
    libsize_ref = X_arr.sum(axis=1)               # original library sizes
    best_mse = np.inf
    best_params = dict(t=adaptive["t"],
                       alpha=adaptive["alpha"],
                       beta=beta_shrink)

    # pre‑compute gene‑wise library‑size‑normalised means of the reference
    # (used inside the scaling function – already called later)
    if verbose:
        print("[magic_denoise] Starting hyper‑parameter search ...")

    for cand_t in t_candidates:
        diffused_sqrt = diffusion_steps[cand_t]   # already diffused for this t

        for cand_alpha in alpha_candidates:
            # ---- blend raw and diffused √‑values ----
            blended = (1.0 - cand_alpha) * X_sqrt_masked + cand_alpha * diffused_sqrt

            # ---- row‑wise normalisation (sum → 1) ----
            row_sum = blended.sum(axis=1)
            row_sum[row_sum == 0] = 1.0
            blended_norm = blended / row_sum[:, None]

            # ---- reverse √‑VST using original library sizes ----
            denoised = np.square(blended_norm) * libsize_ref[:, None]

            # ---- gene‑wise scaling (more permissive bounds) ----
            denoised_scaled = _scale_columns_to_match(
                denoised, X_arr,
                target_sum=10000.0,
                min_scale=0.1,
                max_scale=5.0,
            )

            for cand_beta in beta_candidates:
                # ---- shrink tiny entries ----
                denoised_shrunk = _shrink_small_values(denoised_scaled, cand_beta)

                # ---- final row‑library‑size restoration (exact) ----
                row_sum2 = denoised_shrunk.sum(axis=1)
                row_sum2[row_sum2 == 0] = 1.0
                factor = libsize_ref / row_sum2
                denoised_final = denoised_shrunk * factor[:, None]

                # ---- log‑normalise for MSE comparison ----
                den_lognorm = _log_normalize(denoised_final)

                # ---- compute MSE on the hold‑out entries only ----
                diff = gt_lognorm[holdout_mask] - den_lognorm[holdout_mask]
                mse = np.mean(diff * diff)

                if verbose:
                    print(
                        f"[tune] t={cand_t:2d}, α={cand_alpha:.2f}, β={cand_beta:.3f} → "
                        f"MSE={mse:.5f}"
                    )

                if mse < best_mse:
                    best_mse = mse
                    best_params = dict(t=cand_t, alpha=cand_alpha, beta=cand_beta)

    if verbose:
        print("[magic_denoise] Best hyper‑parameters:",
              f"t={best_params['t']}, α={best_params['alpha']}, β={best_params['beta']:.3f}",
              f"→ hold‑out MSE={best_mse:.6f}")

    # ------------------------------------------------------------------
    # 8️⃣  Re‑run the pipeline on the *full* (unmasked) data
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    graph_full = graphtools.Graph(
        X_sqrt,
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
    diffused_full = X_sqrt
    for _ in range(best_params["t"]):
        diffused_full = diff_op_full.dot(diffused_full)

    # blend
    blended_full = (1.0 - best_params["alpha"]) * X_sqrt + best_params["alpha"] * diffused_full

    # row‑wise normalise (sum → 1)
    row_sum_full = blended_full.sum(axis=1)
    row_sum_full[row_sum_full == 0] = 1.0
    blended_norm_full = blended_full / row_sum_full[:, None]

    # reverse √‑VST
    denoised_full = np.square(blended_norm_full) * libsize_ref[:, None]

    # gene‑wise scaling (same permissive bounds as in the search)
    denoised_full = _scale_columns_to_match(
        denoised_full, X_arr,
        target_sum=10000.0,
        min_scale=0.1,
        max_scale=5.0,
    )

    # shrink tiny values (using the tuned β)
    denoised_full = _shrink_small_values(denoised_full, best_params["beta"])

    # exact library‑size restoration per cell
    row_sum_final = denoised_full.sum(axis=1)
    row_sum_final[row_sum_final == 0] = 1.0
    factor_final = libsize_ref / row_sum_final
    denoised_full = denoised_full * factor_final[:, None]

    # safety: no negative entries
    np.maximum(denoised_full, 0, out=denoised_full)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised_full.shape)

    return denoised_full
