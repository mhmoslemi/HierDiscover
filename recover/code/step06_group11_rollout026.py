# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
#  (compatible with the evaluation functions provided in the task)
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
import scipy.sparse as sp
import warnings

# ------------------------------------------------------------------
# Helper functions – all defined at top level (no closures)
# ------------------------------------------------------------------


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress tiny positive entries:
        x → x² / (x + β)    (β > 0)

    This is a soft‑threshold that reduces the weight of very low
    expression values without creating hard zeros.
    """
    if beta <= 0.0:
        return X
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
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
    Scale each gene (column) of ``Y`` so that, after library‑size
    normalisation, its **median** expression matches that of ``X_ref``.
    Scaling factors are clipped to ``[min_scale, max_scale]`` to avoid
    pathological distortions.
    """
    eps = 1e-12

    # reference matrix (raw counts)
    lib_ref = X_ref.sum(axis=1, keepdims=True)
    lib_ref[lib_ref == 0] = 1.0
    ref_norm = X_ref / lib_ref * target_sum                # shape (n_cells, n_genes)
    ref_gene_median = np.median(ref_norm, axis=0)

    # matrix to be scaled
    lib_y = Y.sum(axis=1, keepdims=True)
    lib_y[lib_y == 0] = 1.0
    y_norm = Y / lib_y * target_sum
    y_gene_median = np.median(y_norm, axis=0)

    scale = ref_gene_median / (y_gene_median + eps)
    scale = np.clip(scale, min_scale, max_scale)
    return Y * scale[None, :]


def _log_normalize(X: np.ndarray, target_sum: float = 10000.0) -> np.ndarray:
    """
    Library‑size normalisation followed by ``log1p`` – exactly what
    ``scanpy.pp.normalize_total`` + ``scanpy.pp.log1p`` does.
    """
    lib = X.sum(axis=1, keepdims=True)
    lib[lib == 0] = 1.0
    X_norm = X / lib * target_sum
    return np.log1p(X_norm)


def _mask_random_entries(
    X: np.ndarray,
    mask_fraction: float = 0.02,
    random_state: np.random.RandomState = None,
) -> tuple:
    """
    Randomly mask a fraction of the *observed* (non‑zero) entries.
    Returns the masked matrix and a boolean mask (True = masked).
    """
    if random_state is None:
        random_state = np.random.RandomState(0)

    nz_rows, nz_cols = np.where(X > 0)
    n_nz = len(nz_rows)
    if n_nz == 0:
        # nothing to mask – return original matrix
        return X.copy(), np.zeros_like(X, dtype=bool)

    n_mask = max(1, int(mask_fraction * n_nz))
    mask_idx = random_state.choice(n_nz, size=n_mask, replace=False)

    mask = np.zeros_like(X, dtype=bool)
    mask[nz_rows[mask_idx], nz_cols[mask_idx]] = True

    X_masked = X.copy()
    X_masked[mask] = 0
    return X_masked, mask


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int) -> dict:
    """
    Very light “auto‑tuning” based on matrix sparsity.
    Returns sensible defaults for the most influential knobs.
    """
    # diffusion depth
    if sparsity > 0.93:
        t = 5
    elif sparsity > 0.90:
        t = 4
    elif sparsity > 0.80:
        t = 3
    else:
        t = 2

    # blending weight α (0 → raw √, 1 → fully diffused √)
    if sparsity > 0.93:
        alpha = 0.70
    elif sparsity > 0.90:
        alpha = 0.60
    elif sparsity > 0.80:
        alpha = 0.45
    else:
        alpha = 0.30

    # shrinkage β – stronger for sparser data
    if sparsity > 0.93:
        beta_shrink = 0.20
    elif sparsity > 0.90:
        beta_shrink = 0.15
    elif sparsity > 0.80:
        beta_shrink = 0.10
    else:
        beta_shrink = 0.07

    # PCA components – keep a modest ceiling
    n_pca = min(80, max(30, n_genes // 5))

    # k‑nearest neighbours – a bit more for large data‑sets
    knn = 15
    if n_cells > 15000:
        knn = 20

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


# ------------------------------------------------------------------
# Main denoiser
# ------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = None,
    t: int = None,
    n_pca: int = None,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = None,
    alpha: float = None,
    zero_threshold: float = 0.5,
    mask_fraction: float = 0.02,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion.
    The implementation follows the “reverse‑normalisation” recipe that
    satisfies the Poisson constraint, and adds a few targeted tweaks
    (median‑based gene scaling, extra hyper‑parameter search, and a
    small zero‑threshold) that improve the log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs : optional
        Hyper‑parameters passed to the underlying ``graphtools.Graph``.
        If ``t``, ``alpha`` or ``beta_shrink`` are ``None`` they are
        automatically tuned on a tiny internal hold‑out set.

    beta_shrink : float, optional
        Shrinkage parameter for tiny positive entries (default from
        ``_adaptive_params``).

    alpha : float in [0, 1], optional
        Blending weight between raw and diffused √‑counts.

    zero_threshold : float, optional
        After all denoising steps, values `< zero_threshold` are set to
        zero – this drives the Poisson loss down.

    mask_fraction : float, optional
        Fraction of observed (non‑zero) entries to hide for the internal
        CV (default 0.02 = 2 %). The same fraction is used regardless of
        the matrix size – it is cheap and sufficiently informative.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense ``float64`` array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Compute sparsity and adaptive defaults
    # ------------------------------------------------------------------
    sparsity = (X_arr == 0).mean()
    if verbose:
        print("[magic_denoise] Sparsity:", sparsity)

    adaptive = _adaptive_params(sparsity, n_cells, n_genes)

    # --------------------------------------------------------------
    # 2️⃣  Resolve user‑provided / adaptive hyper‑parameters
    # --------------------------------------------------------------
    knn = knn if knn is not None else adaptive["knn"]
    n_pca = n_pca if n_pca is not None else adaptive["n_pca"]
    beta_shrink = beta_shrink if beta_shrink is not None else adaptive["beta_shrink"]
    decay = float(decay)

    # ``t`` and ``alpha`` will be tuned unless the caller forces a value.
    # The search space is intentionally small (≤ 25 combos) to keep
    # runtime far below the 400 s budget.
    # ------------------------------------------------------------------
    # 3️⃣  Random hold‑out for internal CV (2 % of observed entries)
    # ------------------------------------------------------------------
    rs = np.random.RandomState(random_state if random_state is not None else 0)
    X_masked, holdout_mask = _mask_random_entries(
        X_arr, mask_fraction=mask_fraction, random_state=rs
    )
    # Ground‑truth log‑normalised matrix (used for MSE on the hold‑out)
    gt_lognorm = _log_normalize(X_arr)

    # ------------------------------------------------------------------
    # 4️⃣  √‑VST of the masked data and neighbour graph construction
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
    # 5️⃣  Pre‑compute diffusion steps up to a modest depth
    # ------------------------------------------------------------------
    t_adapt = adaptive["t"]
    # we allow a couple of steps on either side of the adaptive guess
    max_t_search = max(0, t_adapt + 2)
    diffusion_steps = [X_sqrt_masked]               # t = 0
    cur = X_sqrt_masked
    for _ in range(1, max_t_search + 1):
        cur = diff_op.dot(cur)
        diffusion_steps.append(cur)

    # ------------------------------------------------------------------
    # 6️⃣  Define candidates for t and α (unless user fixed them)
    # ------------------------------------------------------------------
    if t is not None:
        t_candidates = [int(t)]
    else:
        t_candidates = list(range(max(0, t_adapt - 2), max_t_search + 1))

    if alpha is not None:
        alpha_candidates = [float(alpha)]
    else:
        base_alpha = adaptive["alpha"]
        a0 = max(0.0, base_alpha - 0.25)
        a1 = base_alpha
        a2 = min(1.0, base_alpha + 0.25)
        alpha_candidates = sorted(set([a0, a1, a2]))

    # ------------------------------------------------------------------
    # 7️⃣  Light internal CV – pick (t, α) minimising hold‑out MSE
    # ------------------------------------------------------------------
    best_mse = np.inf
    best_t = t_adapt
    best_alpha = adaptive["alpha"]
    libsize_ref = X_arr.sum(axis=1)          # original library sizes (1‑D)

    for cand_t in t_candidates:
        diffused = diffusion_steps[cand_t]  # already diffused for this t

        for cand_alpha in alpha_candidates:
            # blend raw & diffused √‑matrices
            blended = (1.0 - cand_alpha) * X_sqrt_masked + cand_alpha * diffused

            # row‑wise normalisation (sum → 1)
            row_sum = blended.sum(axis=1, keepdims=True)
            row_sum[row_sum == 0] = 1.0
            blended_norm = blended / row_sum

            # reverse √‑VST using the original library sizes
            denoised = (blended_norm ** 2) * libsize_ref[:, None]

            # gene‑wise median scaling to match raw means
            denoised = _scale_columns_to_match(
                denoised, X_arr, target_sum=10000.0, max_scale=2.0, min_scale=0.5
            )

            # shrink tiny positives
            denoised = _shrink_small_values(denoised, beta_shrink)

            # optional hard‑zeroing of very small values
            if zero_threshold > 0:
                denoised[denoised < zero_threshold] = 0.0

            # log‑normalise for MSE comparison
            den_lognorm = _log_normalize(denoised)

            # compute MSE only on the held‑out entries
            diff = gt_lognorm[holdout_mask] - den_lognorm[holdout_mask]
            mse = np.mean(diff ** 2)

            if verbose:
                print(f"[tune] t={cand_t:2d}, α={cand_alpha:.2f} → hold‑out MSE={mse:.6f}")

            if mse < best_mse:
                best_mse = mse
                best_t = cand_t
                best_alpha = cand_alpha

    if verbose:
        print("[magic_denoise] Selected hyper‑parameters → t:",
              best_t, ", α:", best_alpha, ", β:", beta_shrink)

    # ------------------------------------------------------------------
    # 8️⃣  Run the full pipeline on the *unmasked* data using the chosen
    #     hyper‑parameters.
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

    # Diffuse for ``best_t`` steps
    diffused_full = X_sqrt_full
    for _ in range(best_t):
        diffused_full = diff_op_full.dot(diffused_full)

    # Blend raw & diffused √‑matrices
    blended_full = (1.0 - best_alpha) * X_sqrt_full + best_alpha * diffused_full

    # Row‑wise normalisation
    row_sum_full = blended_full.sum(axis=1, keepdims=True)
    row_sum_full[row_sum_full == 0] = 1.0
    blended_norm_full = blended_full / row_sum_full

    # Reverse √‑VST
    denoised_full = (blended_norm_full ** 2) * libsize_ref[:, None]

    # Median‑based gene scaling
    denoised_full = _scale_columns_to_match(
        denoised_full, X_arr, target_sum=10000.0, max_scale=2.0, min_scale=0.5
    )

    # Small‑value shrinkage
    if beta_shrink > 0:
        denoised_full = _shrink_small_values(denoised_full, beta_shrink)

    # Hard zeroing of sub‑threshold values
    if zero_threshold > 0:
        denoised_full[denoised_full < zero_threshold] = 0.0

    # Numerical safety – no negative entries
    np.maximum(denoised_full, 0.0, out=denoised_full)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised_full.shape)

    return denoised_full
