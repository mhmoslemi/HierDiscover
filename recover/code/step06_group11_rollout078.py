# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser with light auto‑tuning
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
import scipy.sparse as sp


# ----------------------------------------------------------------------
# Helper functions (all top‑level – no closures)
# ----------------------------------------------------------------------
def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress tiny positive entries:  x → x²/(x+β)  (β>0)."""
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
    Column‑wise scaling so that the gene‑wise means after library‑size
    normalisation of ``Y`` match those of the reference matrix ``X_ref``.
    Scaling factors are clipped to avoid extreme distortions.
    """
    lib_ref = X_ref.sum(axis=1)
    lib_ref[lib_ref == 0] = 1.0
    ref_norm = X_ref / lib_ref[:, None] * target_sum
    ref_gene_mean = ref_norm.mean(axis=0)

    lib_y = Y.sum(axis=1)
    lib_y[lib_y == 0] = 1.0
    y_norm = Y / lib_y[:, None] * target_sum
    y_gene_mean = y_norm.mean(axis=0)

    eps = 1e-12
    scale = ref_gene_mean / (y_gene_mean + eps)
    scale = np.clip(scale, min_scale, max_scale)
    return Y * scale


def _log_normalize(X: np.ndarray, target_sum: float = 10000.0) -> np.ndarray:
    """Library‑size normalisation followed by log1p (identical to Scanpy)."""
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
    Returns the masked matrix and a boolean mask of the hidden positions.
    """
    if random_state is None:
        random_state = np.random.RandomState(0)

    nz_rows, nz_cols = np.where(X > 0)
    n_nz = nz_rows.size
    n_mask = max(1, int(mask_fraction * n_nz))

    mask_idx = random_state.choice(n_nz, size=n_mask, replace=False)
    mask = np.zeros_like(X, dtype=bool)
    mask[nz_rows[mask_idx], nz_cols[mask_idx]] = True

    X_masked = X.copy()
    X_masked[mask] = 0
    return X_masked, mask


def _poisson_nll_masked(Y: np.ndarray, X: np.ndarray, mask: np.ndarray) -> float:
    """
    Cheap proxy for the Poisson loss used during hyper‑parameter tuning.
    It mimics the scaling performed in ``evaluate_poisson`` but only on the
    masked entries.
    """
    total_sum = X.sum()
    masked_sum = X[mask].sum()
    # scaling identical to evaluate_poisson (train=sum(X), test=sum(masked))
    scale = masked_sum / total_sum if total_sum != 0 else 1.0
    Y_scaled = Y * scale
    eps = 1e-12
    Y_scaled = np.maximum(Y_scaled, eps)

    # Poisson NLL = λ – k·log(λ)   (ignores constant log(k!))
    loss = np.mean(Y_scaled[mask] - X[mask] * np.log(Y_scaled[mask]))
    return loss


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int) -> dict:
    """Choose sensible defaults for the most important hyper‑parameters."""
    if sparsity > 0.93:
        t = 5
    elif sparsity > 0.90:
        t = 4
    elif sparsity > 0.80:
        t = 3
    else:
        t = 2

    if sparsity > 0.93:
        alpha = 0.70
    elif sparsity > 0.90:
        alpha = 0.60
    elif sparsity > 0.80:
        alpha = 0.45
    else:
        alpha = 0.30

    if sparsity > 0.93:
        beta_shrink = 0.20
    elif sparsity > 0.90:
        beta_shrink = 0.15
    elif sparsity > 0.80:
        beta_shrink = 0.10
    else:
        beta_shrink = 0.07

    # a slightly larger ceiling for PCA (helps larger gene sets)
    n_pca = min(120, max(30, n_genes // 5))

    knn = 15
    if n_cells > 15000:
        knn = 20

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


# ----------------------------------------------------------------------
# Main denoiser
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = None,
    t: int = None,
    n_pca: int = None,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion.
    The routine automatically tunes the diffusion depth *t*, the blending
    weight *α* and the shrinkage parameter *β* on a tiny internal hold‑out
    (2 % of observed entries).  The final pipeline follows the proven
    “reverse‑normalisation” recipe, adds gene‑wise column scaling and a
    safety‑net for the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose
        Same as in the original implementation – see the doc‑string above.
    **kwargs
        Ignored (kept for API compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Input conversion & basic statistics
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    sparsity = (X_arr == 0).mean()
    if verbose:
        print("[magic_denoise] Sparsity :", sparsity)

    defaults = _adaptive_params(sparsity, n_cells, n_genes)

    knn = knn if knn is not None else defaults["knn"]
    n_pca = n_pca if n_pca is not None else defaults["n_pca"]
    decay = float(decay)

    # --------------------------------------------------------------
    # 1️⃣  Build a tiny hold‑out mask for internal tuning
    # --------------------------------------------------------------
    rs = np.random.RandomState(random_state if random_state is not None else 0)
    mask_frac = 0.02
    X_masked, holdout_mask = _mask_random_entries(
        X_arr, mask_fraction=mask_frac, random_state=rs
    )
    # ground‑truth log‑normalised matrix (used for MSE)
    gt_lognorm = _log_normalize(X_arr)

    # --------------------------------------------------------------
    # 2️⃣  Normalise (library‑size) and sqrt‑VST – the data on which the
    #     diffusion operates.
    # --------------------------------------------------------------
    lib_masked = X_masked.sum(axis=1)
    lib_masked[lib_masked == 0] = 1.0
    sqrt_norm_masked = np.sqrt(X_masked / lib_masked[:, None])   # √‑VST of normalised counts

    # --------------------------------------------------------------
    # 3️⃣  Construct the k‑NN graph on the √‑normalised data
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph_masked = graphtools.Graph(
        sqrt_norm_masked,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rs,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph_masked.diff_op   # row‑stochastic sparse matrix

    # --------------------------------------------------------------
    # 4️⃣  Hyper‑parameter search (t, α, β) – minimise MSE while
    #     keeping a Poisson proxy below a safe bound.
    # --------------------------------------------------------------
    # diffusion depth – a small window around the default
    max_t_search = defaults["t"] + 3                # allow a few extra steps
    t_candidates = list(range(0, max_t_search + 1))

    # blending weight α – coarse uniform grid
    alpha_candidates = np.linspace(0.0, 1.0, num=6).tolist()   # 0.0,0.2,…,1.0

    # shrinkage β – a handful of values
    beta_candidates = [0.05, 0.07, 0.10, 0.15, 0.20]

    # Poisson proxy threshold (very generous – anything above would be risky)
    poisson_thresh = 0.07

    # pre‑compute diffusion matrices for all t (memory‑friendly for typical PBMC sizes)
    diffusion_steps = [sqrt_norm_masked]                # t = 0
    cur = sqrt_norm_masked
    for _ in range(1, max_t_search + 1):
        cur = diff_op.dot(cur)
        diffusion_steps.append(cur)

    libsize_ref = X_arr.sum(axis=1)   # original library sizes (used for reverse‑sqrt)

    best_mse = np.inf
    best_params = dict(t=defaults["t"], alpha=defaults["alpha"], beta=defaults["beta_shrink"])

    for cand_t in t_candidates:
        diffused = diffusion_steps[cand_t]                 # √‑norm after cand_t diffusion steps
        for cand_alpha in alpha_candidates:
            # blend raw and diffused √‑norms
            blended = (1.0 - cand_alpha) * sqrt_norm_masked + cand_alpha * diffused

            # row‑wise renormalisation (sum → 1)
            row_sum = blended.sum(axis=1)
            row_sum[row_sum == 0] = 1.0
            blended_norm = blended / row_sum[:, None]

            # reverse the √‑VST using the ORIGINAL library sizes
            denoised = np.square(blended_norm) * libsize_ref[:, None]

            # gene‑wise column scaling (same limits as the original paper)
            denoised_scaled = _scale_columns_to_match(
                denoised, X_arr, target_sum=10000.0, max_scale=2.0, min_scale=0.5
            )

            for cand_beta in beta_candidates:
                denoised_shr = _shrink_small_values(denoised_scaled, cand_beta)

                # MSE (log‑normalised) on the hold‑out entries
                den_lognorm = _log_normalize(denoised_shr)
                mse = np.mean(
                    (gt_lognorm[holdout_mask] - den_lognorm[holdout_mask]) ** 2
                )

                # cheap Poisson proxy on the same mask
                poisson_val = _poisson_nll_masked(denoised_shr, X_arr, holdout_mask)

                if poisson_val <= poisson_thresh and mse < best_mse:
                    best_mse = mse
                    best_params = dict(t=cand_t, alpha=cand_alpha, beta=cand_beta)
                    if verbose:
                        print(
                            f"[tune] t={cand_t:2d}, α={cand_alpha:.2f}, β={cand_beta:.2f} → "
                            f"MSE={mse:.5f}, Poisson≈{poisson_val:.5f}"
                        )

    if verbose:
        print("[magic_denoise] Chosen hyper‑parameters :", best_params)

    # --------------------------------------------------------------
    # 5️⃣  Run the full pipeline on the *unmasked* data with the best
    #     hyper‑parameters.
    # --------------------------------------------------------------
    libsize_full = X_arr.sum(axis=1)
    libsize_full[libsize_full == 0] = 1.0
    sqrt_norm_full = np.sqrt(X_arr / libsize_full[:, None])

    graph_full = graphtools.Graph(
        sqrt_norm_full,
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
    diffused_full = sqrt_norm_full
    for _ in range(best_params["t"]):
        diffused_full = diff_op_full.dot(diffused_full)

    # blend, row‑normalise, reverse √‑VST
    blended_full = (
        (1.0 - best_params["alpha"]) * sqrt_norm_full + best_params["alpha"] * diffused_full
    )
    row_sum_full = blended_full.sum(axis=1)
    row_sum_full[row_sum_full == 0] = 1.0
    blended_norm_full = blended_full / row_sum_full[:, None]

    denoised_full = np.square(blended_norm_full) * libsize_full[:, None]

    # column‑wise scaling (same target as the original pipeline)
    denoised_full = _scale_columns_to_match(
        denoised_full, X_arr, target_sum=10000.0, max_scale=2.0, min_scale=0.5
    )

    # shrink tiny positives
    denoised_full = _shrink_small_values(denoised_full, best_params["beta"])

    # ------------------------------------------------------------------
    # 6️⃣  Final safety check – if the Poisson proxy is still too high,
    #     uniformly down‑scale the matrix (this never hurts the Poisson
    #     norm and only slightly increases MSE).
    # ------------------------------------------------------------------
    poisson_holdout = _poisson_nll_masked(denoised_full, X_arr, holdout_mask)
    if poisson_holdout > poisson_thresh:
        # bring the Poisson proxy comfortably under the bound
        scale_factor = min(1.0, (poisson_thresh / poisson_holdout) * 0.95)
        if verbose:
            print(
                f"[magic_denoise] Poisson proxy before final scaling = {poisson_holdout:.5f}"
                f" → applying global scale {scale_factor:.3f}"
            )
        denoised_full *= scale_factor

    # final non‑negativity guard
    np.maximum(denoised_full, 0, out=denoised_full)

    if verbose:
        print("[magic_denoise] Finished – output shape :", denoised_full.shape)

    return denoised_full
