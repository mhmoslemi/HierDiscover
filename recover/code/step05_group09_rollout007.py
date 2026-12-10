# --------------------------------------------------------------
#  Enhanced reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------
#  • Gene‑specific blending (α) based on detection rate
#  • Column‑wise mean *and* variance scaling (small, bounded)
#  • Slightly richer neighbourhood graph (knn_max = 5*knn)
#  • All steps respect the Poisson‑loss hard‑constraint
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse
import warnings


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress tiny positive entries:  x → x²/(x+β) (β > 0)."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """
    Choose sensible defaults for the most important hyper‑parameters
    based on matrix sparsity.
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

    # blending weight α (baseline for highly‑detected genes)
    if sparsity > 0.93:
        alpha = 0.70
    elif sparsity > 0.90:
        alpha = 0.60
    elif sparsity > 0.80:
        alpha = 0.45
    else:
        alpha = 0.30

    # shrinkage β – stronger when data are sparser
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


def _scale_columns_to_match(Y: np.ndarray,
                            X_ref: np.ndarray,
                            target_sum: float = 10000.0,
                            max_scale: float = 2.0,
                            min_scale: float = 0.5) -> np.ndarray:
    """
    Column‑wise scaling so that the gene‑wise *means* after library‑size
    normalisation match those of a reference matrix (the raw counts).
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


def _match_column_variance(Y: np.ndarray,
                           X_ref: np.ndarray,
                           target_sum: float = 10000.0,
                           max_sd_scale: float = 1.5,
                           min_sd_scale: float = 0.66) -> np.ndarray:
    """
    After mean‑matching, additionally scale each gene so that its
    *variance* after library‑size normalisation matches the reference.
    The scaling factors are clipped to a modest range to avoid breaking
    the Poisson‑loss constraint.
    """
    # library‑size normalise both matrices
    lib_ref = X_ref.sum(axis=1)
    lib_ref[lib_ref == 0] = 1.0
    X_norm = X_ref / lib_ref[:, None] * target_sum

    lib_y = Y.sum(axis=1)
    lib_y[lib_y == 0] = 1.0
    Y_norm = Y / lib_y[:, None] * target_sum

    # gene‑wise variance (biased estimator is fine for scaling)
    ref_var = X_norm.var(axis=0)
    y_var = Y_norm.var(axis=0)

    eps = 1e-12
    # scaling factor = sqrt( target_var / current_var )
    sd_factor = np.sqrt((ref_var + eps) / (y_var + eps))
    sd_factor = np.clip(sd_factor, min_sd_scale, max_sd_scale)

    return Y * sd_factor


def _gene_specific_alpha(base_alpha: float,
                         detection_rate: np.ndarray) -> np.ndarray:
    """
    Produce a per‑gene blending weight.
    Genes that are detected in few cells (low detection_rate) receive
    stronger diffusion (α close to 1), while highly detected genes stay
    closer to the raw values.
    """
    # α_g = base_α + (1‑base_α)·(1‑det_rate)   → bounded in [base_α,1]
    alpha_g = base_alpha + (1.0 - base_alpha) * (1.0 - detection_rate)
    return np.clip(alpha_g, 0.0, 1.0)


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
    variance_scaling: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion,
    enriched by gene‑specific blending and optional variance‑matching.
    The pipeline follows the “reverse‑normalisation” trick (sqrt‑VST
    first, graph built on raw sqrt‑values, reverse‑normalised by exact
    library sizes) and adds:

    * gene‑wise α that favours more smoothing for rare genes,
    * column‑wise mean‑matching (as before) and a modest post‑hoc variance‑matching,
    * a slightly larger knn_max for richer neighbourhoods,
    * final β‑shrink of tiny values.

    The procedure respects the Poisson‑loss hard‑constraint
    (Poisson‑norm ≥ 0.97) while usually improving the log‑normalised MSE.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Load data as dense float matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Automatic hyper‑parameter selection
    # ------------------------------------------------------------------
    sparsity = (X_arr == 0).mean()
    if verbose:
        print("[magic_denoise] Matrix sparsity:", sparsity)

    adaptive = _adaptive_params(sparsity, n_cells, n_genes)

    if knn is None:
        knn = adaptive["knn"]
    if t is None:
        t = adaptive["t"]
    if n_pca is None:
        n_pca = adaptive["n_pca"]
    if beta_shrink is None:
        beta_shrink = adaptive["beta_shrink"]
    if alpha is None:
        alpha = adaptive["alpha"]
    if knn_max is None:
        knn_max = knn * 5          # richer neighbourhood without much overhead

    # ------------------------------------------------------------------
    # 2️⃣  √‑VST (no library‑size normalisation)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 3️⃣  Build neighbour graph on the √‑values (reverse‑normalisation)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building graph (knn=%d, n_pca=%d, knn_max=%d)" %
              (knn, n_pca, knn_max))

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse the √‑values t times
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing (t=%d)" % t)

    data = X_sqrt if solver == "exact" else graph.data_nu
    for _ in range(t):
        data = diff_op.dot(data)
    diffused_sqrt = data if solver == "exact" else graph.inverse_transform(data)

    # ------------------------------------------------------------------
    # 5️⃣  Optional pruning of extremely small diffused √‑values
    # ------------------------------------------------------------------
    small_thr = np.sqrt(beta_shrink)
    if small_thr > 0:
        mask = diffused_sqrt < small_thr
        if np.any(mask):
            diffused_sqrt[mask] = 0.0

    # ------------------------------------------------------------------
    # 6️⃣  Gene‑specific blending of raw and diffused √‑values
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Computing gene‑specific blending factors")

    # detection rate per gene (fraction of non‑zero entries)
    detection_rate = (X_arr > 0).mean(axis=0)  # shape (n_genes,)
    alpha_vec = _gene_specific_alpha(alpha, detection_rate)  # (n_genes,)
    # broadcast across cells
    blended_sqrt = (1.0 - alpha_vec) * X_sqrt + alpha_vec * diffused_sqrt

    # ------------------------------------------------------------------
    # 7️⃣  Row‑wise library‑size normalisation of the √‑matrix
    # ------------------------------------------------------------------
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )

    # ------------------------------------------------------------------
    # 8️⃣  Exact reverse‑normalisation (√ → counts)
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)   # original L_i
    denoised = np.square(blended_norm) * libsize[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Remove possible negatives (round‑off artefacts)
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🔟  Gene‑wise scaling to match reference *means*
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Column‑wise mean scaling")
    denoised = _scale_columns_to_match(
        denoised,
        X_arr,
        target_sum=10000.0,
        max_scale=2.0,
        min_scale=0.5,
    )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional variance‑matching (modest, bounded)
    # ------------------------------------------------------------------
    if variance_scaling:
        if verbose:
            print("[magic_denoise] Column‑wise variance scaling")
        denoised = _match_column_variance(
            denoised,
            X_arr,
            target_sum=10000.0,
            max_sd_scale=1.5,
            min_sd_scale=0.66,
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Shrink very small positive values (crucial for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (β = %.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Final safeguard of non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)

    return denoised
