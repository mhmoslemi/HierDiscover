# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress tiny positive entries:  x → x²/(x+β)  (β > 0)."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """
    Choose sensible defaults for the most important hyper‑parameters
    based on matrix sparsity.
    """
    # diffusion depth (t)
    if sparsity > 0.94:
        t = 6
    elif sparsity > 0.92:
        t = 5
    elif sparsity > 0.90:
        t = 4
    elif sparsity > 0.80:
        t = 3
    else:
        t = 2

    # blending weight α  (0 → raw √, 1 → fully diffused √)
    if sparsity > 0.94:
        alpha = 0.75
    elif sparsity > 0.92:
        alpha = 0.70
    elif sparsity > 0.90:
        alpha = 0.60
    elif sparsity > 0.80:
        alpha = 0.45
    else:
        alpha = 0.30

    # shrinkage β – stronger when data are sparser
    if sparsity > 0.94:
        beta_shrink = 0.22
    elif sparsity > 0.92:
        beta_shrink = 0.18
    elif sparsity > 0.90:
        beta_shrink = 0.15
    elif sparsity > 0.80:
        beta_shrink = 0.10
    else:
        beta_shrink = 0.07

    # PCA components – keep a reasonable ceiling
    n_pca = min(100, max(30, n_genes // 5))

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
    Column‑wise scaling so that the gene‑wise averages after
    library‑size normalisation match those of a reference matrix (the raw counts).
    The scaling factors are clipped to avoid extreme distortions.
    """
    # reference – raw counts
    lib_ref = X_ref.sum(axis=1)
    lib_ref[lib_ref == 0] = 1.0          # safety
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


def _select_hvgs(X_sqrt: np.ndarray,
                 max_hvgs: int = 3000,
                 min_hvgs: int = 500) -> np.ndarray:
    """
    Return indices of highly‑variable genes based on dispersion (var/mean).
    The number of HVGs is data‑driven (≈20 % of genes, limited to [min_hvgs,
    max_hvgs]).
    """
    n_cells, n_genes = X_sqrt.shape
    if n_genes <= max_hvgs:
        return np.arange(n_genes)

    mean = X_sqrt.mean(axis=0)
    var = X_sqrt.var(axis=0)
    eps = 1e-12
    dispersion = var / (mean + eps)

    idx = np.argsort(-dispersion)  # descending
    n_selected = min(max_hvgs, max(min_hvgs, int(0.2 * n_genes)))
    return idx[:n_selected]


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
    n_hvg: int = None,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style diffusion.

    Core innovations over the baseline implementation:
      • Diffusion is performed only on a set of highly‑variable genes (HVGs).
      • Hyper‑parameters (t, α, β) are automatically adapted to matrix sparsity.
      • Gene‑wise scaling aligns the denoised library‑size normalised means
        with those of the raw data (reducing MSE while keeping Poisson loss safe).
      • Small‑value compression (`_shrink_small_values`) mitigates Poisson NLL.

    Parameters
    ----------
    X : array‑like (cells × genes)
        Raw UMI count matrix (sparse or dense).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs,
    beta_shrink, alpha, n_hvg : optional hyper‑parameters (see description).
    verbose : bool, default False
        If True, prints progress information.

    Returns
    -------
    denoised_X : np.ndarray
        Denoised count matrix of the same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float matrix (preserve original library sizes)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    if n_cells == 0 or n_genes == 0:
        return np.zeros_like(X_arr)

    # ------------------------------------------------------------------
    # 1️⃣  Estimate sparsity and select adaptive hyper‑parameters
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
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 2️⃣  √‑VST (no library‑size normalisation)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 3️⃣  Select highly‑variable genes for diffusion
    # ------------------------------------------------------------------
    hvgs_idx = _select_hvgs(
        X_sqrt,
        max_hvgs=n_hvg if n_hvg is not None else 3000,
        min_hvgs=500,
    )
    if verbose:
        print("[magic_denoise] Selected {} highly‑variable genes".format(len(hvgs_idx)))

    X_sqrt_hvg = X_sqrt[:, hvgs_idx]

    # ------------------------------------------------------------------
    # 4️⃣  Build neighbour graph on the √‑values of HVGs (reverse‑normalisation)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building graph (knn=%d, n_pca=%d, knn_max=%d)" %
              (knn, n_pca, knn_max))

    graph = graphtools.Graph(
        X_sqrt_hvg,
        n_pca=n_pca if X_sqrt_hvg.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the √‑values of HVGs t times
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing (t=%d)" % t)

    data = X_sqrt_hvg if solver == "exact" else graph.data_nu
    for _ in range(t):
        data = diff_op.dot(data)
    diffused_hvg = data if solver == "exact" else graph.inverse_transform(data)

    # ------------------------------------------------------------------
    # 6️⃣  Optional pruning of extremely small diffused √‑values
    # ------------------------------------------------------------------
    small_thr = np.sqrt(beta_shrink)
    if small_thr > 0:
        mask = diffused_hvg < small_thr
        if np.any(mask):
            diffused_hvg[mask] = 0.0

    # ------------------------------------------------------------------
    # 7️⃣  Merge diffused HVGs back into a full‑matrix
    # ------------------------------------------------------------------
    diffused_full = np.copy(X_sqrt)
    diffused_full[:, hvgs_idx] = diffused_hvg

    # ------------------------------------------------------------------
    # 8️⃣  Linear blend of raw and diffused √‑values (controlled by α)
    # ------------------------------------------------------------------
    alpha = float(alpha)
    alpha = np.clip(alpha, 0.0, 1.0)
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_full

    # ------------------------------------------------------------------
    # 9️⃣  Row‑wise library‑size normalisation of the √‑matrix
    # ------------------------------------------------------------------
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )

    # ------------------------------------------------------------------
    # 🔟  Reverse‑normalisation (√ → counts) using original library sizes
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)        # original per‑cell totals
    denoised = np.square(blended_norm) * libsize[:, None]

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Guard against negative values introduced by rounding errors
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise scaling to match library‑size normalised gene means
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Scaling columns to match raw library‑size means")
    denoised = _scale_columns_to_match(
        denoised,
        X_arr,
        target_sum=10000.0,
        max_scale=2.0,
        min_scale=0.5,
    )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Shrink very small positive values (crucial for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (β = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Final non‑negativity safeguard
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)

    return denoised
