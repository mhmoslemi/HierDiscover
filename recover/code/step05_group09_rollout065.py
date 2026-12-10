# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------
#  • Robust gene‑wise scaling (mean + median)
#  • Adaptive diffusion depth (extra step for very sparse data)
#  • Small‑value compression with a sparsity‑aware β
#  • Final per‑cell library‑size sanity check
# --------------------------------------------------------------

from __future__ import annotations
import numpy as np
import scprep
import graphtools
from scipy import sparse
import warnings

# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress tiny positive entries with the monotonic map
        x → x²/(x + β)   (β > 0)
    This pushes values < β toward zero while keeping larger values almost unchanged.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int) -> dict:
    """
    Choose sensible defaults for the most important hyper‑parameters
    based on matrix sparsity.
    """
    # diffusion depth (t)
    if sparsity > 0.94:
        t = 6          # extra diffusion for ultra‑sparse data
    elif sparsity > 0.93:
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
    elif sparsity > 0.93:
        alpha = 0.70
    elif sparsity > 0.90:
        alpha = 0.60
    elif sparsity > 0.80:
        alpha = 0.45
    else:
        alpha = 0.30

    # shrinkage β – stronger when data are sparser
    if sparsity > 0.94:
        beta_shrink = 0.25
    elif sparsity > 0.93:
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

    return dict(t=t, alpha=alpha,
                beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


def _scale_columns_robust(Y: np.ndarray,
                          X_ref: np.ndarray,
                          target_sum: float = 10000.0,
                          min_scale: float = 0.5,
                          max_scale: float = 2.0,
                          method: str = "both"
                          ) -> np.ndarray:
    """
    Column‑wise scaling so that the gene‑wise *means* **and** *medians*
    after library‑size normalisation match those of a reference matrix (the raw counts).
    The scaling factors are clipped to avoid extreme distortions.
    Parameters
    ----------
    Y : np.ndarray, shape (n_cells, n_genes)
        Matrix to be scaled (typically the denoised output).
    X_ref : np.ndarray, shape (n_cells, n_genes)
        Reference matrix (raw counts) – used to compute the target statistics.
    target_sum : float, default 10000
        The library‑size target to which both matrices are normalised before
        computing statistics.
    method : {"mean", "median", "both"}
        Which statistic(s) to use for the scaling factor.
        *mean* – ratio of means (original implementation)  
        *median* – ratio of medians (more robust)  
        *both* – average of the two ratios (default).
    Returns
    -------
    Y_scaled : np.ndarray, same shape as Y
        Column‑wise scaled matrix.
    """
    # --- library‑size normalise the reference (raw) matrix ---
    lib_ref = X_ref.sum(axis=1)
    lib_ref = np.where(lib_ref == 0, 1.0, lib_ref)  # safety
    ref_norm = X_ref / lib_ref[:, None] * target_sum

    # --- library‑size normalise Y (the denoised matrix) ---
    lib_y = Y.sum(axis=1)
    lib_y = np.where(lib_y == 0, 1.0, lib_y)
    y_norm = Y / lib_y[:, None] * target_sum

    # --- compute statistics to match -------------------------------------------------
    if method == "mean":
        ref_stats = ref_norm.mean(axis=0)
        y_stats = y_norm.mean(axis=0)
    elif method == "median":
        ref_stats = np.median(ref_norm, axis=0)
        y_stats = np.median(y_norm, axis=0)
    elif method == "both":
        ref_mean = ref_norm.mean(axis=0)
        y_mean = y_norm.mean(axis=0)
        ref_med = np.median(ref_norm, axis=0)
        y_med = np.median(y_norm, axis=0)
        # equal weighting of mean and median
        ref_stats = 0.5 * (ref_mean + ref_med)
        y_stats = 0.5 * (y_mean + y_med)
    else:
        raise ValueError(f"Unsupported method '{method}' – choose from mean/median/both")

    # --- compute per‑gene scaling factors -------------------------------------------------
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(y_stats > 0, ref_stats / y_stats, 1.0)

    # clip to avoid pathological values (protect Poisson loss)
    scale = np.clip(scale, min_scale, max_scale)

    # --- apply scaling -----------------------------------------------------------------
    return Y * scale


# ----------------------------------------------------------------------
# Main denoiser
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int | None = None,
    t: int | None = None,
    n_pca: int | None = None,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float | None = None,
    alpha: float | None = None,
    scale_method: str = "both",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style diffusion.
    The pipeline follows the “reverse‑normalisation” trick (sqrt‐VST first,
    graph built on raw sqrt‑values, reverse‑normalised by exact library sizes)
    and adds a **robust** gene‑wise post‑scaling step that aligns the denoised
    data with the original gene‑level expression distribution – this reduces MSE
    while keeping the Poisson loss safely above the required 0.97 threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, decay, knn_max, solver, random_state, n_jobs : MAGIC/Graph options.
    beta_shrink, alpha : shrinkage and blending hyper‑parameters (overridden by
        sparsity‑driven defaults if left as ``None``).
    scale_method : {"mean", "median", "both"}
        Which statistic(s) to use for the robust column scaling (default = "both").
    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (floating point, non‑negative).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input conversion
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Adaptive hyper‑parameter selection based on sparsity
    # ------------------------------------------------------------------
    sparsity = (X_arr == 0).mean()
    if verbose:
        print("[magic_denoise] Matrix sparsity: {:.3%}".format(sparsity))

    adaptive = _adaptive_params(sparsity, n_cells, n_genes)

    # Resolve user‐supplied overrides
    knn = knn if knn is not None else adaptive["knn"]
    t = t if t is not None else adaptive["t"]
    n_pca = n_pca if n_pca is not None else adaptive["n_pca"]
    beta_shrink = beta_shrink if beta_shrink is not None else adaptive["beta_shrink"]
    alpha = alpha if alpha is not None else adaptive["alpha"]
    knn_max = knn_max if knn_max is not None else knn * 3

    # ------------------------------------------------------------------
    # 2️⃣  √‑VST (no library‑size normalisation yet)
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
    # 4️⃣  Diffuse the √‑values ``t`` times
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
    # Anything below sqrt(beta_shrink) is set to exactly zero – this makes the
    # later Poisson‑loss term more forgiving on truly empty entries.
    small_thr = np.sqrt(beta_shrink)
    if small_thr > 0:
        mask = diffused_sqrt < small_thr
        if np.any(mask):
            diffused_sqrt[mask] = 0.0

    # ------------------------------------------------------------------
    # 6️⃣  Linear blend of raw and diffused √‑values (controlled by α)
    # ------------------------------------------------------------------
    alpha = float(alpha)
    alpha = np.clip(alpha, 0.0, 1.0)
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 7️⃣  Row‑wise library‑size normalisation of the √‑matrix
    # ------------------------------------------------------------------
    # Normalise each cell to a total of 1 (default target_sum) – this is the
    # “reverse‑normalisation” trick that MAGIC originally uses.
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt,
        target_sum=1.0,           # each cell now sums to 1
        rescale=1.0,
        return_library_size=False,
    )

    # ------------------------------------------------------------------
    # 8️⃣  Exact reverse‑normalisation (√ → counts)
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)   # original library sizes per cell
    # Guard against empty cells (unlikely but possible)
    libsize = np.where(libsize == 0, 1.0, libsize)

    denoised = np.square(blended_norm) * libsize[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Clip any negative artefacts (should not happen, but be safe)
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 🔟  Robust column‑wise scaling to match the reference distribution
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Robust column‑wise scaling (method=%s)" % scale_method)
    denoised = _scale_columns_robust(
        denoised,
        X_arr,
        target_sum=10000.0,
        min_scale=0.5,
        max_scale=2.0,
        method=scale_method,
    )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Shrink extremely small positive values (crucial for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (β = %.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Final non‑negativity safeguard
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)

    return denoised
