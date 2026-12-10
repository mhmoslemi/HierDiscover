# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse

# ------------------------------------------------------------------
# Helper 1 – soft shrinkage of tiny positive entries
# ------------------------------------------------------------------
def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Apply x -> x**2/(x+beta) to all positive entries (zeros stay zero)."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


# ------------------------------------------------------------------
# Helper 2 – adaptive selection of hyper‑parameters from sparsity
# ------------------------------------------------------------------
def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """
    Heuristics that work well on typical PBMC‑size data.
    Returns a dict with keys:
    t, alpha, beta_shrink, n_pca, knn, decay
    """
    # diffusion steps (t) – a little deeper when data are very sparse
    if sparsity > 0.90:
        t = 5
    elif sparsity > 0.80:
        t = 4
    else:
        t = 3

    # blending weight α (0 = raw √, 1 = fully diffused √)
    if sparsity > 0.90:
        alpha = 0.35
    elif sparsity > 0.80:
        alpha = 0.45
    else:
        alpha = 0.55

    # shrinkage β – stronger for sparser data
    if sparsity > 0.90:
        beta_shrink = 0.18
    elif sparsity > 0.80:
        beta_shrink = 0.13
    else:
        beta_shrink = 0.08

    # number of PCA components – never more than genes‑1, capped at 80
    n_pca = min(80, max(20, n_genes // 4))

    # knn – bigger neighbourhood for very large or sparse matrices
    knn = 15
    if n_cells > 15000:
        knn = 20
    if sparsity > 0.90:
        knn += 5

    # graph decay – tighter (smaller) for sparse data to keep neighbors local
    if sparsity > 0.90:
        decay = 0.6
    elif sparsity > 0.80:
        decay = 0.8
    else:
        decay = 1.2

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn, decay=decay)


# ------------------------------------------------------------------
# Helper 3 – weighted average diffusion (early steps get larger weight)
# ------------------------------------------------------------------
def _weighted_average_diffusion(diff_op: sparse.spmatrix,
                               X: np.ndarray,
                               steps: int) -> np.ndarray:
    """
    Compute  Σ_{k=0}^{t} w_k·P^k·X  / Σ w_k
    with weights w_k = 1/(k+1) (larger weight for early diffusion steps).
    """
    # weight for step 0
    weights = 1.0 / (np.arange(steps + 1, dtype=np.float64) + 1.0)
    norm = weights.sum()

    # accumulator
    accum = X.astype(np.float64, copy=True) * weights[0]
    cur = X
    for k in range(1, steps + 1):
        cur = diff_op.dot(cur)          # sparse‑dense multiplication
        accum += cur * weights[k]
    return accum / norm


# ------------------------------------------------------------------
# Helper 4 – per‑gene scaling of the diffused matrix
# ------------------------------------------------------------------
def _gene_scaling_factors(raw_means: np.ndarray,
                          diff_means: np.ndarray,
                          min_raw: float = 0.01,
                          lower: float = 0.5,
                          upper: float = 2.0) -> np.ndarray:
    """
    Compute scaling factors = raw_mean / diff_mean for genes whose raw mean
    exceeds ``min_raw``. Factors are clipped to [lower, upper] to avoid extreme
    amplification or excessive shrinkage.
    """
    scaling = np.ones_like(raw_means, dtype=np.float64)
    mask = raw_means > min_raw
    # avoid division by zero
    scaling[mask] = raw_means[mask] / (diff_means[mask] + 1e-12)
    scaling = np.clip(scaling, lower, upper)
    return scaling


# ------------------------------------------------------------------
# Core function – returns a denoised count matrix of the same shape as X
# ------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = None,
    t: int = None,
    n_pca: int = None,
    solver: str = "exact",
    decay: float = None,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = None,
    alpha: float = None,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style diffusion.
    The implementation follows the “reverse‑normalisation” trick
    (√‑VST → graph on raw values → reverse library‑size scaling) and adds several
    data‑driven refinements (adaptive hyper‑parameters, weighted diffusion,
    gene‑wise mean scaling, two‑stage shrinkage).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.  If omitted they are
        inferred from the data via :func:`_adaptive_params`.
    beta_shrink : float, optional
        Strength of the final shrinkage.  If ``None`` it is set automatically.
    alpha : float, optional
        Linear mixing weight for the diffused signal (0 → keep raw √‑counts,
        1 → use the fully diffused √‑counts).  If ``None`` it is set automatically.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert to dense float array (required for sqrt & diffusion)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Estimate sparsity and obtain adaptive hyper‑parameters
    # --------------------------------------------------------------
    sparsity = np.mean(X_arr == 0)
    if verbose:
        print("[magic_denoise] Matrix sparsity: {:.3f}".format(sparsity))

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
    if decay is None:
        decay = adaptive["decay"]
    if knn_max is None:
        knn_max = knn * 3

    # Clamp alpha to [0,1] (safety)
    alpha = max(0.0, min(1.0, float(alpha)))

    if verbose:
        print("[magic_denoise] Selected params → t:", t,
              "α:", round(alpha, 3),
              "β_shrink:", round(beta_shrink, 3),
              "knn:", knn, "n_pca:", n_pca,
              "decay:", decay)

    # --------------------------------------------------------------
    # 2️⃣  √‑VST transform (no library‑size normalisation)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 3️⃣  Build k‑NN graph on the √‑values (reverse normalisation)
    # --------------------------------------------------------------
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
    diff_op = graph.diff_op  # row‑stochastic diffusion operator (sparse)

    # --------------------------------------------------------------
    # 4️⃣  Weighted averaged diffusion of √‑values
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Performing weighted averaged diffusion (t=%d)" % t)
    diffused_sqrt = _weighted_average_diffusion(diff_op, X_sqrt, t)

    # --------------------------------------------------------------
    # 5️⃣  Optional gene‑wise mean scaling of the diffused matrix
    # --------------------------------------------------------------
    raw_means = X_sqrt.mean(axis=0)
    diff_means = diffused_sqrt.mean(axis=0)
    gene_factors = _gene_scaling_factors(raw_means, diff_means,
                                         min_raw=0.01,
                                         lower=0.5,
                                         upper=2.0)
    diffused_sqrt *= gene_factors  # broadcasting over cells

    # --------------------------------------------------------------
    # 6️⃣  First prune of extremely small diffused values
    # --------------------------------------------------------------
    small_thr = np.sqrt(beta_shrink)               # heuristic threshold
    if small_thr > 0:
        mask = diffused_sqrt < small_thr
        if np.any(mask):
            diffused_sqrt[mask] = 0.0

    # --------------------------------------------------------------
    # 7️⃣  Linear blend of raw and diffused √‑values (controlled by α)
    # --------------------------------------------------------------
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # --------------------------------------------------------------
    # 8️⃣  Row‑wise library‑size normalisation (rows → sum = 1)
    # --------------------------------------------------------------
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )

    # --------------------------------------------------------------
    # 9️⃣  Exact reverse‑normalisation:
    #     sqrt(Y_ij) = blended_norm_ij * √L_i   →   Y_ij = blended_norm_ij² * L_i
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)   # original library sizes
    denoised = np.square(blended_norm) * libsize[:, None]

    # --------------------------------------------------------------
    # 🔟  Clip negative values that could arise from rounding errors
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Two‑stage shrinkage of tiny positive entries (crucial for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (β = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Return dense denoised matrix
    # --------------------------------------------------------------
    return denoised
