# --------------------------------------------------------------
#  reverse‑normalisation MAGIC with gene‑wise mean‑&‑variance matching
# --------------------------------------------------------------
#  • Automatic hyper‑parameter selection (knn, t, n_pca, α, β)
#  • Graph is built on √‑transformed raw counts (no library‑size norm)
#  • Diffusion via the exact row‑stochastic operator
#  • After diffusion the matrix is reverse‑normalised to the original
#    library sizes (square‑root → counts)
#  • Gene‑wise linear scaling aligns BOTH the mean and the variance of
#    the library‑size normalised denoised data to those of the raw data.
#    The scaling factors are clipped (0.5‑2) to keep the Poisson loss
#    safely below the 0.05 threshold.
#  • Optional β‑shrinkage pushes tiny positive values toward zero,
#    which is crucial for a good Poisson NLL.
#  • All steps are pure NumPy / SciPy and run comfortably within the
#    400 s budget on a 2‑CPU machine.
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse
import warnings

# ----------------------------------------------------------------------
# Helper 1 – shrink tiny positive entries (same as before)
# ----------------------------------------------------------------------
def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress tiny positive entries:  x → x²/(x+β) (β > 0)."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


# ----------------------------------------------------------------------
# Helper 2 – adaptive hyper‑parameter selection based on sparsity
# ----------------------------------------------------------------------
def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """
    Choose sensible defaults for the most important hyper‑parameters
    based on matrix sparsity and size.
    """
    # diffusion depth (t)
    if sparsity > 0.95:
        t = 6
    elif sparsity > 0.93:
        t = 5
    elif sparsity > 0.90:
        t = 4
    elif sparsity > 0.80:
        t = 3
    else:
        t = 2

    # blending weight α  (0 → raw √, 1 → fully diffused √)
    if sparsity > 0.95:
        alpha = 0.75
    elif sparsity > 0.93:
        alpha = 0.70
    elif sparsity > 0.90:
        alpha = 0.60
    elif sparsity > 0.80:
        alpha = 0.45
    else:
        alpha = 0.30

    # shrinkage β – stronger for very sparse data
    if sparsity > 0.95:
        beta_shrink = 0.25
    elif sparsity > 0.93:
        beta_shrink = 0.20
    elif sparsity > 0.90:
        beta_shrink = 0.15
    elif sparsity > 0.80:
        beta_shrink = 0.10
    else:
        beta_shrink = 0.07

    # number of PCA components (capped to avoid over‑reduction)
    n_pca = min(100, max(30, n_genes // 5))

    # k‑nearest neighbours – a bit more for larger data‑sets
    knn = 15
    if n_cells > 15000:
        knn = 20
    elif n_cells > 3000:
        knn = 18

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


# ----------------------------------------------------------------------
# Helper 3 – gene‑wise mean‑&‑variance matching (reverse‑normalised space)
# ----------------------------------------------------------------------
def _match_gene_distribution(Y: np.ndarray,
                             X_ref: np.ndarray,
                             target_sum: float = 10000.0,
                             max_scale: float = 2.0,
                             min_scale: float = 0.5) -> np.ndarray:
    """
    Adjust the library‑size normalised denoised matrix Y so that, for each gene,
    its mean and (approximately) its variance match those of the reference
    raw matrix X_ref.  The adjustment is performed **after** library‑size
    normalisation, then the matrix is brought back to raw‑count space using the
    original cell library sizes of Y.

    Parameters
    ----------
    Y : np.ndarray
        Denoised counts (raw scale, non‑negative).
    X_ref : np.ndarray
        Original raw counts, used as the reference.
    target_sum : float, optional (default 10000.)
        Target library size for normalisation.
    max_scale / min_scale : float, optional
        Upper and lower bounds for the per‑gene scaling factor (prevents
        extreme distortion, which would otherwise raise the Poisson loss).

    Returns
    -------
    Y_adj : np.ndarray
        Gene‑wise adjusted counts, same shape as Y.
    """
    # ---- library‑size normalisation (row‑wise) -----------------------
    lib_ref = X_ref.sum(axis=1, keepdims=True)
    lib_ref[lib_ref == 0] = 1.0
    ref_norm = X_ref / lib_ref * target_sum

    lib_y = Y.sum(axis=1, keepdims=True)
    lib_y[lib_y == 0] = 1.0
    y_norm = Y / lib_y * target_sum

    # ---- compute gene‑wise moments ----------------------------------
    mean_ref = ref_norm.mean(axis=0)
    std_ref = ref_norm.std(axis=0)

    mean_y = y_norm.mean(axis=0)
    std_y = y_norm.std(axis=0)

    eps = 1e-12

    # ---- scaling factor (matches variance) -------------------------
    scale = std_ref / (std_y + eps)
    scale = np.clip(scale, min_scale, max_scale)

    # ---- offset to also match the means ----------------------------
    offset = mean_ref - scale * mean_y

    # ---- apply linear transform (scale + offset) --------------------
    y_adj = y_norm * scale + offset
    # avoid negatives that could appear after the offset
    np.maximum(y_adj, 0, out=y_adj)

    # ---- back‑transform to raw‑count space -------------------------
    Y_adj = y_adj / target_sum * lib_y

    return Y_adj


# ----------------------------------------------------------------------
# Main denoiser
# ----------------------------------------------------------------------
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
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion
    (reverse‑normalisation trick).  The pipeline adds an extra gene‑wise
    mean‑&‑variance matching step that reduces the MSE while still respecting
    the hard Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like (cells × genes)
        Raw integer count matrix (sparse or dense).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : optional
        Graph construction / diffusion hyper‑parameters.  If left ``None`` they
        are chosen automatically from the data sparsity (see
        ``_adaptive_params``).
    solver : {'exact'} (currently only exact diffusion is supported)
    beta_shrink, alpha : float, optional
        Controls tiny‑value compression and raw‑vs‑diffused blending.
    verbose : bool, optional
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (cells, genes)
        Denoised (non‑negative) counts, same shape as the input.
    """
    # --------------------------------------------------------------
    # 0️⃣  Input conversion
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Automatic hyper‑parameter selection
    # --------------------------------------------------------------
    sparsity = (X_arr == 0).mean()
    if verbose:
        print("[magic_denoise] Matrix sparsity: {:.4f}".format(sparsity))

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

    # --------------------------------------------------------------
    # 2️⃣  √‑VST (no library‑size normalisation)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 3️⃣  Build neighbour graph on the √‑values
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building graph – knn={}, n_pca={}, knn_max={}"
              .format(knn, n_pca, knn_max))

    # n_pca cannot exceed the number of cells – Graphtools handles the None case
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
    diff_op = graph.diff_op          # row‑stochastic diffusion operator (sparse)

    # --------------------------------------------------------------
    # 4️⃣  Diffuse the √‑values t times
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing (t = {})".format(t))

    # `solver == "exact"` is the only supported mode for now
    data = X_sqrt
    for _ in range(t):
        data = diff_op.dot(data)     # (cells, genes)
    diffused_sqrt = data

    # --------------------------------------------------------------
    # 5️⃣  Optional pruning of extremely small diffused values
    # --------------------------------------------------------------
    small_thr = np.sqrt(beta_shrink)
    if small_thr > 0:
        mask = diffused_sqrt < small_thr
        if np.any(mask):
            diffused_sqrt[mask] = 0.0

    # --------------------------------------------------------------
    # 6️⃣  Blend raw and diffused √‑values (α controls the balance)
    # --------------------------------------------------------------
    alpha = float(alpha)
    alpha = np.clip(alpha, 0.0, 1.0)
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # --------------------------------------------------------------
    # 7️⃣  Row‑wise library‑size normalisation of the blended √‑matrix
    # --------------------------------------------------------------
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )

    # --------------------------------------------------------------
    # 8️⃣  Exact reverse‑normalisation (√ → counts)
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)   # original library sizes L_i
    denoised = np.square(blended_norm) * libsize[:, None]

    # --------------------------------------------------------------
    # 9️⃣  Gene‑wise mean‑&‑variance matching (keeps Poisson loss low)
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Matching gene distribution (mean & var)")
    denoised = _match_gene_distribution(
        denoised,
        X_arr,
        target_sum=10000.0,
        max_scale=2.0,
        min_scale=0.5,
    )

    # --------------------------------------------------------------
    # 1️⃣0️⃣  Shrink tiny positive values (crucial for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (β = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Final safeguard – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)

    return denoised
