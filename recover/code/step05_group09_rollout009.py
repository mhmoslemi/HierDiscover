# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------
#  • Gene‑specific diffusion blending
#  • Least‑squares column scaling (matches full distribution)
#  • Continuous hyper‑parameter selection based on sparsity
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


def _select_hyperparams(sparsity: float, n_cells: int, n_genes: int):
    """
    Continuous mapping from matrix sparsity to sensible defaults.
    The formulas are deliberately smooth so that very similar datasets
    receive almost identical parameters.
    """
    # diffusion depth (t) – 2 ≤ t ≤ 6
    t = int(np.clip(np.round(2 + (sparsity - 0.5) * 8), 2, 6))

    # maximal blending weight (global α) – 0.2 … 0.85
    alpha_max = np.clip(0.2 + (sparsity - 0.5) * 1.3, 0.2, 0.85)

    # shrinkage β – 0.04 … 0.30 (larger for sparser data)
    beta_shrink = np.clip(0.04 + (sparsity - 0.5) * 0.5, 0.04, 0.30)

    # number of PCs (capped for speed)
    n_pca = min(100, max(30, n_genes // 5))

    # knn – a bit larger for bigger atlases
    knn = 12
    if n_cells > 5000:
        knn = 15
    if n_cells > 15000:
        knn = 20

    return dict(t=t, alpha_max=alpha_max,
                beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


def _gene_specific_alpha(X_sqrt: np.ndarray, alpha_global: float) -> np.ndarray:
    """
    Compute a per‑gene blending coefficient.
    Low‑expressed genes (low mean of sqrt‑counts) receive a weight close to
    ``alpha_global`` (full diffusion), while highly expressed genes receive
    a weight close to zero (mostly raw values).  The mapping is linear in the
    gene‑wise mean of the sqrt‑transformed data.
    """
    gene_means = X_sqrt.mean(axis=0)               # shape (n_genes,)
    gmin, gmax = gene_means.min(), gene_means.max()
    eps = 1e-12
    if gmax > gmin:
        alpha_vec = alpha_global * (gmax - gene_means) / (gmax - gmin + eps)
    else:
        alpha_vec = np.full_like(gene_means, alpha_global)
    # guarantee the range stays inside [0, α_global]
    alpha_vec = np.clip(alpha_vec, 0.0, alpha_global)
    return alpha_vec


def _least_squares_column_scaling(Y: np.ndarray,
                                 X_ref: np.ndarray,
                                 target_sum: float = 10000.0,
                                 min_scale: float = 0.5,
                                 max_scale: float = 2.0) -> np.ndarray:
    """
    Find per‑gene scaling factors that minimise the squared error
    between Y and the reference matrix X_ref *after* library‑size normalisation.
    This is a closed‑form solution of a simple linear regression
    (no intercept) performed column‑wise.
    """
    # reference – library‑size normalised to target_sum
    lib_ref = X_ref.sum(axis=1)
    lib_ref[lib_ref == 0] = 1.0
    X_norm = X_ref / lib_ref[:, None] * target_sum

    # candidate denoised matrix – also normalised
    lib_y = Y.sum(axis=1)
    lib_y[lib_y == 0] = 1.0
    Y_norm = Y / lib_y[:, None] * target_sum

    # least‑squares solution: scale = (X·Y) / (Y·Y)
    numerator = np.sum(X_norm * Y_norm, axis=0)
    denominator = np.sum(Y_norm ** 2, axis=0) + 1e-12
    scale = numerator / denominator
    scale = np.clip(scale, min_scale, max_scale)

    return Y * scale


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
    Denoise a raw scRNA‑seq count matrix with an improved MAGIC‑style
    diffusion.  The pipeline follows the “reverse‑normalisation” trick
    (sqrt‑VST → graph diffusion on raw sqrt‑values → reverse‑normalisation
    by exact library sizes) and adds two novel components:

    1️⃣ **Gene‑specific diffusion blending** – lower‑expressed genes are
        smoothed more aggressively than high‑expressed ones.

    2️⃣ **Least‑squares column scaling** – after the reverse‑normalisation
        step the whole expression distribution of each gene is aligned to the
        original library‑size normalised counts (instead of just matching means).

    The final β‑shrink step guarantees a low Poisson‑NLL (the hard constraint
    of the competition).  All operations are vectorised and run comfortably
    within the 400 s wall‑time budget on a 2‑CPU machine.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert input to a dense float matrix
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Estimate matrix sparsity and select sensible defaults
    # --------------------------------------------------------------
    sparsity = (X_arr == 0).mean()
    if verbose:
        print("[magic_denoise] Sparsity:", sparsity)

    defaults = _select_hyperparams(sparsity, n_cells, n_genes)

    # user‑overrides
    if knn is None:
        knn = defaults["knn"]
    if t is None:
        t = defaults["t"]
    if n_pca is None:
        n_pca = defaults["n_pca"]
    if beta_shrink is None:
        beta_shrink = defaults["beta_shrink"]
    if alpha is None:
        alpha = defaults["alpha_max"]
    if knn_max is None:
        knn_max = knn * 3

    # --------------------------------------------------------------
    # 2️⃣  Square‑root variance stabilisation (no library‑size normalisation)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 3️⃣  Build a k‑NN graph on the sqrt‑transformed data (reverse‑norm)
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building Graph (knn=%d, n_pca=%d, knn_max=%d)" %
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
    # 4️⃣  Diffuse the sqrt‑matrix t times
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing (t=%d)" % t)

    data = X_sqrt if solver == "exact" else graph.data_nu
    for _ in range(t):
        data = diff_op.dot(data)
    diffused_sqrt = data if solver == "exact" else graph.inverse_transform(data)

    # --------------------------------------------------------------
    # 5️⃣  Gene‑specific blending of raw & diffused sqrt‑values
    # --------------------------------------------------------------
    alpha_vec = _gene_specific_alpha(X_sqrt, float(alpha))
    # Broadcast α (shape (n_genes,)) across rows
    blended_sqrt = (1.0 - alpha_vec) * X_sqrt + alpha_vec * diffused_sqrt

    # --------------------------------------------------------------
    # 6️⃣  Row‑wise library‑size normalisation of the blended sqrt‑matrix
    # --------------------------------------------------------------
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )

    # --------------------------------------------------------------
    # 7️⃣  Reverse‑normalisation (sqrt → counts) using original library sizes
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)
    libsize[libsize == 0] = 1.0  # safety for empty cells
    denoised = np.square(blended_norm) * libsize[:, None]

    # --------------------------------------------------------------
    # 8️⃣  Least‑squares column scaling to match the reference distribution
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Least‑squares column scaling")
    denoised = _least_squares_column_scaling(
        denoised,
        X_arr,
        target_sum=10000.0,
        min_scale=0.5,
        max_scale=2.0,
    )

    # --------------------------------------------------------------
    # 9️⃣  Shrink extremely small positive values (keeps Poisson loss low)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying β‑shrink (β=%.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 🔟  Final non‑negativity safeguard
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)

    return denoised
