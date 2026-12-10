# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser  (v5) – 2026
# --------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
from sklearn.utils.extmath import randomized_svd
from sklearn.decomposition import NMF
import warnings


# ------------------------------------------------------------------
# Helper functions (must stay at module top level)
# ------------------------------------------------------------------

def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Smoothly compress very small positive entries while leaving larger ones
    unchanged.  The mapping  x → x²/(x+β) reduces the Poisson NLL for
    near‑zero predictions.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12):
    """Standard‑scale each gene (column) to unit variance."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12):
    """
    Robust per‑gene scaling using the median absolute deviation (MAD).
    For genes with MAD≈0 we fall back to the standard deviation.
    """
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    # MAD → σ estimate for a normal distribution
    scale = mad * 1.4826
    # fallback to std where MAD is too small
    std = np.std(X, axis=0)
    scale = np.where(scale > eps, scale, std)
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_weighted_average(data, diff_op, n_iter, weight_decay=1.0):
    """
    Compute a weighted average of the diffusion trajectory.
    weight_i ∝ weight_decay**i   (i = 0 … n_iter).
    When weight_decay=1.0 the average reduces to the uniform mean used
    by the original MAGIC.
    """
    cur = data.astype(np.float64, copy=True)
    acc = cur * (weight_decay ** 0)      # i == 0
    weight_sum = weight_decay ** 0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)               # one diffusion step
        w = weight_decay ** i
        acc += w * cur
        weight_sum += w

    return acc / weight_sum


def _lowrank_approx(X, n_components=30, random_state=None):
    """
    Low‑rank reconstruction of a dense matrix via randomized SVD.
    The reconstruction is forced to be non‑negative and rows are
    re‑normalised to sum to one (required after the SVD step).
    """
    if n_components <= 0 or n_components >= min(X.shape):
        return X
    U, S, Vt = randomized_svd(
        X,
        n_components=n_components,
        n_iter=5,
        random_state=random_state,
    )
    X_approx = (U * S) @ Vt
    X_approx[X_approx < 0] = 0.0
    row_sums = X_approx.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return X_approx / row_sums


def _median_calibration(raw_sqrt, diffused_sqrt, mask, detection, min_det=0.05):
    """
    Compute a per‑gene calibration factor based on the median of the
    non‑zero entries.  The factor is clipped to a sensible range so that
    outliers do not dominate the calibration.
    """
    # Median of raw sqrt values on the non‑zero mask
    raw_median = np.median(np.where(mask, raw_sqrt, np.nan), axis=0)
    diff_median = np.median(np.where(mask, diffused_sqrt, np.nan), axis=0)

    # Where a gene has no detection, keep a factor of 1
    raw_median = np.where(np.isnan(raw_median), 0.0, raw_median)
    diff_median = np.where(np.isnan(diff_median) | (diff_median == 0), 1.0, diff_median)

    ratio = raw_median / diff_median
    # Avoid crazy up/down‑scaling
    ratio = np.clip(ratio, 0.5, 2.0)
    # Do not calibrate extremely low‑detected genes
    ratio = np.where(detection > min_det, ratio, 1.0)
    return ratio


# ------------------------------------------------------------------
#  Main denoising function
# ------------------------------------------------------------------

def magic_denoise(
    X,
    # graph‑construction parameters
    knn: int = 15,
    t: int = 5,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # blending / shrinkage
    beta_shrink: float = 0.06,
    alpha: float = 0.8,           # higher → more diffusion influence
    gamma: float = 1.2,
    # feature scaling
    scale_features: bool = False,
    robust_scale: bool = True,
    # diffusion weighting (exponential decay across the trajectory)
    diffusion_weight_decay: float = 0.95,
    # optional low‑rank post‑processing
    svd_dim: int = 80,
    svd_random_state=None,
    # misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion with reverse normalisation, robust median calibration,
    per‑gene adaptive blending and an optional low‑rank reconstruction.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : passed to
        ``graphtools.Graph``.

    beta_shrink : float, default 0.06
        Strength of the final shrinkage (x²/(x+β)).  Set to 0 to disable.

    alpha, gamma : float, default 0.8 / 1.2
        Gene‑wise diffusion weight = α·detectionᵞ  (α∈[0,1]).

    scale_features : bool, default False
        Whether to scale genes before graph construction.  Empirically,
        leaving the √‑transformed data unscaled gives a more reliable neighbour
        graph for the Poisson‑constrained task.

    robust_scale : bool, default True
        Use a MAD‑based robust scaling instead of standard‑deviation scaling.
        Ignored when ``scale_features=False``.

    diffusion_weight_decay : float, default 0.95
        Exponential weighting factor for the diffusion trajectory.
        Values > 1 emphasise later steps; < 1 emphasise early steps.

    svd_dim : int, default 80
        Number of components for the optional low‑rank reconstruction
        (set to 0 to skip this step).

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform – Freeman–Tukey (√(x+½))
    # ------------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance or robust MAD)
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_robust(X_sqrt)
        else:
            X_scaled, gene_scale = _scale_features_std(X_sqrt)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph on the (scaled) data
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Choose the matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu  # Nystrom‑approximated data matrix
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse and combine diffusion steps (weighted average)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data, diff_op, n_iter=t, weight_decay=diffusion_weight_decay
        )
    # else: keep original data (no diffusion)

    # ------------------------------------------------------------------
    # 6️⃣  Map back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣  Undo the per‑gene scaling (back to √‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # broadcasting

    # ------------------------------------------------------------------
    # 8️⃣  Robust per‑gene calibration (median‑based)
    # ------------------------------------------------------------------
    mask = X_arr > 0               # non‑zero entries only
    detection = mask.mean(axis=0)  # fraction of cells where gene is seen
    ratio = _median_calibration(X_sqrt, diffused_sqrt, mask, detection)

    diffused_sqrt = diffused_sqrt * ratio   # calibrated diffused signal

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise detection fractions and adaptive diffusion weight
    # ------------------------------------------------------------------
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(max(gamma, 0.0))

    weight_gene = alpha * np.power(detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)  # ∈[0,1]

    # ------------------------------------------------------------------
    # 🔟  Blend raw and calibrated diffused √‑values gene‑wise
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Library‑size normalisation (rows → sum = 1) – keep √‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )  # rows sum to 1, libsize_sqrt = √‑library size per cell

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Optional low‑rank reconstruction (denoises residual noise)
    # ------------------------------------------------------------------
    if svd_dim and svd_dim > 0:
        if verbose:
            print("[magic_denoise] Low‑rank SVD (k=%d)" % svd_dim)
        blended_norm = _lowrank_approx(
            blended_norm, n_components=svd_dim, random_state=svd_random_state
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Inverse Freeman–Tukey transform + restore original library size
    # ------------------------------------------------------------------
    # Recover the √‑scale expression for each cell
    pred_sqrt = blended_norm * libsize_sqrt[:, None]   # shape (cells, genes)

    # Invert the √‑transform (x → x² − 0.5).  Values below zero are set to zero.
    denoised = np.square(pred_sqrt) - offset
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Optional shrinkage of tiny positive values (crucial for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (β={})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣ Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
