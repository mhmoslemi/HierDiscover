# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (updated v5)
# --------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
from sklearn.utils.extmath import randomized_svd
import warnings

# ------------------------------------------------------------------
# Helper functions (must be top‑level)
# ------------------------------------------------------------------

def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Smoothly push tiny positive entries toward zero.
    Mapping:   x  →  x² / (x + β)
    For x << β the result ≈ x²/β → 0.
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
    Compute a weighted (exponential) average of the diffusion trajectory.
    weight_i ∝ weight_decay ** i   (i = 0 … n_iter).
    """
    cur = data.astype(np.float64, copy=True)
    acc = cur * (weight_decay ** 0)  # i == 0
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


# ------------------------------------------------------------------
#  Main denoising function
# ------------------------------------------------------------------

def magic_denoise(
    X,
    # graph‑construction parameters
    knn: int = 10,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # blending / shrinkage
    beta_shrink: float = 0.12,          # stronger shrinkage of tiny values
    alpha: float = 0.7,                 # overall diffusion weight (0‑1)
    gamma: float = 2.0,                 # exponent on (1‑detection)
    # feature scaling
    scale_features: bool = True,
    robust_scale: bool = True,
    # diffusion weighting (exponential decay across the trajectory)
    diffusion_weight_decay: float = 0.85,
    # optional low‑rank post‑processing
    svd_dim: int = 30,
    svd_random_state=None,
    # misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using an enhanced MAGIC‑style diffusion
    with *inverse detection* blending, stronger shrinkage of near‑zero values,
    and an optional low‑rank post‑processing step.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Passed to ``graphtools.Graph``.

    beta_shrink
        Parameter of the ``x²/(x+β)`` shrinkage (β > 0). Smaller β → stronger
        push of tiny values toward zero, which helps the Poisson loss.

    alpha, gamma
        Weight of the diffused component per gene:
        ``w_gene = α·(1‑detection)ᵞ``.
        Low‑detected genes (high dropout) receive a larger diffusion weight.

    scale_features / robust_scale
        Enable per‑gene scaling before graph construction (highly recommended).

    diffusion_weight_decay
        Exponential decay factor for the weighted averaging of diffusion steps.
        Values < 1 emphasise early steps (more smoothing).

    svd_dim
        If > 0, a low‑rank reconstruction (randomised SVD) is performed after
        blending. Set to 0 to skip.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no copy if already float)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform – Freeman–Tukey (sqrt(x+½))
    # --------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)

    # --------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance or robust MAD)
    # --------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_robust(X_sqrt)
        else:
            X_scaled, gene_scale = _scale_features_std(X_sqrt)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph on the (scaled) data
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 4️⃣  Choose the matrix that will be diffused
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu          # Nystrom‑approximated data matrix
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣  Diffuse and combine diffusion steps (exponential weighting)
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data, diff_op, n_iter=t, weight_decay=diffusion_weight_decay
        )
    # else: keep original data (no diffusion)

    # --------------------------------------------------------------
    # 6️⃣  Map back to gene space (inverse Nystrom if needed)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 7️⃣  Undo the per‑gene scaling (back to sqrt‑space)
    # --------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale   # broadcasting

    # --------------------------------------------------------------
    # 8️⃣  Calibration on non‑zero entries (align amplitude)
    # --------------------------------------------------------------
    mask = X_arr > 0                # boolean matrix of observed counts
    mask_f = mask.astype(np.float64)

    # per‑gene ratio = (sum raw_sqrt over non‑zeros) / (sum diffused_sqrt over non‑zeros)
    eps = 1e-12
    num = (X_sqrt * mask_f).sum(axis=0)
    den = ((diffused_sqrt + eps) * mask_f).sum(axis=0)
    ratio = np.where(den > 0, num / den, 1.0)

    # Do not apply extreme calibration to very low‑detected genes
    detection = mask_f.mean(axis=0)          # fraction of cells where gene > 0
    det_thresh = 0.05
    ratio = np.where(detection > det_thresh, ratio, 1.0)

    diffused_sqrt = diffused_sqrt * ratio

    # --------------------------------------------------------------
    # 9️⃣  Gene‑wise detection fractions (used for blending)
    # --------------------------------------------------------------
    detection = mask_f.mean(axis=0)          # reuse from above
    detection = np.clip(detection, 0.0, 1.0)

    # Inverse‑detection weighting: low‑detected genes get a larger diffusion weight
    inv_detection = 1.0 - detection
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(gamma if gamma > 0 else 1.0)
    weight_gene = alpha * np.power(inv_detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # ensures ∈[0,1]

    # --------------------------------------------------------------
    # 🔟  Blend raw and calibrated diffused sqrt‑values gene‑wise
    # --------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # --------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )   # rows sum to 1, libsize_sqrt = sqrt(original library size)

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Optional low‑rank reconstruction (denoises residual noise)
    # --------------------------------------------------------------
    if svd_dim and svd_dim > 0:
        if verbose:
            print("[magic_denoise] Low‑rank SVD (k=%d)" % svd_dim)
        blended_norm = _lowrank_approx(
            blended_norm,
            n_components=svd_dim,
            random_state=svd_random_state,
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Inverse Freeman–Tukey transform + restore original library size
    # --------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣4️⃣ Shrinkage of tiny positive values (crucial for Poisson)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (β={})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣5️⃣ Return dense array with the same shape as the input.
    # --------------------------------------------------------------
    return denoised
