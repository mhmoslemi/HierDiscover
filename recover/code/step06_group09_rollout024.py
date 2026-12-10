# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (v5) – exact diffusion
# --------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from sklearn.utils.extmath import randomized_svd
import warnings

# ------------------------------------------------------------------
# Helper functions (top‑level – required by the contest rules)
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
    weight_i ∝ weight_decay**i   (i = 0 … n_iter).  When weight_decay=1.0
    the average reduces to the uniform mean used by the original MAGIC.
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


# ------------------------------------------------------------------
#  Main denoising function
# ------------------------------------------------------------------

def magic_denoise(
    X,
    # graph‑construction parameters
    knn: int = 15,
    t: int = 3,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # blending / shrinkage
    beta_shrink: float = 0.08,
    alpha: float = 0.8,           # controls overall diffusion influence
    gamma: float = 2.0,           # exponent on detection fraction
    # feature scaling
    scale_features: bool = True,
    robust_scale: bool = True,
    # diffusion weighting (exponential decay across the trajectory)
    diffusion_weight_decay: float = 0.8,
    # optional low‑rank post‑processing
    svd_dim: int = 30,
    svd_random_state=None,
    # misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using an enhanced MAGIC‑style diffusion
    with **exact** diffusion (no Nystrom approximation), per‑gene adaptive
    blending, calibrated scaling and optional low‑rank refinement.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs : passed to
        ``graphtools.Graph`` (except `t` which controls the diffusion depth).

    beta_shrink : float, default 0.08
        Strength of the final shrinkage (x²/(x+β)).  Small >0 is crucial for the
        Poisson metric; 0 disables shrinkage.

    alpha, gamma : float, default 0.8 / 2.0
        Gene‑wise diffusion weight = α·(detection)ᵞ .  Larger γ puts more weight
        on well‑detected genes.

    scale_features, robust_scale : bool
        Whether to scale genes before graph construction and which scaling
        method to use (MAD‑based if robust_scale=True).

    diffusion_weight_decay : float, default 0.8
        Exponential weighting factor for the diffusion trajectory.
        Values <1 emphasise early steps (less smoothing).

    svd_dim : int, default 30
        Number of components for the optional low‑rank reconstruction (set to
        0 to skip this step).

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
    # 1️⃣  Variance‑stabilising transform – Freeman–Tukey (sqrt(x+½))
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
    diff_op = graph.diff_op          # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse the (scaled) sqrt matrix – exact diffusion
    # ------------------------------------------------------------------
    if t > 0:
        diffused_scaled = _diffuse_weighted_average(
            X_scaled,
            diff_op,
            n_iter=t,
            weight_decay=diffusion_weight_decay,
        )
    else:
        diffused_scaled = X_scaled

    # ------------------------------------------------------------------
    # 5️⃣  Undo the per‑gene scaling (return to sqrt‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # broadcasting

    # ------------------------------------------------------------------
    # 6️⃣  Calibration of the diffused signal (align to observed non‑zeros)
    # ------------------------------------------------------------------
    mask = X_arr > 0
    mask_f = mask.astype(np.float64)
    eps = 1e-12

    # per‑gene sum of raw sqrt over non‑zeros
    num = (X_sqrt * mask_f).sum(axis=0)
    # per‑gene sum of diffused sqrt over the same cells
    den = ((diffused_sqrt + eps) * mask_f).sum(axis=0)

    # raw‑to‑diffused ratio, clipped to avoid extreme correction
    ratio = np.where(den > 0, num / den, 1.0)

    # do not calibrate genes that are barely detected
    detection = mask_f.mean(axis=0)          # fraction of cells with a count
    det_thresh = 0.05
    ratio = np.where(detection > det_thresh, ratio, 1.0)

    # optional extra clipping (empirically stabilises Poisson loss)
    ratio = np.clip(ratio, 0.5, 2.0)

    diffused_sqrt = diffused_sqrt * ratio

    # ------------------------------------------------------------------
    # 7️⃣  Gene‑wise detection fractions and adaptive diffusion weight
    # ------------------------------------------------------------------
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(gamma if gamma > 0 else 1.0)

    # weight ∈[0,1] – more weight for well‑detected genes
    weight_gene = alpha * np.power(detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # safety clip

    # ------------------------------------------------------------------
    # 8️⃣  Blend raw and calibrated diffused sqrt‑values gene‑wise
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 9️⃣  Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt,
        rescale=1.0,
        return_library_size=True,
    )  # rows sum to 1, libsize_sqrt = sqrt(original library size)

    # ------------------------------------------------------------------
    # 🔟  Optional low‑rank reconstruction (denoises residual noise)
    # ------------------------------------------------------------------
    if svd_dim and svd_dim > 0:
        if verbose:
            print("[magic_denoise] Low‑rank SVD (k=%d)" % svd_dim)
        blended_norm = _lowrank_approx(
            blended_norm,
            n_components=svd_dim,
            random_state=svd_random_state,
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Inverse Freeman–Tukey transform + restore original library size
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)  # enforce non‑negativity

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Optional shrinkage of tiny positive values (crucial for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (β={})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
