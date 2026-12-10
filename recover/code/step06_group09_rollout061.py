# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v5)
# --------------------------------------------------------------
#  Author:  ChatGPT – computational‑biology specialist
#  Date:    2026‑12‑10
#  License: MIT (open for the competition)
# --------------------------------------------------------------

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from sklearn.utils.extmath import randomized_svd
import warnings

# ------------------------------------------------------------------
# Helper functions (must stay top‑level – required by the contest rules)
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
    weight_i ∝ weight_decay**i   (i = 0 … n_iter).  When weight_decay = 1.0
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
    # avoid division by zero (unlikely after the above)
    row_sums[row_sums == 0] = 1.0
    return X_approx / row_sums


# ------------------------------------------------------------------
#  Main denoising function
# ------------------------------------------------------------------

def magic_denoise(
    X,
    # --------------------------------------------------------------
    # Graph‑construction parameters
    # --------------------------------------------------------------
    knn: int = 10,
    t: int = 4,                 # number of diffusion steps (used in weighted‑average)
    n_pca: int = 50,            # PCA dimensionality for the Nystrom approximation
    solver: str = "approximate",    # "exact" or "approximate"
    decay: float = 1.0,         # graph decay – kept as in the original code
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    # --------------------------------------------------------------
    # Blending / shrinkage parameters
    # --------------------------------------------------------------
    beta_shrink: float = 0.15,      # final small‑value shrinkage strength
    alpha: float = 0.6,             # base weight of the diffused signal
    gamma: float = 1.0,             # exponent on detection fraction
    delta: float = 0.5,             # exponent on per‑gene mean (new)
    # --------------------------------------------------------------
    # Feature scaling
    # --------------------------------------------------------------
    scale_features: bool = True,
    robust_scale: bool = True,
    # --------------------------------------------------------------
    # Diffusion weighting (exponential decay across trajectory)
    # --------------------------------------------------------------
    diffusion_weight_decay: float = 0.9,
    # --------------------------------------------------------------
    # Optional low‑rank post‑processing
    # --------------------------------------------------------------
    svd_dim: int = 30,
    svd_random_state=None,
    # --------------------------------------------------------------
    # Miscellaneous
    # --------------------------------------------------------------
    offset: float = 0.5,          # Freeman–Tukey offset for the sqrt VST
    det_thresh: float = 0.05,     # detection threshold for the calibration step
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count matrix using an enhanced MAGIC‑style diffusion
    with *reverse* normalisation, adaptive gene‑wise blending, a more faithful
    inverse variance‑stabilising transform and an optional low‑rank
    post‑processing step.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Passed to :class:`graphtools.Graph`.

    beta_shrink
        Strength of the final shrinkage (x²/(x+β)).  Set to 0 to disable.

    alpha, gamma
        Gene‑wise diffusion weight = α·detectionᵞ (α∈[0,1]).

    delta
        Additional weight on the per‑gene mean expression (∝ meanᵟ).  Helps
        to give more smoothing power to highly expressed genes while protecting
        lowly expressed ones.

    scale_features / robust_scale
        Whether and how to scale genes before graph construction.

    diffusion_weight_decay
        Exponential weight applied to successive diffusion steps when a
        weighted‑average is used (defaults to a mild decay).

    svd_dim
        Number of components for the optional low‑rank reconstruction
        (set to 0 to skip this step).

    offset
        Offset added before the sqrt VST (Freeman–Tukey).  The inverse
        transform removes the same offset.

    det_thresh
        Minimum detection fraction for a gene to be calibrated
        (genes detected in <det_thresh cells keep a neutral ratio).

    verbose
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
        print("[magic_denoise] input shape =", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform – Freeman–Tukey (sqrt(x+offset))
    # ------------------------------------------------------------------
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
    diff_op = graph.diff_op                     # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Choose the matrix that will be diffused (Nystrom‑approximated or full)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                     # low‑rank (Nystrom) representation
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
    # 7️⃣  Undo the per‑gene scaling (back to sqrt‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale   # broadcasting

    # ------------------------------------------------------------------
    # 8️⃣  Calibration of the diffused signal (align to observed non‑zeros)
    # ------------------------------------------------------------------
    mask = X_arr > 0
    mask_f = mask.astype(np.float64)

    # Per‑gene ratio: (sum raw_sqrt over non‑zeros) / (sum diffused_sqrt over non‑zeros)
    num = (X_sqrt * mask_f).sum(axis=0)
    den = ((diffused_sqrt + 1e-12) * mask_f).sum(axis=0)
    ratio = np.where(den > 0, num / den, 1.0)

    # Avoid extreme calibration on genes that are detected in very few cells
    detection = mask_f.mean(axis=0)                # fraction of cells with a non‑zero
    ratio = np.where(detection > det_thresh, ratio, 1.0)

    diffused_sqrt = diffused_sqrt * ratio          # calibrated diffused signal

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise detection fractions
    # ------------------------------------------------------------------
    detection = mask_f.mean(axis=0)                # reuse – already computed

    # ------------------------------------------------------------------
    # 🔟  Per‑gene mean expression (in sqrt space) – used for extra weighting
    # ------------------------------------------------------------------
    gene_mean = X_sqrt.mean(axis=0)
    # Normalise to [0,1] to keep the weight bounded
    gene_mean_norm = gene_mean / (gene_mean.max() + 1e-12)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Adaptive blending weight (raw vs diffused)
    # ------------------------------------------------------------------
    # Clip α and γ to sensible ranges
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(gamma if gamma > 0 else 1.0)
    delta = float(delta if delta > 0 else 0.0)

    weight_gene = alpha * np.power(detection, gamma) * np.power(gene_mean_norm, delta)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)          # ensure ∈[0,1]

    # Blend raw and calibrated diffused sqrt‑values gene‑wise
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt,
        rescale=1.0,
        return_library_size=True,
    )  # rows now sum to 1; libsize_sqrt = Σ_j sqrt(x_ij + offset)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Optional low‑rank reconstruction (denoises residual noise)
    # ------------------------------------------------------------------
    if svd_dim and svd_dim > 0:
        if verbose:
            print("[magic_denoise] low‑rank SVD (k = %d)" % svd_dim)
        blended_norm = _lowrank_approx(
            blended_norm,
            n_components=svd_dim,
            random_state=svd_random_state,
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Inverse Freeman–Tukey transform + restore original scaling
    #
    #     B_norm  : rows sum to 1 (sqrt‑space)
    #     s_i     : Σ_j sqrt(x_ij + offset)  (libsize_sqrt)
    #     B_i,j   = B_norm_i,j * s_i        (approximate original sqrt)
    #     x̂_i,j = B_i,j² - offset
    # ------------------------------------------------------------------
    # Protect against accidental zero library size (should not happen)
    libsize_sqrt = np.where(libsize_sqrt <= 0, 1.0, libsize_sqrt)

    # Re‑scale back to the original sqrt magnitude and square
    denoised = np.square(blended_norm * libsize_sqrt[:, None]) - offset
    # Numerical noise can produce tiny negatives – clip to zero
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Optional shrinkage of tiny positive values (crucial for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] shrinkage (β = %g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
