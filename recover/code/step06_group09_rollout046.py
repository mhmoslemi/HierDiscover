# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v5)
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


def _shrink_small_values_per_gene(X: np.ndarray, beta_vec: np.ndarray) -> np.ndarray:
    """
    Gene‑wise smooth compression of tiny positive entries.
    Implements element‑wise mapping  x → x²/(x+β_g)  where β_g is
    gene‑specific.  Zero entries stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    beta = np.asarray(beta_vec, dtype=np.float64, copy=False)
    # broadcasting: beta has shape (n_genes,)
    out = np.where(X > 0, X * X / (X + beta), 0.0)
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
    weight_i ∝ weight_decay ** i   (i = 0 … n_iter).
    When weight_decay = 1 the average reduces to the uniform mean used
    by the original MAGIC.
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


def _median_ratio_calibration(
    X_raw_sqrt: np.ndarray,
    X_diffused_sqrt: np.ndarray,
    mask: np.ndarray,
    detection: np.ndarray,
    detection_thresh: float = 0.05,
) -> np.ndarray:
    """
    Compute a robust per‑gene calibration factor using the median of
    non‑zero entries.  Genes with detection ≤ detection_thresh keep a factor
    of 1.0.
    """
    n_genes = X_raw_sqrt.shape[1]
    ratio = np.ones(n_genes, dtype=np.float64)

    for g in range(n_genes):
        if detection[g] > detection_thresh:
            raw_vals = X_raw_sqrt[mask[:, g], g]
            diff_vals = X_diffused_sqrt[mask[:, g], g]
            # Guard against pathological cases (should not happen)
            if diff_vals.size == 0:
                continue
            med_raw = np.median(raw_vals)
            med_diff = np.median(diff_vals)
            if med_diff > 0:
                ratio[g] = med_raw / med_diff
    return ratio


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
    beta_shrink: float = 0.15,
    alpha: float = 0.6,           # higher value → more diffusion influence
    gamma: float = 1.0,
    # feature scaling
    scale_features: bool = True,
    robust_scale: bool = True,
    # diffusion weighting (exponential decay across the trajectory)
    diffusion_weight_decay: float = 0.9,
    # optional low‑rank post‑processing
    svd_dim: int = 30,
    svd_random_state=None,
    # new knobs (optional)
    detection_threshold: float = 0.05,
    shrinkage_cutoff: float = 0.1,
    calibration: str = "median",  # “median” or “mean”
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using an enhanced MAGIC‑style diffusion
    with reverse normalisation, gene‑wise adaptive blending, robust
    calibration, per‑gene shrinkage and optional low‑rank post‑processing.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Passed to ``graphtools.Graph``.

    beta_shrink : float, default 0.15
        Base strength of the final shrinkage (x²/(x+β)).  The actual β is
        gene‑specific (higher for low‑detected genes).

    alpha, gamma : float, default 0.6 / 1.0
        Gene‑wise diffusion weight = α·detectionᵞ  (α∈[0,1]).
        Larger α gives more diffusion influence.

    scale_features, robust_scale : bool, default True
        Whether to scale genes before graph construction.

    diffusion_weight_decay : float, default 0.9
        Exponential weighting factor for the diffusion trajectory.
        Values >1 emphasise later steps; <1 emphasise early steps.

    svd_dim : int, default 30
        Number of components for the optional low‑rank reconstruction
        (set to 0 to skip this step).

    detection_threshold : float, default 0.05
        Minimum detection fraction for a gene to be calibrated /
        to receive a non‑trivial diffusion weight.

    shrinkage_cutoff : float, default 0.1
        After the β‑shrinkage, any entry smaller than this value is set to
        exactly zero (helps Poisson loss).

    calibration : {"median", "mean"}, default "median"
        Calibration strategy for the diffused signal.  “median” is robust
        and works well on sparse data.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input conversion (dense float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Detection mask and per‑gene detection fractions
    # ------------------------------------------------------------------
    mask = X_arr > 0                     # True where a molecule is observed
    detection = mask.mean(axis=0)        # proportion of cells with >0 per gene

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform – Freeman–Tukey (sqrt(x+½))
    # ------------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 3️⃣  Optional per‑gene scaling (unit variance or robust MAD)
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
    # 4️⃣  Build the k‑NN graph on the (scaled) data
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
    # 5️⃣  Choose the matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu  # Nystrom‑approximated data matrix
    else:
        data = graph.data      # exact data matrix

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse and combine diffusion steps (weighted average)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data, diff_op, n_iter=t, weight_decay=diffusion_weight_decay
        )
    # else: keep original data (no diffusion)

    # ------------------------------------------------------------------
    # 7️⃣  Map back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 8️⃣  Undo the per‑gene scaling (back to sqrt‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # broadcasting

    # ------------------------------------------------------------------
    # 9️⃣  Robust calibration of the diffused signal
    # ------------------------------------------------------------------
    if calibration == "median":
        ratio = _median_ratio_calibration(
            X_raw_sqrt=X_sqrt,
            X_diffused_sqrt=diffused_sqrt,
            mask=mask,
            detection=detection,
            detection_thresh=detection_threshold,
        )
    else:  # fallback to the original mean‑ratio approach
        eps = 1e-12
        num = (X_sqrt * mask.astype(np.float64)).sum(axis=0)
        den = ((diffused_sqrt + eps) * mask.astype(np.float64)).sum(axis=0)
        ratio = np.where(den > 0, num / den, 1.0)
        ratio = np.where(detection > detection_threshold, ratio, 1.0)

    # Apply the calibration factor gene‑wise
    diffused_sqrt = diffused_sqrt * ratio

    # ------------------------------------------------------------------
    # 🔟  Gene‑wise detection fractions and adaptive diffusion weight
    # ------------------------------------------------------------------
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(gamma if gamma > 0 else 1.0)

    weight_gene = alpha * np.power(detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)  # ∈[0,1]

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Blend raw and calibrated diffused sqrt‑values gene‑wise
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )  # rows sum to 1, libsize_sqrt = sqrt(original library size)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Optional low‑rank reconstruction (denoises residual noise)
    # ------------------------------------------------------------------
    if svd_dim and svd_dim > 0:
        if verbose:
            print("[magic_denoise] Low‑rank SVD (k=%d)" % svd_dim)
        blended_norm = _lowrank_approx(
            blended_norm, n_components=svd_dim, random_state=svd_random_state
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Inverse Freeman–Tukey transform + restore original library size
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)   # enforce non‑negativity

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Gene‑wise shrinkage of tiny positive values (crucial for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        # β is larger for low‑detected genes → stronger compression of tiny values
        beta_vec = beta_shrink * (1.0 - detection) + (beta_shrink * 0.1) * detection
        if verbose:
            print("[magic_denoise] Gene‑wise shrinkage (β base={})".format(beta_shrink))
        denoised = _shrink_small_values_per_gene(denoised, beta_vec)

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Hard cutoff of near‑zero predictions (improves Poisson NLL)
    # ------------------------------------------------------------------
    if shrinkage_cutoff > 0.0:
        if verbose:
            print("[magic_denoise] Zero‑cutoff at", shrinkage_cutoff)
        denoised[denoised < shrinkage_cutoff] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣7️⃣  Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
