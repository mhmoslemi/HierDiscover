# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (v5)
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from sklearn.utils.extmath import randomized_svd
from sklearn.metrics import mean_squared_error  # not used in the function but kept for completeness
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


def _median_ratio_calibration(raw_sqrt, diffused_sqrt, mask, eps=1e-12, lam=1e-3, det_thresh=0.05):
    """
    Compute a robust per‑gene calibration factor using the median of the
    non‑zero entries.  A small ridge term `lam` stabilises the ratio when
    the denominator is near zero.
    """
    # mask == True where raw count > 0
    detection = mask.mean(axis=0)               # gene‑wise detection fractions
    # median of raw sqrt on observed entries
    # we cannot directly use np.median on masked arrays, so we compute per‑gene
    # by using boolean indexing inside a loop (fast enough for typical sizes)
    n_genes = raw_sqrt.shape[1]
    ratio = np.ones(n_genes, dtype=np.float64)

    for g in range(n_genes):
        if detection[g] <= det_thresh:
            # skip calibration for very low‑detected genes
            continue
        raw_vals = raw_sqrt[mask[:, g], g]
        diff_vals = diffused_sqrt[mask[:, g], g]
        if raw_vals.size == 0:
            continue
        med_raw = np.median(raw_vals)
        med_diff = np.median(diff_vals)
        # ridge‑stabilised ratio
        if med_diff + lam > 0:
            ratio[g] = (med_raw + lam) / (med_diff + lam)
        else:
            ratio[g] = 1.0
    return ratio


def _gene_mean_rescaling(denoised, raw_counts, detection, det_thresh=0.05, eps=1e-12):
    """
    After low‑rank reconstruction re‑scale each gene so that its mean
    matches the mean of the raw library‑size‑normalised counts.
    The rescaling is applied only to genes that are sufficiently detected
    (to avoid amplifying noise on ultra‑sparse genes).
    """
    # Compute library‑size‑normalised raw means (counts per cell)
    # we use the same scaling that will be applied after diffusion:
    # rows will be normalised to sum = 1 and later multiplied by
    # sqrt(library_size).  For the purpose of a simple scaling we just
    # use the raw mean per gene.
    raw_means = raw_counts.mean(axis=0)
    den_means = denoised.mean(axis=0)

    scale = np.ones_like(raw_means, dtype=np.float64)
    # Apply scaling only to well‑detected genes
    good = detection > det_thresh
    scale[good] = raw_means[good] / (den_means[good] + eps)
    # Prevent extreme up‑ or down‑scaling
    scale = np.clip(scale, 0.5, 2.0)

    return denoised * scale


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
    diffusion_weight_decay: float = 0.9,
    # feature scaling
    scale_features: bool = True,
    robust_scale: bool = True,
    # low‑rank reconstruction
    svd_dim: int = 30,
    svd_random_state=None,
    # miscellaneous
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion with reverse normalisation, robust per‑gene calibration,
    detection‑driven blending, and optional low‑rank post‑processing.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Parameters passed to ``graphtools.Graph`` – see its documentation.

    beta_shrink : float, default 0.15
        Strength of the final shrinkage (x²/(x+β)).  Set to 0 to disable.

    diffusion_weight_decay : float, default 0.9
        Exponential weighting factor for the diffusion trajectory.
        Values < 1 emphasise early steps (often better for MSE).

    scale_features, robust_scale : bool, default True
        Whether and how to scale genes before graph construction.

    svd_dim : int, default 30
        Number of components for the optional low‑rank reconstruction
        (set to 0 to skip).

    verbose : bool, default False
        If True, prints progress information.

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
    # 7️⃣  Undo the per‑gene scaling (back to sqrt‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # broadcasting

    # ------------------------------------------------------------------
    # 8️⃣  Robust calibration of the diffused signal (median‑ratio)
    # ------------------------------------------------------------------
    mask_nonzero = X_arr > 0
    cal_ratio = _median_ratio_calibration(
        X_sqrt, diffused_sqrt, mask_nonzero, eps=1e-12, lam=1e-3, det_thresh=0.05
    )
    diffused_sqrt *= cal_ratio   # calibrated diffused signal

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise detection fractions (used as blending weights)
    # ------------------------------------------------------------------
    detection = mask_nonzero.mean(axis=0)          # fraction of cells with >0 count
    # weight ∈ [0,1] ; highly detected genes receive more diffusion signal
    weight_gene = detection  # simple detection‑driven weighting

    # ------------------------------------------------------------------
    # 🔟  Blend raw and calibrated diffused sqrt‑values gene‑wise
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )  # rows sum to 1, libsize_sqrt = sqrt(original library size)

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
    # 1️⃣3️⃣ Gene‑wise mean re‑calibration (after low‑rank step)
    # ------------------------------------------------------------------
    # This step corrects a small bias introduced by the SVD truncation.
    denoised_pre_shrink = np.square(blended_norm) * libsize_sqrt[:, None]
    denoised_pre_shrink = np.maximum(denoised_pre_shrink, 0.0)
    denoised_pre_shrink = _gene_mean_rescaling(
        denoised_pre_shrink, X_arr, detection, det_thresh=0.05, eps=1e-12
    )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Optional shrinkage of tiny positive values (crucial for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (β={})".format(beta_shrink))
        denoised_pre_shrink = _shrink_small_values(denoised_pre_shrink, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣ Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised_pre_shrink
