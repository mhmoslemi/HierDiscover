# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (v5)
# --------------------------------------------------------------

import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
from sklearn.utils.extmath import randomized_svd

# ------------------------------------------------------------------
# Helper functions (must stay top‑level for the contest)
# ------------------------------------------------------------------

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
    Falls back to standard deviation when MAD≈0.
    """
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    scale = mad * 1.4826               # MAD → σ for a normal distribution
    std = np.std(X, axis=0)
    scale = np.where(scale > eps, scale, std)
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_weighted_average(data, diff_op, n_iter, weight_decay=1.0):
    """
    Weighted average of the diffusion trajectory.
    weight_i ∝ weight_decay**i   (i = 0 … n_iter).  When weight_decay=1
    the average is uniform (the original MAGIC behaviour).
    """
    cur = data.astype(np.float64, copy=True)
    acc = cur * (weight_decay ** 0)   # i == 0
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


def _shrink_small_values_per_gene(X, beta_vec):
    """
    Gene‑wise shrinkage of tiny positive entries.
    Implements   x → x²/(x+β_i)   for each gene i.
    beta_vec must have length = n_genes.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    # Broadcast beta over rows
    beta_mat = beta_vec[None, :]                     # shape (1, n_genes)
    # Add a tiny epsilon to avoid 0/0 when β_i = 0 and X = 0
    eps = 1e-12
    out = np.square(X) / (X + beta_mat + eps)
    # Zero stays zero (the formula already yields 0 for X=0)
    return out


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
    beta_shrink: float = 0.2,          # base β for per‑gene shrinkage
    alpha: float = 0.7,                # diffusion weight scaling
    gamma: float = 1.0,                # detection exponent
    # feature scaling
    scale_features: bool = True,
    robust_scale: bool = True,
    # diffusion weighting (exponential decay across the trajectory)
    diffusion_weight_decay: float = 1.0,
    # optional low‑rank post‑processing
    svd_dim: int = 30,
    svd_random_state=None,
    # misc
    detection_threshold: float = 0.05,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion with *reversed* normalisation, gene‑wise blending, adaptive
    shrinkage of tiny predictions and an optional low‑rank post‑processing
    step.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : passed to
        ``graphtools.Graph``.
    beta_shrink : float, default 0.2
        Baseline shrinkage strength.  The actual β used for gene *i* is
        ``beta_shrink * (1 - detection_i)``.
    alpha, gamma : float, default 0.7 / 1.0
        Gene‑wise diffusion weight = α·detectionᵞ .
    scale_features : bool, default True
        Whether to scale genes before graph construction.
    robust_scale : bool, default True
        Use a MAD‑based robust scaling instead of standard‑deviation scaling.
    diffusion_weight_decay : float, default 1.0
        Exponential weighting factor for the diffusion trajectory.
        1.0 ⇒ uniform averaging (the classic MAGIC setting).
    svd_dim : int, default 30
        Number of components for the optional low‑rank reconstruction
        (set to 0 to skip this step).
    detection_threshold : float, default 0.05
        Minimum detection fraction for performing the calibration step.
    verbose : bool, default False
        Print progress information.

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
        data = graph.data_nu          # Nystrom‑approximated feature matrix
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣  Diffuse and combine diffusion steps (weighted average)
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data, diff_op, n_iter=t, weight_decay=diffusion_weight_decay
        )
        if verbose:
            print("[magic_denoise] Diffusion completed (t=%d, decay=%.2f)" %
                  (t, diffusion_weight_decay))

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
    diffused_sqrt = diffused_scaled * gene_scale  # broadcasting

    # --------------------------------------------------------------
    # 8️⃣  Calibration of the diffused signal (align to observed non‑zeros)
    # --------------------------------------------------------------
    mask = X_arr > 0
    mask_f = mask.astype(np.float64)

    # Per‑gene detection fraction
    detection = mask_f.mean(axis=0)      # shape (n_genes,)

    # Compute per‑gene calibration ratio
    eps = 1e-12
    num = (X_sqrt * mask_f).sum(axis=0)
    den = ((diffused_sqrt + eps) * mask_f).sum(axis=0)
    ratio = np.where(den > 0, num / den, 1.0)

    # Avoid extreme corrections for barely detected genes
    ratio = np.where(detection > detection_threshold, ratio, 1.0)

    diffused_sqrt *= ratio   # calibrated diffused signal

    # --------------------------------------------------------------
    # 9️⃣  Gene‑wise detection fractions and adaptive diffusion weight
    # --------------------------------------------------------------
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(gamma if gamma > 0 else 1.0)

    weight_gene = alpha * np.power(detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # ∈[0,1]

    # --------------------------------------------------------------
    # 🔟  Blend raw and calibrated diffused sqrt‑values gene‑wise
    # --------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # --------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt,
        rescale=1.0,
        return_library_size=True,
    )  # rows sum to 1, libsize_sqrt = sum_i sqrt(count_i)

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
    np.maximum(denoised, 0, out=denoised)   # guard against negative artefacts

    # --------------------------------------------------------------
    # 1️⃣4️⃣ Gene‑wise shrinkage of tiny positive values (critical for Poisson)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        # β_i = β_base * (1 - detection_i)   → more aggressive on low‑detect genes
        beta_vec = beta_shrink * (1.0 - detection)
        # ensure β_i is never exactly zero for numerical stability (handled inside)
        if verbose:
            print("[magic_denoise] Gene‑wise shrinkage (base β={})".format(beta_shrink))
        denoised = _shrink_small_values_per_gene(denoised, beta_vec)

    # --------------------------------------------------------------
    # 1️⃣5️⃣ Return dense array with the same shape as the input.
    # --------------------------------------------------------------
    return denoised
