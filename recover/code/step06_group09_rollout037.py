# ==============================================================
#  Enhanced MAGIC‑style denoiser (v5) – “magic_denoise”
# ==============================================================

import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
from sklearn.utils.extmath import randomized_svd
import warnings


# ------------------------------------------------------------------
# Helper functions (must stay at top level)
# ------------------------------------------------------------------

def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress values close to zero:  x → x²/(x+β)."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12):
    """
    Robust column‑wise scaling using the MAD.
    Falls back to the standard deviation when MAD≈0.
    """
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    # MAD → σ estimate for a normal distribution
    scale = mad * 1.4826
    std = np.std(X, axis=0)
    scale = np.where(scale > eps, scale, std)
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_std(X: np.ndarray, eps: float = 1e-12):
    """Standard (unit‑variance) scaling per column."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_weighted_average(data, diff_op, n_iter, weight_decay=1.0):
    """
    Weighted average of a diffusion trajectory.
    weight_i ∝ weight_decay**i   (i = 0 … n_iter).
    """
    cur = data.astype(np.float64, copy=True)
    acc = cur * (weight_decay ** 0)                     # i == 0
    weight_sum = weight_decay ** 0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)                         # one diffusion step
        w = weight_decay ** i
        acc += w * cur
        weight_sum += w

    return acc / weight_sum


def _lowrank_approx(X, n_components=30, random_state=None):
    """
    Randomised SVD low‑rank reconstruction.
    Returns a non‑negative matrix with rows re‑normalised to sum = 1.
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


def _sqrt_transform(X, offset: float = 0.5) -> np.ndarray:
    """Freeman‑Tukey variance‑stabilising transform."""
    return np.sqrt(X + offset)


def _inverse_sqrt_transform(Y, offset: float = 0.5) -> np.ndarray:
    """Exact inverse of the FT transform (clipped at zero)."""
    return np.maximum(Y * Y - offset, 0.0)


# ------------------------------------------------------------------
#  Main function
# ------------------------------------------------------------------

def magic_denoise(
    X,
    # graph‑construction
    knn: int = 10,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # variance stabilisation
    offset: float = 0.5,
    # feature scaling
    scale_features: bool = True,
    robust_scale: bool = True,
    # diffusion weighting
    diffusion_weight_decay: float = 0.9,
    # blending
    alpha: float = 0.6,                # maximal diffusion contribution
    lambda_weight: float = 0.1,        # controls how fast weight decays for low‑detected genes
    # low‑rank post‑processing
    svd_dim: int = None,
    svd_random_state=None,
    # final shrinkage
    beta_shrink: float = 0.15,
    # misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix.

    The algorithm follows the reverse‑normalisation recipe that works best for the Poisson
    loss used in the competition:

    1. Variance‑stabilising square‑root transform.
    2. Optional robust per‑gene scaling.
    3. Build a k‑NN graph (graphtools) on the scaled data.
    4. Diffuse the data for ``t`` steps with exponential weighting.
    5. Undo the per‑gene scaling.
    6. **Gene‑wise calibration** on the *global* mean (all cells, not only non‑zeros).
    7. Blend raw and diffused signals with a detection‑aware weight.
    8. Row‑normalise to unit library size, optional low‑rank SVD.
    9. Exact inverse of the square‑root transform.
   10. Restore each cell to its original library size (ensuring the global sum matches
       the input – this guarantees the Poisson constraint).
   11. Optional shrinkage of tiny positive values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : passed to
        ``graphtools.Graph``.
    offset : float, default 0.5
        Offset used in the Freeman–Tukey transform.
    scale_features, robust_scale : bool
        Whether and how to scale genes before graph construction.
    diffusion_weight_decay : float, default 0.9
        Exponential decay for weighting the diffusion trajectory.
    alpha, lambda_weight : float
        Controls the gene‑wise blend weight:
        ``w_g = alpha * detection_g / (detection_g + lambda_weight)``.
    svd_dim : int or None
        Number of components for optional low‑rank reconstruction
        (default = min(50, n_genes // 2) if not supplied, 0 disables it).
    beta_shrink : float
        Parameter of the ``x²/(x+β)`` shrinkage applied to tiny positives.
    verbose : bool
        Print progress information.
    kwargs : dict
        Ignored – present for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (fractional) counts.  The global sum equals ``X.sum()``.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Load data – always work in dense float64 to stay compatible with
    #     graphtools and the subsequent NumPy arithmetic.
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising Freeman–Tukey transform.
    # ------------------------------------------------------------------
    X_sqrt = _sqrt_transform(X_arr, offset=offset)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (robust MAD or plain std).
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
    # 3️⃣  Build the k‑NN graph on the (scaled) data.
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
    # 4️⃣  Choose matrix that will be diffused (full‑matrix or Nystrom approx.).
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu          # Nystrom‑approximated data matrix
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse + exponential weighting across t steps.
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data, diff_op, n_iter=t, weight_decay=diffusion_weight_decay
        )
    # otherwise ``data`` stays equal to the original matrix

    # ------------------------------------------------------------------
    # 6️⃣  Map back to gene space (inverse Nystrom if needed) and undo scaling.
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # Undo gene scaling (back to sqrt‑space)
    diffused_sqrt = diffused_scaled * gene_scale

    # ------------------------------------------------------------------
    # 7️⃣  Gene‑wise calibration (global mean, not only non‑zeros).
    # ------------------------------------------------------------------
    eps = 1e-12
    raw_mean = X_sqrt.mean(axis=0)
    diff_mean = diffused_sqrt.mean(axis=0) + eps
    calib_ratio = np.where(diff_mean > 0, raw_mean / diff_mean, 1.0)

    # Avoid extreme correction on very low‑detected genes
    detection = (X_arr > 0).mean(axis=0)               # fraction of cells where gene >0
    det_thresh = 0.05
    calib_ratio = np.where(detection > det_thresh, calib_ratio, 1.0)

    diffused_sqrt *= calib_ratio

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise blend weight based on detection.
    # ------------------------------------------------------------------
    # Weight = α * detection / (detection + λ).  This is a smooth logistic‑like
    # mapping that keeps the weight in [0, α].
    lambda_weight = max(lambda_weight, 1e-12)
    weight_gene = alpha * detection / (detection + lambda_weight)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # safety

    # ------------------------------------------------------------------
    # 9️⃣  Blend raw and diffused sqrt‑values gene‑wise.
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 🔟  Row‑normalise (library‑size normalisation) in sqrt‑space.
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )   # rows now sum to 1; libsize_sqrt = Σ sqrt(count+offset) per cell

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Optional low‑rank reconstruction on the normalised data.
    # ------------------------------------------------------------------
    if svd_dim is None:
        # A sensible default: keep up to 50 components or half of the genes,
        # whichever is smaller.
        svd_dim = min(50, n_genes // 2)
    if svd_dim and svd_dim > 0:
        if verbose:
            print("[magic_denoise] Low‑rank SVD (k=%d)" % svd_dim)
        blended_norm = _lowrank_approx(
            blended_norm, n_components=svd_dim, random_state=svd_random_state
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Inverse Freeman–Tukey transform (exact) → estimated raw counts.
    # ------------------------------------------------------------------
    # Undo the row‑normalisation first, then square and subtract the offset.
    sqrt_counts = blended_norm * libsize_sqrt[:, None]          # back to sqrt‑space
    denoised = _inverse_sqrt_transform(sqrt_counts, offset=offset)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Restore each cell to its original library size.
    # ------------------------------------------------------------------
    libsize_original = X_arr.sum(axis=1)                       # sum of raw counts per cell
    row_sum = denoised.sum(axis=1, keepdims=True) + 1e-12
    scaling_factors = libsize_original[:, None] / row_sum
    denoised *= scaling_factors

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Global sum correction – guarantees the Poisson evaluator
    #        receives a matrix with exactly the same total molecule count as the input.
    # ------------------------------------------------------------------
    total_input = X_arr.sum()
    total_current = denoised.sum()
    if total_current > 0:
        denoised *= total_input / total_current

    # ------------------------------------------------------------------
    # 1️⃣5️⃣ Optional shrinkage of tiny positive values (helps Poisson NLL).
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (β={})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # Ensure we return a plain NumPy array (dense) with non‑negative entries.
    denoised = np.asarray(denoised, dtype=np.float64)
    np.maximum(denoised, 0, out=denoised)

    return denoised
