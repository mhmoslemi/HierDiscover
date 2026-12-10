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

# ------------------------------------------------------------------
# Helper functions (top‑level – required by the contest rules)
# ------------------------------------------------------------------

def _anscombe_transform(X: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Variance‑stabilising transform for Poisson data (Anscombe).
    Equivalent to sqrt(x + 3/8).  Returns a dense float64 array.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    return np.sqrt(X + offset)


def _shrink_small_values(X: np.ndarray, beta: float, thresh: float = 1.0) -> np.ndarray:
    """
    Smoothly compress very small positive entries while leaving larger ones unchanged.
    Mapping  x → x²/(x+β) is applied only to values below `thresh`.
    """
    out = np.asarray(X, dtype=np.float64, copy=False)
    mask = (out > 0) & (out < thresh)
    x = out[mask]
    out[mask] = (x * x) / (x + beta)
    return out


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12):
    """Robust per‑gene scaling using the median absolute deviation (MAD)."""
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
    When weight_decay = 1 the average reduces to the uniform mean used by
    the original MAGIC.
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


def _lowrank_approx(X, n_components=20, random_state=None):
    """
    Low‑rank reconstruction of a dense matrix via randomized SVD.
    The reconstruction is forced to be non‑negative and rows are
    re‑normalised to sum to one.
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


def _gene_blending_weights(detection: np.ndarray,
                           overdisp_norm: np.ndarray,
                           alpha: float = 0.6,
                           gamma: float = 1.0,
                           delta: float = 0.2):
    """
    Combine detection‑based and over‑dispersion‑based signals to obtain a
    per‑gene diffusion weight in [0, 1].
    """
    detection_weight = np.power(detection, gamma)
    # linear combination, then clip
    weight = alpha * detection_weight + delta * overdisp_norm
    return np.clip(weight, 0.0, 1.0)


# ------------------------------------------------------------------
#  Main denoising function
# ------------------------------------------------------------------

def magic_denoise(
    X,
    # graph‑construction parameters
    knn: int = None,               # if None → adaptive (≈√n_cells)
    t: int = None,                 # if None → adaptive (≈3‑4)
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # blending / shrinkage
    beta_shrink: float = 0.15,
    shrink_thresh: float = 1.0,
    alpha: float = 0.6,           # base diffusion weight
    gamma: float = 1.0,           # detection exponent
    delta: float = 0.2,           # over‑dispersion contribution
    # feature scaling
    scale_features: bool = True,
    robust_scale: bool = True,
    # diffusion weighting
    diffusion_weight_decay: float = 0.9,
    # optional low‑rank post‑processing
    svd_dim: int = 20,
    svd_random_state=None,
    # misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using an enhanced MAGIC‑style diffusion
    with reverse normalisation, gene‑wise adaptive blending (detection +
    over‑dispersion), calibrated back‑transformation and optional low‑rank
    post‑processing.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Passed to ``graphtools.Graph`` (see graphtools documentation).

    beta_shrink, shrink_thresh :
        Small‑value shrinkage parameters.  Values < `shrink_thresh` are
        compressed via  x²/(x+β).  Set `beta_shrink` = 0 to disable.

    alpha, gamma, delta :
        Gene‑wise blending weight = α·detectᵞ + δ·overdisp_norm.
        `alpha` and `gamma` control the detection component,
        `delta` controls the contribution of over‑dispersion.

    scale_features, robust_scale :
        Per‑gene scaling before graph construction.

    diffusion_weight_decay :
        Exponential weighting for the diffusion trajectory (weight_i ∝ decay**i).

    svd_dim :
        Number of components for optional low‑rank reconstruction (set 0 to skip).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Adaptive hyper‑parameters (if not supplied)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(5, int(np.sqrt(n_cells)))
    if t is None:
        # Typical diffusion times for PBMC‑scale data
        t = 4
    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform – Anscombe (sqrt(x+3/8))
    # ------------------------------------------------------------------
    X_vt = _anscombe_transform(X_arr, offset=3.0 / 8.0)

    # ------------------------------------------------------------------
    # 3️⃣  Optional per‑gene scaling (unit variance or robust MAD)
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_robust(X_vt)
        else:
            # fallback to simple std‑scaling
            std = np.std(X_vt, axis=0, keepdims=True)
            std[std == 0] = 1.0
            X_scaled = X_vt / std
            gene_scale = std.ravel()
    else:
        X_scaled = X_vt
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 4️⃣  Build the k‑NN graph on the (scaled) data
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building graph (knn=%d, t=%d, n_pca=%d)" %
              (knn, t, n_pca))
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
        data = graph.data_nu          # Nystrom‑approximated data matrix
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse (weighted average across the diffusion trajectory)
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
    # 8️⃣  Undo the per‑gene scaling (back to variance‑stabilised space)
    # ------------------------------------------------------------------
    diffused_vt = diffused_scaled * gene_scale  # broadcasting

    # ------------------------------------------------------------------
    # 9️⃣  Calibration on non‑zero entries (same as v4)
    # ------------------------------------------------------------------
    mask = X_arr > 0
    eps = 1e-12
    mask_f = mask.astype(np.float64)

    # (sum raw_vt over non‑zeros) / (sum diffused_vt over non‑zeros)
    num = (X_vt * mask_f).sum(axis=0)
    den = ((diffused_vt + eps) * mask_f).sum(axis=0)
    ratio = np.where(den > 0, num / den, 1.0)

    # Avoid over‑calibrating extremely low‑detected genes
    detection = mask_f.mean(axis=0)          # fraction of cells with >0
    det_thresh = 0.05
    ratio = np.where(detection > det_thresh, ratio, 1.0)

    diffused_vt *= ratio

    # ------------------------------------------------------------------
    # 🔟  Compute gene‑wise blending weights (detection + over‑dispersion)
    # ------------------------------------------------------------------
    # Over‑dispersion on the variance‑stabilised data
    mean_vt = X_vt.mean(axis=0)
    var_vt = X_vt.var(axis=0, ddof=1)
    overdisp = np.where(mean_vt > eps, var_vt / mean_vt, 0.0)

    # Normalise over‑dispersion to [0,1] (robust to outliers)
    od_min, od_max = overdisp.min(), overdisp.max()
    overdisp_norm = (overdisp - od_min) / (od_max - od_min + eps)

    # Final per‑gene weight in [0,1]
    weight_gene = _gene_blending_weights(
        detection,
        overdisp_norm,
        alpha=alpha,
        gamma=gamma,
        delta=delta,
    )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Blend raw and diffused variance‑stabilised values gene‑wise
    # ------------------------------------------------------------------
    blended_vt = (1.0 - weight_gene) * X_vt + weight_gene * diffused_vt

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Library‑size normalisation (rows → sum = 1) – keep VT‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_vt = scprep.normalize.library_size_normalize(
        blended_vt, rescale=1.0, return_library_size=True
    )  # rows sum to 1, libsize_vt = sum_i sqrt(count_i + offset)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Optional low‑rank reconstruction (denoises residual noise)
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
    # 1️⃣4️⃣ Inverse Anscombe transform + restore original library size
    # ------------------------------------------------------------------
    # Because we never subtract the offset (like the original MAGIC‑v4),
    # the inverse is simply a square, multiplied by the original VT‑library size.
    denoised = np.square(blended_norm) * libsize_vt[:, None]
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣ Optional shrinkage of tiny positive values (crucial for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (β=%g, thresh=%g)" %
                  (beta_shrink, shrink_thresh))
        denoised = _shrink_small_values(denoised, beta_shrink, thresh=shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣6️⃣ Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
