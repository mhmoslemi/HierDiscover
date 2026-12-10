# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v2)
# --------------------------------------------------------------
#  Author:  ChatGPT – computational‑biology specialist
#  Date:    2026‑12‑10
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
# Helper functions (required to be top‑level)
# ------------------------------------------------------------------

def _vst_transform(X: np.ndarray, offset: float = 0.375) -> np.ndarray:
    """
    Freeman–Tukey variance stabilising transform for Poisson counts.

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Raw integer counts (non‑negative).
    offset : float, default 3/8
        Small constant added before the square‑root; 3/8 is the classic FT offset.

    Returns
    """
    return np.sqrt(X + offset)


def _inverse_vst(Y: np.ndarray, offset: float = 0.375) -> np.ndarray:
    """
    Inverse of the Freeman–Tukey transform (y² – offset).

    Values are truncated at zero to keep the result non‑negative.
    """
    out = np.square(Y) - offset
    np.maximum(out, 0, out=out)
    return out


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Smoothly compress very small positive entries while leaving larger ones unchanged.
    The mapping  x → x²/(x+β) reduces the Poisson NLL for near‑zero predictions.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12):
    """
    Robust per‑gene scaling using the median absolute deviation (MAD).
    Returns the scaled matrix and the per‑gene scale factors.
    """
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    # MAD → sigma estimate for a normal distribution
    scale = mad * 1.4826
    # Fallback to usual std where MAD is too small
    std = np.std(X, axis=0)
    scale = np.where(scale > eps, scale, std)
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_weighted_average(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
    weight_decay: float = 1.0,
) -> np.ndarray:
    """
    Compute a weighted average of the diffusion trajectory.
    weight_i ∝ weight_decay**i   (i = 0 … n_iter).
    When weight_decay==1 the average reduces to the uniform mean used by the
    original MAGIC.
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


def _lowrank_approx(
    X: np.ndarray,
    n_components: int = 30,
    random_state=None,
) -> np.ndarray:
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


def _select_hvg_indices(
    X: np.ndarray,
    n_hvg: int = 2000,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Very simple highly‑variable‑gene (HVG) selector based on
    variance‑to‑mean ratio (dispersion).  Returns column indices of the
    chosen genes (sorted by decreasing dispersion).
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X.shape[1]:
        return np.arange(X.shape[1])

    mean = np.mean(X, axis=0)
    var = np.var(X, axis=0)
    dispersion = var / (mean + eps)
    # Take the top‑n_hvg genes
    idx = np.argsort(dispersion)[-n_hvg:]
    return idx


def _median_calibration_ratio(
    raw: np.ndarray,
    smooth: np.ndarray,
    mask: np.ndarray,
    detection: np.ndarray,
    det_thresh: float = 0.05,
    lower: float = 0.5,
    upper: float = 2.0,
) -> np.ndarray:
    """
    Compute a per‑gene scaling factor so that the median of the smoothed
    values (restricted to observed, i.e. non‑zero, entries) matches the
    median of the raw values.  Very low‑detection genes are left untouched.
    The resulting ratio is clipped to a user‑defined interval.
    """
    # Replace missing entries (zeros in raw) by NaN so they are ignored by nanmedian
    raw_nan = raw.astype(np.float64).copy()
    smooth_nan = smooth.astype(np.float64).copy()
    raw_nan[~mask] = np.nan
    smooth_nan[~mask] = np.nan

    raw_med = np.nanmedian(raw_nan, axis=0)
    smooth_med = np.nanmedian(smooth_nan, axis=0)

    # Avoid division by zero
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(smooth_med > 0, raw_med / smooth_med, 1.0)

    # Do not calibrate genes that are detected in < det_thresh fraction of cells
    ratio = np.where(detection > det_thresh, ratio, 1.0)

    # Clip extreme values (helps stability)
    ratio = np.clip(ratio, lower, upper)
    # Fallback for genes where median could not be computed (all NaN)
    ratio = np.where(np.isfinite(ratio), ratio, 1.0)

    return ratio


# ------------------------------------------------------------------
#  Main denoising function
# ------------------------------------------------------------------

def magic_denoise(
    X,
    # ------------------------------------------------------------------
    # Graph construction parameters
    # ------------------------------------------------------------------
    knn: int = 15,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    # ------------------------------------------------------------------
    # Feature selection / scaling
    # ------------------------------------------------------------------
    n_hvg: int = 2000,          # number of highly‑variable genes for graph building
    robust_scale: bool = True,
    # ------------------------------------------------------------------
    # Diffusion weighting
    # ------------------------------------------------------------------
    diffusion_weight_decay: float = 1.0,   # 1.0 → uniform average (original MAGIC)
    # ------------------------------------------------------------------
    # Gene‑wise blending
    # ------------------------------------------------------------------
    alpha: float = 0.6,          # strength of diffused signal (0‑1)
    gamma: float = 1.0,          # exponent on detection fraction
    detection_thresh: float = 0.05,  # below this, no calibration / blending
    # ------------------------------------------------------------------
    # Post‑processing
    # ------------------------------------------------------------------
    svd_dim: int = 30,
    svd_random_state=None,
    # ------------------------------------------------------------------
    # Shrinkage of tiny values (crucial for Poisson NLL)
    # ------------------------------------------------------------------
    beta_shrink: float = 0.15,
    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count matrix using an enhanced MAGIC‑style diffusion
    with reverse normalisation, robust per‑gene scaling, median‑based calibration,
    and optional low‑rank post‑processing.  The function returns a dense
    ``np.ndarray`` with the same shape as the input.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Convert to dense float64 array (no copy if already appropriate)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Mask of observed (non‑zero) entries – needed several times
    # ------------------------------------------------------------------
    mask_nonzero = X_arr > 0

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Freeman–Tukey)
    # ------------------------------------------------------------------
    VST_OFFSET = 0.375  # 3/8
    X_vst = _vst_transform(X_arr, offset=VST_OFFSET)

    # ------------------------------------------------------------------
    # 3️⃣  Optional per‑gene robust scaling (unit MAD)
    # ------------------------------------------------------------------
    if robust_scale:
        X_scaled, gene_scale = _scale_features_robust(X_vst)
    else:
        X_scaled = X_vst
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 4️⃣  Detect genes that are expressed in a reasonable fraction of cells
    # ------------------------------------------------------------------
    detection = mask_nonzero.mean(axis=0)  # shape (n_genes,)

    # ------------------------------------------------------------------
    # 5️⃣  Choose a set of highly‑variable genes for graph building
    # ------------------------------------------------------------------
    hvg_idx = _select_hvg_indices(X_scaled, n_hvg=n_hvg)

    if verbose:
        print("[magic_denoise] Using", len(hvg_idx), "highly‑variable genes for graph construction")

    # ------------------------------------------------------------------
    # 6️⃣  Build the k‑NN graph on the HVG space
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_scaled[:, hvg_idx],
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
        solver=solver,
    )
    diff_op = graph.diff_op  # sparse row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 7️⃣  Diffuse the **full** (scaled) matrix using the learned operator
    # ------------------------------------------------------------------
    data = X_scaled.copy()                     # shape (cells, genes)

    if t > 0:
        if verbose:
            print("[magic_denoise] Diffusing for t =", t, "steps (weight_decay =", diffusion_weight_decay, ")")
        data = _diffuse_weighted_average(
            data,
            diff_op,
            n_iter=t,
            weight_decay=diffusion_weight_decay,
        )
    # else: keep raw data (no diffusion)

    # ------------------------------------------------------------------
    # 8️⃣  Undo per‑gene scaling (back to VST space)
    # ------------------------------------------------------------------
    diffused_vst = data * gene_scale  # broadcasting

    # ------------------------------------------------------------------
    # 9️⃣  Calibration of the diffused signal – median‑based scaling
    # ------------------------------------------------------------------
    ratio = _median_calibration_ratio(
        raw=X_vst,
        smooth=diffused_vst,
        mask=mask_nonzero,
        detection=detection,
        det_thresh=detection_thresh,
        lower=0.5,
        upper=2.0,
    )
    diffused_vst *= ratio

    # ------------------------------------------------------------------
    # 🔟  Gene‑wise blending of raw and diffused signals
    # ------------------------------------------------------------------
    # Clip α, γ to sensible ranges
    alpha_clipped = float(np.clip(alpha, 0.0, 1.0))
    gamma_clipped = float(gamma if gamma > 0 else 1.0)

    weight_gene = alpha_clipped * np.power(detection, gamma_clipped)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)            # ∈[0,1]

    blended_vst = (1.0 - weight_gene) * X_vst + weight_gene * diffused_vst

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Library‑size normalisation (rows → sum = 1) – keep VST scaling
    # ------------------------------------------------------------------
    blended_norm, libsize = scprep.normalize.library_size_normalize(
        blended_vst,
        target_sum=1.0,            # rows will sum to 1
        rescale=1.0,
        return_library_size=True,
    )
    # Convert library size to its square‑root (the same convention used in the original code)
    libsize_sqrt = np.sqrt(libsize)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional low‑rank reconstruction (denoisng residual noise)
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
    # 1️⃣3️⃣  Inverse VST + restore original library size (approximately)
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    denoised = _inverse_vst(denoised, offset=VST_OFFSET)  # subtract the FT offset, clip at 0

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Shrinkage of tiny positive values (crucial for Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (β = %.3f)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Ensure non‑negative output and original shape
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    return denoised
