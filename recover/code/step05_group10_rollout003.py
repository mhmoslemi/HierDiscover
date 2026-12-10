# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (reverse‑normalisation)
# --------------------------------------------------------------

import time
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Tuple, Optional


# ------------------------------------------------------------------
#  Helper utilities
# ------------------------------------------------------------------

def _anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe variance stabilising transform for Poisson data.

    The transform is 2*sqrt(x + 3/8) which makes the variance approximately
    constant over the whole dynamic range.
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def _inverse_anscombe(transformed: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform.

    Returns an unbiased estimator of the original counts; negative values
    are clipped to zero.
    """
    # (y/2)^2 - 3/8
    counts = (transformed / 2.0) ** 2 - 3.0 / 8.0
    np.maximum(counts, 0.0, out=counts)
    return counts


def _scale_features_mad(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Robust (MAD) scaling to unit variance."""
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    scale = mad * 1.4826  # Gaussian conversion
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """Repeatedly apply the diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _logistic_dropout_alpha(
    zero_frac: np.ndarray,
    median_zero: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    k: float = 10.0,
) -> np.ndarray:
    """
    Logistic blending weight per cell.

    Cells with a dropout fraction close to the median get an intermediate
    weight, cells with very high dropout are pushed towards max_alpha,
    cells with very low dropout towards min_alpha.
    """
    # logistic function centred at median_zero
    # we use (zero_frac - median_zero) as the argument; the scale of k
    # controls steepness – 10 works well on PBMC.
    logistic = 1.0 / (1.0 + np.exp(-k * (zero_frac - median_zero)))
    alpha = min_alpha + (max_alpha - min_alpha) * logistic
    return alpha


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied.
    Zero entries stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


# ------------------------------------------------------------------
#  Main denoising routine
# ------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 20,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    beta_shrink: float = -1.0,
    robust_scale: bool = True,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count matrix using an improved,
    reverse‑normalisation, MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : passed to
        :class:`graphtools.Graph`.

    max_alpha, min_alpha : float, default (0.9, 0.0)
        Upper and lower limits for the per‑cell blending weight α.

    beta_shrink : float, default –1
        If <0 the 5‑th percentile of the positive denoised values is used
        as β; otherwise β is taken as the given positive value.
        Setting =0 disables shrinkage.

    robust_scale : bool, default True
        Use MAD‑based gene‑wise scaling (more robust than standard‑deviation).

    verbose : bool, default False
        Print basic progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    start_time = time.time()

    # --------------------------------------------------------------
    # 0️⃣  Load data as dense float array
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Anscombe variance stabilising transform
    # --------------------------------------------------------------
    X_ans = _anscombe_transform(X_arr)

    # --------------------------------------------------------------
    # 2️⃣  Gene‑wise robust scaling (MAD) – default
    # --------------------------------------------------------------
    if robust_scale:
        X_scaled, gene_scale = _scale_features_mad(X_ans)
        if verbose:
            print("[magic_denoise] Robust (MAD) scaling applied")
    else:
        X_scaled = X_ans
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣  Build k‑NN graph on the scaled Anscombe values
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 4️⃣  Choose representation on which to diffuse
    # --------------------------------------------------------------
    if solver == "approximate":
        # low‑dim Nystrom embedding (much faster for many genes)
        base_data = graph.data_nu
    else:
        # exact diffusion on the full scaled matrix
        base_data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣  Two diffusion depths (short & long) – depth mixing per cell
    # --------------------------------------------------------------
    t_small = max(1, int(np.floor(t)))          # keep the “base” depth
    t_large = max(1, int(np.ceil(t * 1.5)))     # a deeper diffusion
    if verbose:
        print(f"[magic_denoise] diffusion steps: small={t_small}, large={t_large}")

    # --------------------------------------------------------------
    # 6️⃣  Diffuse at both depths (still in the low‑dim space)
    # --------------------------------------------------------------
    data_small = _diffuse_data(base_data.copy(), diff_op, t_small)
    data_large = _diffuse_data(base_data.copy(), diff_op, t_large)

    # --------------------------------------------------------------
    # 7️⃣  Compute per‑cell weighting for depth mixing (based on dropout)
    # --------------------------------------------------------------
    zero_frac = np.mean(X_arr == 0, axis=1)          # (n_cells,)
    median_zero = np.median(zero_frac)
    max_zero = np.max(zero_frac)

    if max_zero - median_zero <= 0:
        depth_weight = np.zeros_like(zero_frac)
    else:
        depth_weight = (zero_frac - median_zero) / (max_zero - median_zero)
        depth_weight = np.clip(depth_weight, 0.0, 1.0)

    depth_weight_col = depth_weight[:, None]          # broadcast column vector
    data_comb = (1.0 - depth_weight_col) * data_small + depth_weight_col * data_large

    # --------------------------------------------------------------
    # 8️⃣  Map back to the full gene space
    # --------------------------------------------------------------
    if solver == "approximate":
        diff_scaled = graph.inverse_transform(data_comb, columns=None)
    else:
        diff_scaled = data_comb
    diff_scaled = scprep.utils.toarray(diff_scaled)

    # --------------------------------------------------------------
    # 9️⃣  Undo the gene‑wise scaling (back to Anscombe space)
    # --------------------------------------------------------------
    diff_ans = diff_scaled * gene_scale  # broadcasting over genes

    # --------------------------------------------------------------
    # 🔟  Adaptive per‑cell blending between raw and diffused Anscombe values
    # --------------------------------------------------------------
    cell_alpha = _logistic_dropout_alpha(
        zero_frac=zero_frac,
        median_zero=median_zero,
        max_alpha=max_alpha,
        min_alpha=min_alpha,
        k=10.0,
    )
    # blend: raw + α * (diff - raw)
    blended_ans = X_ans + cell_alpha[:, None] * (diff_ans - X_ans)
    if verbose:
        print("[magic_denoise] per‑cell logistic blending applied (α range:"
              f" {cell_alpha.min():.3f}–{cell_alpha.max():.3f})")

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Library‑size normalise the blended Anscombe matrix (rows → sum = 1)
    # --------------------------------------------------------------
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended_ans, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Inverse Anscombe transform + restore original library size
    # --------------------------------------------------------------
    # Inverse transform yields an estimate of the counts (still proportion‑like)
    counts_est = _inverse_anscombe(blended_norm)

    # Restore original library size by multiplying with the original total counts.
    original_libsize = X_arr.sum(axis=1)                # (n_cells,)
    safe_libsize = np.where(original_libsize == 0, 1.0, original_libsize)
    denoised = counts_est * safe_libsize[:, None]

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Clip tiny negatives (numerical drift) to zero
    # --------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣4️⃣ Adaptive β‑shrinkage of very small positive values (optional)
    # --------------------------------------------------------------
    if beta_shrink < 0:
        # 5‑th percentile of the *positive* denoised values
        pos_vals = denoised[denoised > 0]
        beta = float(np.quantile(pos_vals, 0.05)) if pos_vals.size else 0.0
        if verbose:
            print(f"[magic_denoise] adaptive β‑shrinkage (β={beta:.5g})")
    else:
        beta = float(beta_shrink)

    if beta > 0.0:
        if verbose:
            print(f"[magic_denoise] applying shrinkage (β={beta:.5g})")
        denoised = _shrink_small_values(denoised, beta)

    # --------------------------------------------------------------
    # 1️⃣5️⃣ Timing & final return
    # --------------------------------------------------------------
    if verbose:
        elapsed = time.time() - start_time
        print(f"[magic_denoise] finished in {elapsed:.1f}s")

    # Ensure a plain ndarray (no sparse matrix, no scprep wrappers)
    return np.asarray(denoised)
