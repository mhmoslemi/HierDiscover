# --------------------------------------------------------------
#  Improved adaptive‑depth MAGIC denoiser (PBMC‑optimised)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Tuple


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied.
    Zero entries stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Unit‑variance scaling using the classical standard deviation."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_mad(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Unit‑variance scaling using the median‑absolute‑deviation (MAD)."""
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    scale = mad * 1.4826  # Gaussian conversion factor
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data(data, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """Repeatedly apply the diffusion operator ``diff_op`` to ``data``."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _calc_dropout_weight(zero_frac: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Normalise dropout fractions to a weight in [0,1].

    Cells with dropout close to the median get weight≈0,
    cells with the maximal dropout get weight≈1.
    """
    median_zero = np.median(zero_frac)
    max_zero = np.max(zero_frac)
    if max_zero - median_zero > eps:
        w = (zero_frac - median_zero) / (max_zero - median_zero)
        w = np.clip(w, 0.0, 1.0)
    else:
        w = np.zeros_like(zero_frac)
    return w


def magic_denoise(
    X,
    knn: int = 20,
    t: int = 4,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.9,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = -1.0,
    alpha: float = 0.30,
    scale_features: bool = True,
    robust_scale: bool = True,
    dropout_alpha: bool = True,
    max_alpha: float = 0.90,
    min_alpha: float = 0.00,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count matrix using an adaptive‑depth MAGIC‑style diffusion.

    The implementation follows the “reverse‑normalisation” order that is
    required for a good Poisson loss, but adds a few refinements
    (three diffusion depths, MAD scaling, adaptive blending and shrinkage).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`.
    beta_shrink : float, default –1 (adaptive from 5‑th percentile)
        Strength of the small‑value shrinkage; negative → automatic β.
    alpha : float, default 0.30
        Baseline blending weight between raw and diffused signal.
    scale_features : bool, default True
        If True, scale each gene to (approximately) unit variance.
    robust_scale : bool, default True
        Use MAD‑based scaling instead of standard‑deviation scaling.
    dropout_alpha : bool, default True
        Compute per‑cell blending weight based on dropout fraction.
    max_alpha, min_alpha : float, default 0.90 / 0.00
        Bounds for the adaptive per‑cell blending coefficient.
    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Load data as dense float array (no copy if already ndarray)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X, dtype=np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Square‑root variance‑stabilising transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance)
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_mad(X_sqrt)
            if verbose:
                print("[magic_denoise] robust (MAD) scaling applied")
        else:
            X_scaled, gene_scale = _scale_features_std(X_sqrt)
            if verbose:
                print("[magic_denoise] standard‑deviation scaling applied")
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣  Build k‑NN graph on the scaled √‑values
    # ------------------------------------------------------------------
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
    diff_op = graph.diff_op          # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Choose data representation for diffusion (approx. vs exact)
    # ------------------------------------------------------------------
    if solver == "approximate":
        base_data = graph.data_nu   # low‑dim Nystrom embedding
    else:
        base_data = scprep.utils.toarray_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Determine three diffusion depths (short, medium, long)
    # ------------------------------------------------------------------
    t_small = max(1, int(round(t * 0.5)))
    t_mid   = max(1, int(round(t)))
    t_large = max(1, int(round(t * 1.5)))
    # Ensure distinct depths
    depths = sorted(set([t_small, t_mid, t_large]))
    t_small, t_mid, t_large = depths[0], depths[1] if len(depths) > 1 else depths[0], depths[2] if len(depths) > 2 else depths[-1]

    if verbose:
        print(f"[magic_denoise] diffusion steps – small:{t_small}, mid:{t_mid}, large:{t_large}")

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the low‑dim representation at the three depths
    # ------------------------------------------------------------------
    diff_small = _diffuse_data(base_data.copy(), diff_op, t_small)
    diff_mid   = _diffuse_data(base_data.copy(), diff_op, t_mid)   if t_mid != t_small else diff_small
    diff_large = _diffuse_data(base_data.copy(), diff_op, t_large) if t_large != t_mid else diff_mid

    # ------------------------------------------------------------------
    # 7️⃣  Per‑cell dropout weight (∈[0,1])
    # ------------------------------------------------------------------
    zero_frac = np.mean(X_arr == 0, axis=1)   # (n_cells,)
    dropout_w = _calc_dropout_weight(zero_frac)

    # ------------------------------------------------------------------
    # 8️⃣  Combine the three diffusions in low‑dim space
    #     Quadratic weighting: w_small=(1‑w)^2, w_mid=2w(1‑w), w_large=w^2
    # ------------------------------------------------------------------
    w = dropout_w[:, None]                     # (n_cells,1) for broadcasting
    w_small = (1.0 - w) ** 2
    w_mid   = 2.0 * w * (1.0 - w)
    w_large = w ** 2
    data_comb = w_small * diff_small + w_mid * diff_mid + w_large * diff_large

    # ------------------------------------------------------------------
    # 9️⃣  Map back to full gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        diff_scaled = graph.inverse_transform(data_comb, columns=None)
    else:
        diff_scaled = data_comb
    diff_scaled = np.asarray(diff_scaled)

    # ------------------------------------------------------------------
    # 1️⃣0️⃣ Undo gene‑wise scaling (return to √‑space)
    # ------------------------------------------------------------------
    diff_sqrt = diff_scaled * gene_scale   # broadcasting over genes

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Adaptive per‑cell blending of raw and diffused √‑values
    # ------------------------------------------------------------------
    if dropout_alpha:
        # blend coefficient grows from ``alpha`` (median dropout) up to ``max_alpha``
        cell_alpha = alpha + dropout_w * (max_alpha - alpha)
        cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
        blended_sqrt = X_sqrt + cell_alpha[:, None] * (diff_sqrt - X_sqrt)
        if verbose:
            print("[magic_denoise] per‑cell adaptive blending applied")
    else:
        blend_alpha = np.clip(float(alpha), min_alpha, max_alpha)
        blended_sqrt = (1.0 - blend_alpha) * X_sqrt + blend_alpha * diff_sqrt
        if verbose:
            print(f"[magic_denoise] scalar blending (α={blend_alpha:.3f})")

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Very mild extra smoothing (10 % of a single diffusion step)
    # ------------------------------------------------------------------
    if diff_op.nnz > 0:
        eps = 0.10
        blended_sqrt = (1.0 - eps) * blended_sqrt + eps * diff_op.dot(blended_sqrt)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Library‑size normalise the blended √‑matrix (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Inverse √‑transform + restore original library size
    # ------------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)                # (n_cells,)
    safe_libsize = np.where(original_libsize == 0, 1.0, original_libsize)
    denoised = np.square(blended_norm) * safe_libsize[:, None]

    # ------------------------------------------------------------------
    # 1️⃣5️⃣ Clip tiny negatives (numerical drift) to zero
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣6️⃣ Shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink < 0:
        # adaptive β from the 5‑th percentile of all positive values
        pos_vals = denoised[denoised > 0]
        beta = float(np.quantile(pos_vals, 0.05)) if pos_vals.size else 0.0
        if verbose:
            print(f"[magic_denoise] adaptive β‑shrinkage (β={beta:.5g})")
    else:
        beta = float(beta_shrink)

    if beta > 0:
        if verbose:
            print(f"[magic_denoise] applying shrinkage (β={beta:.5g})")
        denoised = _shrink_small_values(denoised, beta)

    # ------------------------------------------------------------------
    # 1️⃣7️⃣ Return denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return denoised
