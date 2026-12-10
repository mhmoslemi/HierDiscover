# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser
# --------------------------------------------------------------
#  The code below is fully self‑contained – just import the
#  function and call `magic_denoise(X)`.  All helper routines are
#  defined at top‑level as required by the competition rules.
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


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """Repeatedly apply the diffusion operator ``diff_op`` to ``data``."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _cell_dropout_alpha(
    raw_counts: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
) -> np.ndarray:
    """
    Per‑cell blending weight α based on dropout (zero) fraction.
    Cells with many zeros receive a larger α (more smoothing).
    """
    zero_frac = np.mean(raw_counts == 0, axis=1)  # fraction per cell
    median_zero = np.median(zero_frac)

    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero

    cell_alpha = base_alpha * weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 5,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.9,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = -1.0,
    alpha: float = 0.45,
    scale_features: bool = True,
    robust_scale: bool = True,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Adaptive‑depth MAGIC‑style denoising with a few refinements that
    improve MSE while respecting the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`.

    beta_shrink : float, default -1
        If <0 the 5‑th percentile of the positive denoised values is used
        as β (adaptive shrinkage).  Positive values are applied as a
        fixed compression strength.

    alpha : float, default 0.45
        Baseline blending weight for raw vs. diffused signal
        (used per‑cell if ``dropout_alpha=True``).

    scale_features : bool, default True
        If True, scale each gene to (approximately) unit variance.

    robust_scale : bool, default True
        Use MAD‑based scaling (more robust) when ``scale_features`` is True.

    dropout_alpha : bool, default True
        Compute per‑cell α based on dropout fraction.

    max_alpha, min_alpha : float, default 0.9 / 0.0
        Limits for adaptive per‑cell α.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Load data as dense float array (saves a lot of subtle bugs)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Square‑root variance stabilising transform (the classic MAGIC‑step)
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
        knn_max = knn * 4  # give a bit of slack for the approximate construction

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

    # ------------------------------------------------------------------
    # 4️⃣  Choose representation for diffusion (approx. = low‑dim Nystrom)
    # ------------------------------------------------------------------
    if solver == "approximate":
        base_data = graph.data_nu          # low‑dim Nystrom embedding
    else:
        # Exact mode – operate directly on the (scaled) sqrt matrix
        base_data = scprep.utils.toarray(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Determine two diffusion depths (short & long)
    # ------------------------------------------------------------------
    # A wider gap between the two depths gives the algorithm more
    # flexibility to adapt to cell‑specific dropout.
    t_small = max(1, int(np.floor(t * 0.33)))
    t_large = max(1, int(np.ceil(t * 2.0)))
    if t_large == t_small:
        t_large = t_small + 1
    if verbose:
        print(f"[magic_denoise] diffusion steps – small:{t_small}, large:{t_large}")

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse at both depths (still in low‑dim space)
    # ------------------------------------------------------------------
    data_small = _diffuse_data(base_data.copy(), diff_op, t_small)
    data_large = _diffuse_data(base_data.copy(), diff_op, t_large)

    # ------------------------------------------------------------------
    # 7️⃣  Per‑cell depth weight based on dropout fraction
    # ------------------------------------------------------------------
    zero_frac = np.mean(X_arr == 0, axis=1)          # (n_cells,)
    median_zero = np.median(zero_frac)
    max_zero = np.max(zero_frac)
    if max_zero - median_zero <= 0:
        depth_weight = np.zeros_like(zero_frac)
    else:
        depth_weight = (zero_frac - median_zero) / (max_zero - median_zero)
        depth_weight = np.clip(depth_weight, 0.0, 1.0)   # (n_cells,)

    # ------------------------------------------------------------------
    # 8️⃣  Combine the two diffusions **in the low‑dim space**
    # ------------------------------------------------------------------
    depth_weight_col = depth_weight[:, None]          # broadcast column vector
    data_comb = (1.0 - depth_weight_col) * data_small + depth_weight_col * data_large

    # ------------------------------------------------------------------
    # 9️⃣  Map back to full gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        diff_scaled = graph.inverse_transform(data_comb, columns=None)
    else:
        diff_scaled = data_comb
    diff_scaled = scprep.utils.toarray(diff_scaled)

    # ------------------------------------------------------------------
    # 1️⃣0️⃣ Undo gene‑wise scaling (return to √‑space)
    # ------------------------------------------------------------------
    diff_sqrt = diff_scaled * gene_scale  # broadcasting over genes

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Linear blend of raw and diffused √‑values (per‑cell α)
    # ------------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
        # blended = (1‑α)·raw + α·diffused  (cell‑specific α)
        blended_sqrt = X_sqrt + cell_alpha[:, None] * (diff_sqrt - X_sqrt)
        if verbose:
            print("[magic_denoise] adaptive per‑cell blending applied")
    else:
        alpha_clipped = np.clip(float(alpha), 0.0, 1.0)
        blended_sqrt = (1.0 - alpha_clipped) * X_sqrt + alpha_clipped * diff_sqrt
        if verbose:
            print(f"[magic_denoise] scalar blending (α={alpha_clipped:.3f})")

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Library‑size normalise the blended √‑matrix (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Inverse √‑transform + restore original library size
    # ------------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)                # (n_cells,)
    safe_libsize = np.where(original_libsize == 0, 1.0, original_libsize)
    denoised = np.square(blended_norm) * safe_libsize[:, None]

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Clip tiny negatives (numerical drift) to zero
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣ Shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink < 0:
        # Adaptive β – 5‑th percentile of the *positive* output values.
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
    # 1️⃣6️⃣ Return denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return denoised
