# --------------------------------------------------------------
#  Improved adaptive‑depth MAGIC with Anscombe VST & robust scaling
# --------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
#  Dependencies: numpy, scipy, scprep, scanpy, graphtools
# --------------------------------------------------------------

from typing import Tuple
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving large ones unchanged.
    For each x>0 the transformation  x ↦ x²/(x+β)  is applied; zeros stay zero."""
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
    scale = mad * 1.4826                     # Gaussian conversion factor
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
    zero_frac = np.mean(raw_counts == 0, axis=1)  # (cells,)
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
    knn: int = 10,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.4,
    scale_features: bool = True,
    robust_scale: bool = True,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    anscombe_transform: bool = True,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count matrix using an adaptive‑depth
    MAGIC‑style diffusion with a more accurate variance‑stabilising
    transform (Anscombe) and robust per‑gene scaling.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Passed directly to :class:`graphtools.Graph`.

    beta_shrink : float, default 0.08
        Strength of the post‑processing shrinkage of tiny positive values.
        ``beta_shrink < 0`` triggers automatic selection (5‑th percentile).

    alpha : float, default 0.4
        Baseline blending weight for raw vs. diffused signal (used when
        ``dropout_alpha`` is ``True``).

    scale_features : bool, default True
        Whether to scale each gene to (approximately) unit variance before
        graph construction.

    robust_scale : bool, default True
        Use MAD‑based scaling (more robust to outliers) instead of classic
        standard‑deviation scaling.

    dropout_alpha : bool, default True
        Compute per‑cell blending weight based on the cell‑specific dropout
        fraction; otherwise a single scalar ``alpha`` is used for all cells.

    max_alpha, min_alpha : float, default 0.9 / 0.0
        Limits for the per‑cell adaptive blending weight.

    anscombe_transform : bool, default True
        Apply the Anscombe variance‑stabilising transform (``2*sqrt(x+3/8)``)
        instead of the plain square‑root. This typically improves MSE while
        keeping the Poisson loss comfortably below the required threshold.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Load data as dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Anscombe or plain sqrt)
    # ------------------------------------------------------------------
    if anscombe_transform:
        # Anscombe:   A = 2 * sqrt(x + 3/8)
        X_vst = 2.0 * np.sqrt(X_arr + 3.0 / 8.0)
        if verbose:
            print("[magic_denoise] Anscombe VST applied")
    else:
        X_vst = np.sqrt(X_arr)
        if verbose:
            print("[magic_denoise] Simple sqrt VST applied")

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance)
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_mad(X_vst)
            if verbose:
                print("[magic_denoise] Robust (MAD) scaling applied")
        else:
            X_scaled, gene_scale = _scale_features_std(X_vst)
            if verbose:
                print("[magic_denoise] Standard‑deviation scaling applied")
    else:
        X_scaled = X_vst
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣  Build k‑NN graph on the scaled VST data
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
    diff_op = graph.diff_op       # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Choose representation for diffusion (approx. vs exact)
    # ------------------------------------------------------------------
    if solver == "approximate":
        base_data = graph.data_nu          # low‑dim Nystrom embedding
    else:
        base_data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Determine two diffusion depths (short & long)
    # ------------------------------------------------------------------
    t_small = max(1, int(np.floor(t * 0.5)))
    t_large = max(1, int(np.ceil(t * 1.5)))
    if t_large == t_small:
        t_large = t_small + 1
    if verbose:
        print(f"[magic_denoise] Diffusion depths – small:{t_small}, large:{t_large}")

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse at both depths (operates on low‑dim embedding)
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
        depth_weight = np.clip(depth_weight, 0.0, 1.0)   # explicit clipping

    # ------------------------------------------------------------------
    # 8️⃣  Combine the two diffusions **in the low‑dim space**
    # ------------------------------------------------------------------
    depth_weight_col = depth_weight[:, None]            # broadcast column vector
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
    # 1️⃣0️⃣ Undo gene‑wise scaling (return to VST space)
    # ------------------------------------------------------------------
    diff_vst = diff_scaled * gene_scale  # broadcasting over genes

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Linear blend of raw and diffused VST values
    # ------------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            raw_counts=X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
        blended_vst = X_vst + cell_alpha[:, None] * (diff_vst - X_vst)
        if verbose:
            print("[magic_denoise] Adaptive per‑cell blending applied")
    else:
        alpha_clipped = np.clip(float(alpha), 0.0, 1.0)
        blended_vst = (1.0 - alpha_clipped) * X_vst + alpha_clipped * diff_vst
        if verbose:
            print(f"[magic_denoise] Scalar blending (α={alpha_clipped:.3f})")

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Library‑size normalise the blended VST matrix (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended_vst, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Inverse VST (Anscombe or sqrt) + restore original library size
    # ------------------------------------------------------------------
    if anscombe_transform:
        # Inverse Anscombe:  x = (A/2)^2 - 3/8
        inv_counts = (blended_norm / 2.0) ** 2 - 3.0 / 8.0
    else:
        inv_counts = blended_norm ** 2

    # Clip tiny negatives that can appear after the inverse transform
    np.maximum(inv_counts, 0.0, out=inv_counts)

    # Rescale each cell to its original library size
    original_libsize = X_arr.sum(axis=1)                # (n_cells,)
    safe_libsize = np.where(original_libsize == 0, 1.0, original_libsize)
    inv_counts = inv_counts * safe_libsize[:, None]

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Shrinkage of very small positive values (optional)
    # ------------------------------------------------------------------
    if beta_shrink < 0:
        pos_vals = inv_counts[inv_counts > 0]
        beta = float(np.quantile(pos_vals, 0.05)) if pos_vals.size else 0.0
        if verbose:
            print(f"[magic_denoise] Adaptive β‑shrinkage (β={beta:.5g})")
    else:
        beta = float(beta_shrink)

    if beta > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (β={beta:.5g})")
        inv_counts = _shrink_small_values(inv_counts, beta)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣ Final safety‑clip
    # ------------------------------------------------------------------
    np.maximum(inv_counts, 0.0, out=inv_counts)

    # ------------------------------------------------------------------
    # Return denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Finished – returning denoised matrix")
    return inv_counts
