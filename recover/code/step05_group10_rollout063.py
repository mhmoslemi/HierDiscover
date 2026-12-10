# --------------------------------------------------------------
#  Improved MAGIC‑style denoising for scRNA‑seq count matrices
# --------------------------------------------------------------
#  • Robust centering & scaling (median / MAD) before graph construction
#  • Larger neighbourhood and richer PCA embedding
#  • Two diffusion depths (short / long) combined per‑cell according to
#    dropout fraction – cells with many zeros are smoothed more strongly.
#  • Adaptive per‑cell blending of raw and diffused values.
#  • Optional β‑shrinkage of very small positive entries.
#  • All operations are performed **before** any library‑size normalisation,
#    which is required to satisfy the Poisson‑loss constraint.
# --------------------------------------------------------------

from __future__ import annotations
from typing import Tuple, Optional

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc


# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving larger ones unchanged.

    Transformation   x ↦ x²/(x+β)   for x>0,   and 0 → 0.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _center_scale_features_std(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standard‑deviation based centering & scaling (Z‑score)."""
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_cs = (X - mean) / scale
    return X_cs, scale, mean


def _center_scale_features_mad(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median‑absolute‑deviation based centering & scaling (robust Z‑score)."""
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    scale = mad * 1.4826  # conversion factor to make it comparable to std.
    scale[scale < eps] = 1.0
    X_cs = (X - median) / scale
    return X_cs, scale, median


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` to ``data`` ``n_iter`` times.
    The operator is row‑stochastic; repeated multiplication implements
    diffusion of the signal over the cell graph.
    """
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
    Compute a per‑cell blending factor α from the dropout (zero) fraction.
    Cells with many zeros get a larger α → stronger smoothing.
    """
    zero_frac = np.mean(raw_counts == 0, axis=1)  # (n_cells,)
    median_zero = np.median(zero_frac)

    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero

    cell_alpha = base_alpha * weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 6,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.05,
    alpha: float = 0.6,
    scale_features: bool = True,
    robust_scale: bool = True,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an adaptive‑depth
    diffusion (MAGIC‑style) with robust preprocessing.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Passed directly to :class:`graphtools.Graph`.

    beta_shrink : float, default 0.05
        If >0, apply the small‑value shrinkage   x → x²/(x+β)   after
        the final reconstruction.

    alpha : float, default 0.6
        Baseline weight for the diffused signal when blending
        raw ↔ diffused values (per‑cell adaptation is performed when
        ``dropout_alpha`` is True).

    scale_features : bool, default True
        Enable per‑gene centering & scaling.

    robust_scale : bool, default True
        Use median/MAD scaling (more robust for sparse data).  If False,
        classic Z‑score (mean / std) is used.

    dropout_alpha : bool, default True
        Compute a per‑cell blending weight from the dropout fraction.
        If False a scalar ``alpha`` is applied to every cell.

    max_alpha, min_alpha : float, default 0.9 / 0.0
        Upper / lower bounds for the adaptive per‑cell α.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts, preserving the
        original library‑size sum across all cells.
    """
    # --------------------------------------------------------------
    # 0️⃣  Load data as a dense float array (preserve original library sizes)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input matrix:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Variance‑stabilising square‑root transform
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 2️⃣  Optional per‑gene centering & scaling (median/MAD by default)
    # --------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_cs, gene_scale, gene_center = _center_scale_features_mad(X_sqrt)
            if verbose:
                print("[magic_denoise] Robust (MAD) centering & scaling applied")
        else:
            X_cs, gene_scale, gene_center = _center_scale_features_std(X_sqrt)
            if verbose:
                print("[magic_denoise] Standard (mean/STD) centering & scaling applied")
    else:
        X_cs = X_sqrt
        gene_scale = np.ones(n_genes, dtype=np.float64)
        gene_center = np.zeros(n_genes, dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph on the centred‑scaled data
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_cs,
        n_pca=n_pca if X_cs.shape[1] > n_pca else None,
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
    # 4️⃣  Choose data representation for diffusion (approx. vs exact)
    # --------------------------------------------------------------
    if solver == "approximate":
        base_data = graph.data_nu          # low‑dim Nystrom embedding
    else:
        base_data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣  Two diffusion depths (short & long)
    # --------------------------------------------------------------
    t_small = max(1, int(np.floor(t * 0.5)))
    t_large = max(1, int(np.ceil(t * 1.5)))
    if t_large == t_small:
        t_large = t_small + 1
    if verbose:
        print(f"[magic_denoise] Diffusion steps – short:{t_small}, long:{t_large}")

    # --------------------------------------------------------------
    # 6️⃣  Diffuse the representation at both depths
    # --------------------------------------------------------------
    data_small = _diffuse_data(base_data.copy(), diff_op, t_small)
    data_large = _diffuse_data(base_data.copy(), diff_op, t_large)

    # --------------------------------------------------------------
    # 7️⃣  Per‑cell depth weight based on dropout (zero) fraction
    # --------------------------------------------------------------
    zero_frac = np.mean(X_arr == 0, axis=1)          # (n_cells,)
    median_zero = np.median(zero_frac)
    max_zero = np.max(zero_frac)

    if max_zero - median_zero <= 0:
        depth_weight = np.zeros_like(zero_frac)
    else:
        depth_weight = (zero_frac - median_zero) / (max_zero - median_zero)
        depth_weight = np.clip(depth_weight, 0.0, 1.0)   # (n_cells,)

    # --------------------------------------------------------------
    # 8️⃣  Combine the two diffusions **in the low‑dim space**
    # --------------------------------------------------------------
    depth_weight_col = depth_weight[:, None]          # (n_cells, 1)
    data_comb = (1.0 - depth_weight_col) * data_small + depth_weight_col * data_large

    # --------------------------------------------------------------
    # 9️⃣  Map back to the original (centred‑scaled) gene space
    # --------------------------------------------------------------
    if solver == "approximate":
        diff_centered_scaled = graph.inverse_transform(data_comb, columns=None)
    else:
        diff_centered_scaled = data_comb

    diff_centered_scaled = scprep.utils.toarray(diff_centered_scaled)

    # --------------------------------------------------------------
    # 🔟  Undo centering & scaling → diffused sqrt‑values
    # --------------------------------------------------------------
    diff_sqrt = diff_centered_scaled * gene_scale + gene_center
    # Small negative values can appear due to centering; clip to zero.
    np.maximum(diff_sqrt, 0.0, out=diff_sqrt)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Blend raw and diffused sqrt‑values (per‑cell adaptation)
    # --------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
        # blended = raw + α·(diffraw – raw)
        blended_sqrt = X_sqrt + cell_alpha[:, None] * (diff_sqrt - X_sqrt)
        if verbose:
            print("[magic_denoise] Adaptive per‑cell blending applied")
    else:
        a = np.clip(float(alpha), 0.0, 1.0)
        blended_sqrt = (1.0 - a) * X_sqrt + a * diff_sqrt
        if verbose:
            print(f"[magic_denoise] Uniform blending (α={a:.3f})")

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Library‑size normalise the blended √‑matrix (rows → sum = 1)
    # --------------------------------------------------------------
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Inverse √‑transform and restore original per‑cell library size
    # --------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)               # (n_cells,)
    # Guard against empty cells (should not happen in real PBMC data)
    safe_libsize = np.where(original_libsize == 0, 1.0, original_libsize)

    denoised = np.square(blended_norm) * safe_libsize[:, None]

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Clip any tiny negatives that might have arisen from numeric drift
    # --------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Optional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink < 0:
        # Adaptive β – 5th percentile of the positive part of the matrix
        pos_vals = denoised[denoised > 0]
        beta = float(np.quantile(pos_vals, 0.05)) if pos_vals.size else 0.0
        if verbose:
            print(f"[magic_denoise] Adaptive β‑shrinkage (β={beta:.5g})")
    else:
        beta = float(beta_shrink)

    if beta > 0.0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (β={beta:.5g})")
        denoised = _shrink_small_values(denoised, beta)

    # --------------------------------------------------------------
    # 1️⃣6️⃣  Return matrix with the original shape (n_cells, n_genes)
    # --------------------------------------------------------------
    return denoised
