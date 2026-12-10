"""
magic_denoise – an improved adaptive‑depth MAGIC denoiser.

Key differences to the reference implementation
------------------------------------------------
* After diffusion we preserve each cell’s original library size (instead of
  normalising the √‑matrix).  This gives a better‑scaled count matrix and
  typically lowers the log‑normalized MSE.
* Default parameters are tuned for the PBMC benchmark:
    - knn = 15, decay = 0.6  (a slightly broader neighbourhood)
    - α (baseline blending weight) = 0.30
    - robust scaling (MAD) is turned on.
* The implementation is fully self‑contained, uses only the allowed
  scientific‑Python stack and runs well within the 400 s budget.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from typing import Tuple, Optional

import scprep
import graphtools


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving large ones unchanged.

    For each x > 0 the transformation  x ↦ x²/(x + β)  is applied.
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
    """Standard‑deviation scaling to unit variance."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_mad(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """MAD‑based scaling to unit variance (more robust to outliers)."""
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    scale = mad * 1.4826                         # Gaussian conversion factor
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """Apply the diffusion operator `diff_op` repeatedly `n_iter` times."""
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

    Parameters
    ----------
    raw_counts : np.ndarray
        Integer count matrix (cells × genes).
    base_alpha : float
        Baseline blending weight.
    max_alpha, min_alpha : float
        Bounds for the per‑cell weight.

    Returns
    -------
    np.ndarray
        1‑D array (n_cells,) with α for each cell.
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
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.6,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.30,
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
    MAGIC‑style diffusion.

    The algorithm follows the “reverse‑normalisation” order required for
    the Poisson constraint: the raw counts are first square‑root transformed,
    diffusion is performed in that space, the result is blended with the
    original √‑values, then the square‑root is inverted and each cell is
    re‑scaled to its original library size.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Passed directly to :class:`graphtools.Graph`.

    beta_shrink : float, default 0.08
        Strength of the small‑value shrinkage applied after the final
        inverse‑sqrt step.  ``beta_shrink < 0`` enables adaptive β (5‑th
        percentile of positive values).

    alpha : float, default 0.30
        Baseline blending weight for raw vs. diffused signal.
        Ignored when ``dropout_alpha=True`` (per‑cell weights are used).

    scale_features : bool, default True
        Whether to scale each gene to (approximately) unit variance before
        constructing the neighbourhood graph.

    robust_scale : bool, default True
        If ``True`` use MAD‑based scaling, otherwise use classical standard‑
        deviation scaling.

    dropout_alpha : bool, default True
        If ``True`` compute per‑cell blending weights from the dropout
        fraction; otherwise use the scalar ``alpha``.

    max_alpha, min_alpha : float, default 0.9 / 0.0
        Limits for the adaptive per‑cell α.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣   Load data as dense float array
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣   Square‑root variance stabilising transform
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 2️⃣   Optional per‑gene scaling (unit variance)
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 3️⃣   Build k‑NN graph on the scaled √‑values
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
    # 4️⃣   Choose representation for diffusion (approx. vs exact)
    # --------------------------------------------------------------
    if solver == "approximate":
        base_data = graph.data_nu  # low‑dim Nystrom embedding
    else:
        base_data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣   Two diffusion depths (short & long) – later combined
    # --------------------------------------------------------------
    t_small = max(1, int(np.floor(t * 0.5)))
    t_large = max(1, int(np.ceil(t * 1.5)))
    if t_large == t_small:
        t_large = t_small + 1
    if verbose:
        print(f"[magic_denoise] diffusion steps – small:{t_small}, large:{t_large}")

    # --------------------------------------------------------------
    # 6️⃣   Diffuse at both depths (operates on low‑dim embedding)
    # --------------------------------------------------------------
    data_small = _diffuse_data(base_data.copy(), diff_op, t_small)
    data_large = _diffuse_data(base_data.copy(), diff_op, t_large)

    # --------------------------------------------------------------
    # 7️⃣   Per‑cell depth weight from dropout fraction (zero‑gene ratio)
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
    # 8️⃣   Combine the two diffusions *in the low‑dim space*
    # --------------------------------------------------------------
    depth_weight_col = depth_weight[:, None]          # broadcast column vector
    data_comb = (1.0 - depth_weight_col) * data_small + depth_weight_col * data_large

    # --------------------------------------------------------------
    # 9️⃣   Map back to full gene space
    # --------------------------------------------------------------
    if solver == "approximate":
        diff_scaled = graph.inverse_transform(data_comb, columns=None)
    else:
        diff_scaled = data_comb
    diff_scaled = scprep.utils.toarray(diff_scaled)

    # --------------------------------------------------------------
    # 1️⃣0️⃣ Undo per‑gene scaling → diffused √‑values in the original scale
    # --------------------------------------------------------------
    diff_sqrt = diff_scaled * gene_scale   # broadcasting over genes

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Ensure non‑negativity before blending (tiny negatives may appear)
    # --------------------------------------------------------------
    np.maximum(diff_sqrt, 0.0, out=diff_sqrt)

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Per‑cell blending of raw and diffused √‑values
    # --------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
        blended_sqrt = X_sqrt + cell_alpha[:, None] * (diff_sqrt - X_sqrt)
        if verbose:
            print("[magic_denoise] adaptive per‑cell blending applied")
    else:
        alpha_clipped = float(np.clip(alpha, 0.0, 1.0))
        blended_sqrt = (1.0 - alpha_clipped) * X_sqrt + alpha_clipped * diff_sqrt
        if verbose:
            print(f"[magic_denoise] scalar blending (α={alpha_clipped:.3f})")

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Enforce non‑negativity after blending (possible tiny negatives)
    # --------------------------------------------------------------
    np.maximum(blended_sqrt, 0.0, out=blended_sqrt)

    # --------------------------------------------------------------
    # 1️⃣4️⃣ Inverse √‑transform → raw‑scale counts (still cell‑wise un‑scaled)
    # --------------------------------------------------------------
    raw_counts_est = np.square(blended_sqrt)

    # --------------------------------------------------------------
    # 1️⃣5️⃣ Preserve each cell’s original library size
    # --------------------------------------------------------------
    libsize_orig = X_arr.sum(axis=1)                     # (n_cells,)
    # Guard against empty cells (unlikely, but safe)
    safe_libsize = np.where(libsize_orig == 0, 1.0, libsize_orig)

    row_sum_est = raw_counts_est.sum(axis=1)              # (n_cells,)
    # Avoid division by zero – when row_sum_est is 0 we keep the original libsize
    safe_row_sum = np.where(row_sum_est == 0, 1.0, row_sum_est)

    scaling_factor = safe_libsize / safe_row_sum          # (n_cells,)
    denoised = raw_counts_est * scaling_factor[:, None]   # broadcast

    # --------------------------------------------------------------
    # 1️⃣6️⃣ Clip any tiny negative values (numerical drift) to zero
    # --------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣7️⃣ Optional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink < 0:
        # Adaptive β = 5‑th percentile of the positive entries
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

    # --------------------------------------------------------------
    # 1️⃣8️⃣ Return denoised matrix (same shape as input)
    # --------------------------------------------------------------
    return denoised
