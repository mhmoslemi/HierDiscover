# --------------------------------------------------------------
#  magic_denoise – improved reverse‑normalisation MAGIC
# --------------------------------------------------------------
#  Author:  your‑name (based on the reference implementation)
#  Dependencies: numpy, scipy, scprep, graphtools, anndata,
#                sklearn (only for typing)
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from typing import Tuple, Optional

import scprep
import graphtools


# ------------------------------------------------------------------
# Helper functions (top‑level, no closures)
# ------------------------------------------------------------------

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
    """
    Unit‑variance scaling using the classical standard deviation.
    Returns the scaled matrix and the scaling factors (one per gene).
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_mad(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """
    Unit‑variance scaling using the median‑absolute‑deviation (MAD),
    which is more robust to outliers.
    Returns the scaled matrix and the scaling factors (one per gene).
    """
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    # Gaussian approximation: std ≈ 1.4826 × MAD
    scale = mad * 1.4826
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` repeatedly ``n_iter`` times.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _cell_dropout_alpha(raw_counts: np.ndarray,
                        base_alpha: float,
                        max_alpha: float = 0.9,
                        min_alpha: float = 0.0) -> np.ndarray:
    """
    Per‑cell blending weight α based on the fraction of zero (drop‑out)
    entries.  Cells with many zeros receive a larger α (more smoothing).

    Parameters
    ----------
    raw_counts : np.ndarray, shape (n_cells, n_genes)
        Original integer count matrix.
    base_alpha : float
        Global baseline α (0 ≤ α ≤ 1).
    max_alpha, min_alpha : float
        Hard limits for the per‑cell α.

    Returns
    -------
    np.ndarray, shape (n_cells,)
        Per‑cell α values clipped to the interval [min_alpha, max_alpha].
    """
    zero_frac = np.mean(raw_counts == 0, axis=1)          # (n_cells,)
    median_zero = np.median(zero_frac)
    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero
    cell_alpha = base_alpha * weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


def _row_normalize(X: np.ndarray, target_sum: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Normalise each row of ``X`` to have the specified ``target_sum``.
    Returns the normalised matrix and the original row sums.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × features).
    target_sum : float, default 1.0
        Desired sum of each row after normalisation.

    Returns
    -------
    X_norm : np.ndarray
        Row‑normalised matrix.
    row_sum : np.ndarray
        Original row sums (shape (n_cells,)).
    """
    row_sum = X.sum(axis=1, keepdims=True)                # (n_cells,1)
    # Avoid division by zero – a zero‑library cell stays zero.
    safe_row_sum = np.where(row_sum == 0, 1.0, row_sum)
    X_norm = X / safe_row_sum * target_sum
    return X_norm, row_sum.ravel()


# ------------------------------------------------------------------
#  Main denoising function
# ------------------------------------------------------------------

def magic_denoise(
    X,
    # graph / diffusion parameters
    knn: int = 30,
    t: int = 3,
    t2: Optional[int] = None,         # optional second diffusion time (default: 2*t)
    combine_weight: float = 0.5,       # weight of the longer diffusion (0 ≤ w ≤ 1)
    n_pca: int = 50,
    solver: str = "approximate",       # "approximate" (Nystrom) or "exact"
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # scaling / blending
    scale_features: bool = True,
    robust_scale: bool = True,
    alpha: float = 0.30,               # baseline blending weight
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    # post‑processing
    beta_shrink: float = -1.0,         # <0 ⇒ compute adaptive β from the 5‑th percentile
    # misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined, reverse‑normalisation
    MAGIC pipeline.

    The algorithm follows the proven “denoise‑first, normalise‑later” order,
    adds a two‑scale diffusion, robust per‑gene scaling and an adaptive
    shrinkage of tiny values.  It stays well within the 400 s time budget
    on a standard PBMC data set.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, t2, combine_weight, n_pca, solver, decay, knn_max,
    random_state, n_jobs : see :class:`graphtools.Graph`.

    scale_features : bool, default True
        Scale each gene to (approximately) unit variance before diffusion.

    robust_scale : bool, default True
        Use MAD‑based scaling when ``scale_features`` is True
        (more robust to outliers).

    alpha : float, default 0.30
        Global baseline blending weight (used when ``dropout_alpha=False``).

    dropout_alpha : bool, default True
        If True, compute per‑cell α based on the fraction of zeros.

    beta_shrink : float, default -1.0
        If negative, the shrinkage strength β is estimated from the
        5‑th percentile of the positive denoised values.  Positive values
        are used verbatim.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert input to a dense float matrix (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Square‑root variance‑stabilising transform (no library normalisation)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (robust MAD by default)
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
    # 3️⃣  Build the k‑NN graph on scaled √‑values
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
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Choose the matrix to diffuse (approximate vs exact)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu          # low‑rank representation (dense)
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse at two time scales and combine
    # ------------------------------------------------------------------
    t_long = t2 if t2 is not None else 2 * t
    if t_long < 1:
        t_long = 1

    if verbose:
        print(f"[magic_denoise] diffusion times: short={t}, long={t_long}")

    # Diffuse with the short time
    data_short = _diffuse_data(data, diff_op, t)

    # Diffuse with the long time (if different)
    if t_long != t:
        data_long = _diffuse_data(data, diff_op, t_long)
        combined_data = (1.0 - combine_weight) * data_short + combine_weight * data_long
        if verbose:
            print("[magic_denoise] combined two diffusion scales")
    else:
        combined_data = data_short

    # ------------------------------------------------------------------
    # 6️⃣  Project back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(combined_data, columns=None)
    else:
        diffused_scaled = combined_data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling (back to sqrt‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale   # broadcasting over genes

    # ------------------------------------------------------------------
    # 8️⃣  Blend raw and diffused √‑values
    # ------------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
        blended_sqrt = X_sqrt + cell_alpha[:, None] * (diffused_sqrt - X_sqrt)
        if verbose:
            print("[magic_denoise] per‑cell dropout‑aware blending applied")
    else:
        a = np.clip(float(alpha), 0.0, 1.0)
        blended_sqrt = (1.0 - a) * X_sqrt + a * diffused_sqrt
        if verbose:
            print(f"[magic_denoise] scalar blending (α={a:.3f})")

    # ------------------------------------------------------------------
    # 9️⃣  Row‑normalise the blended √‑matrix (target sum = 1)
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = _row_normalize(blended_sqrt, target_sum=1.0)

    # ------------------------------------------------------------------
    # 🔟  Inverse √‑transform and restore the original library sizes
    # ------------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)                # (n_cells,)
    safe_original_libsize = np.where(original_libsize == 0,
                                     1.0,
                                     original_libsize)

    denoised = np.square(blended_norm) * safe_original_libsize[:, None]

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Adaptive shrinkage of tiny positive values
    # ------------------------------------------------------------------
    if beta_shrink < 0:
        # Estimate β as the 5‑th percentile of the positive output.
        pos_vals = denoised[denoised > 0]
        if pos_vals.size == 0:
            beta = 0.0
        else:
            beta = float(np.quantile(pos_vals, 0.05))
        if verbose:
            print(f"[magic_denoise] adaptive β‑shrinkage (β={beta:.5g})")
    else:
        beta = float(beta_shrink)

    if beta > 0:
        if verbose:
            print(f"[magic_denoise] applying shrinkage (β={beta:.5g})")
        denoised = _shrink_small_values(denoised, beta)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Final safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning denoised matrix")

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Return a dense array matching the input shape
    # ------------------------------------------------------------------
    return denoised
