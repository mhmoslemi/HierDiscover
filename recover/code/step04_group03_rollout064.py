# --------------------------------------------------------------
#  Improved “reverse‑normalisation MAGIC” denoiser
# --------------------------------------------------------------

from typing import Tuple, Optional

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.metrics import mean_squared_error  # only for type checking – not used here


# ------------------------------------------------------------------
# Helper functions (all top‑level, no closures)
# ------------------------------------------------------------------

def _vst_asinh_sqrt(X: np.ndarray) -> np.ndarray:
    """
    Variance‑stabilising transform for raw counts:
        y = arcsinh( sqrt(x) )
    This is a smooth, bijective transform with an analytic inverse.
    """
    return np.arcsinh(np.sqrt(X))


def _inverse_vst_asinh_sqrt(Y: np.ndarray) -> np.ndarray:
    """
    Inverse of ``_vst_asinh_sqrt``:
        x = sinh(y) ** 2
    """
    return np.sinh(Y) ** 2


def _scale_features_std(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """
    Classical per‑gene (column) scaling to unit standard deviation.
    Returns the scaled matrix and the scaling factors.
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_mad(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """
    Robust per‑gene scaling using median‑absolute‑deviation (MAD).
    The MAD is converted to an approximate Gaussian std (×1.4826).
    """
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    scale = mad * 1.4826
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data(data: np.ndarray,
                  diff_op: sp.spmatrix,
                  n_iter: int) -> np.ndarray:
    """
    Apply the row‑stochastic diffusion operator ``diff_op`` ``n_iter`` times.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Quadratic compression of tiny positive entries:
        x → x² / (x + β)    (zeros stay zero)
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _cell_dropout_alpha(raw_counts: np.ndarray,
                        base_alpha: float,
                        max_alpha: float = 0.9,
                        min_alpha: float = 0.0,
                        libsize_weight: Optional[np.ndarray] = None,
                        gamma: float = 0.5) -> np.ndarray:
    """
    Compute a per‑cell blending weight α.

    • ``dropout_weight`` – larger for cells with many zeros.
    • Optional ``libsize_weight`` – cells with large library sizes receive a
      smaller weight (γ controls the strength of this effect).

    The result is clipped to ``[min_alpha, max_alpha]``.
    """
    # fraction of zero entries per cell
    zero_frac = np.mean(raw_counts == 0, axis=1)               # (n_cells,)

    # normalise so that the median cell receives exactly ``base_alpha``
    median_zero = np.median(zero_frac)
    if median_zero == 0:
        dropout_weight = np.ones_like(zero_frac)
    else:
        dropout_weight = zero_frac / median_zero

    # library‑size weighting (optional)
    if libsize_weight is not None:
        # libsize_weight is already ``median_libsize / libsize`` (≥0)
        lib_weight = np.clip(libsize_weight ** gamma, 0.0, 2.0)
    else:
        lib_weight = 1.0

    cell_alpha = base_alpha * dropout_weight * lib_weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


# ------------------------------------------------------------------
# Main denoising function
# ------------------------------------------------------------------

def magic_denoise(
    X,
    knn: int = 15,
    t: int = 4,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.9,
    distance: str = "cosine",
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    beta_shrink: float = -1.0,
    alpha: float = 0.4,
    scale_features: bool = True,
    robust_scale: bool = True,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    libsize_gamma: float = 0.5,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with a series of refinements that keep the Poisson loss low while
    improving the log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, distance, knn_max, random_state, n_jobs :
        Graph‑construction arguments passed to :class:`graphtools.Graph`.

    beta_shrink : float, default –1.0
        If < 0, β is set automatically to the 5‑th percentile of the
        positive denoised values (adaptive shrinkage).  Positive values
        are used directly.

    alpha : float, default 0.4
        Baseline blending weight (used when ``dropout_alpha=False``).

    scale_features, robust_scale :
        If ``scale_features=True`` genes are scaled to unit variance.
        ``robust_scale`` toggles MAD‑based scaling (more robust to outliers).

    dropout_alpha : bool, default True
        When True a per‑cell α based on the dropout fraction (and library‑size)
        is computed.  When False the scalar ``alpha`` is used for every cell.

    libsize_gamma : float, default 0.5
        Exponent controlling how strongly the library‑size weight influences
        the per‑cell α (see :func:`_cell_dropout_alpha`).

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input – dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform: arcsinh(√x)
    # ------------------------------------------------------------------
    X_vst = _vst_asinh_sqrt(X_arr)                      # (cells × genes)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling to unit variance
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_mad(X_vst)
            if verbose:
                print("[magic_denoise] robust (MAD) per‑gene scaling applied")
        else:
            X_scaled, gene_scale = _scale_features_std(X_vst)
            if verbose:
                print("[magic_denoise] standard‑deviation scaling applied")
    else:
        X_scaled = X_vst
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣  Build a k‑NN graph on the scaled VST matrix
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        distance=distance,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Choose data matrix for diffusion (exact vs Nystrom)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                         # low‑rank representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse ``t`` steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Bring the data back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣  Undo the per‑gene scaling (back to VST units)
    # ------------------------------------------------------------------
    diffused_vst = diffused_scaled * gene_scale

    # ------------------------------------------------------------------
    # 8️⃣  Adaptive blending of raw and diffused VST values
    # ------------------------------------------------------------------
    if dropout_alpha:
        # library‑size weight: median / libsize  (larger for low‑coverage cells)
        libsize = X_arr.sum(axis=1)                     # (n_cells,)
        median_libsize = np.median(libsize[libsize > 0]) if np.any(libsize > 0) else 1.0
        libsize_weight = median_libsize / (libsize + 1e-12)

        cell_alpha = _cell_dropout_alpha(
            raw_counts=X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
            libsize_weight=libsize_weight,
            gamma=libsize_gamma,
        )
        # broadcasting (n_cells,1)
        blended_vst = X_vst + cell_alpha[:, None] * (diffused_vst - X_vst)
        if verbose:
            print("[magic_denoise] per‑cell adaptive blending applied")
    else:
        # scalar blending (no per‑cell adaptation)
        a = np.clip(float(alpha), 0.0, 1.0)
        blended_vst = (1.0 - a) * X_vst + a * diffused_vst
        if verbose:
            print(f"[magic_denoise] scalar blending (α={a:.3f})")

    # ------------------------------------------------------------------
    # 9️⃣  Row‑normalise in VST space (rows sum to 1)
    # ------------------------------------------------------------------
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended_vst, rescale=1.0, return_library_size=True
    )   # shape (cells, genes), each row → Σ = 1

    # ------------------------------------------------------------------
    # 🔟  Inverse VST (sinh → square) + restore per‑cell library size
    # ------------------------------------------------------------------
    denoised = _inverse_vst_asinh_sqrt(blended_norm)        # back to count‑scale

    # Rescale each cell to its *original* library size (exactly)
    original_libsize = X_arr.sum(axis=1)                     # (cells,)
    denoised_sum = denoised.sum(axis=1)                     # (cells,)
    # Avoid division by zero – cells that were empty stay empty
    safe_factor = np.where(denoised_sum > 0,
                           original_libsize / denoised_sum,
                           0.0)
    denoised = denoised * safe_factor[:, None]

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Shrink very small positive entries (adaptive β if requested)
    # ------------------------------------------------------------------
    if beta_shrink < 0:
        # 5‑th percentile of the positive denoised entries (robust estimate)
        pos_vals = denoised[denoised > 0]
        beta = float(np.quantile(pos_vals, 0.05)) if pos_vals.size else 0.0
        if verbose:
            print(f"[magic_denoise] adaptive β‑shrinkage (β={beta:.5g})")
    else:
        beta = float(beta_shrink)

    if beta > 0:
        if verbose:
            print(f"[magic_denoise] applying quadratic shrinkage (β={beta:.5g})")
        denoised = _shrink_small_values(denoised, beta)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Final safety – ensure no negative entries
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
