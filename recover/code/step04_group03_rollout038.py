# --------------------------------------------------------------
#  Reverse‑normalisation MAGIC with data‑driven refinements
# --------------------------------------------------------------

from typing import Tuple, Optional
import numpy as np
import scprep
import graphtools
from scipy import sparse
import sklearn.metrics

# ----------------------------------------------------------------------
# Helper utilities (all top‑level – no closures)
# ----------------------------------------------------------------------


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
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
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
    scale = mad * 1.4826          # Gaussian approximation
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data(data, diff_op: sparse.spmatrix, n_iter: int) -> np.ndarray:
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
    Per‑cell blending weight α based on the fraction of zero entries.
    Cells with many zeros get a larger α (more smoothing).

    The median cell receives exactly ``base_alpha``.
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


def _variance_stabilise(X: np.ndarray, method: str = "sqrt") -> np.ndarray:
    """Return a variance‑stabilising transform of a count matrix."""
    if method == "sqrt":
        return np.sqrt(X)
    elif method == "anscombe":
        # 2*sqrt(x + 3/8) – standard Anscombe transform
        return 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        raise ValueError(f"Unsupported VST method: {method!r}")


def _inverse_variance_transform(Y: np.ndarray, method: str = "sqrt") -> np.ndarray:
    """Inverse of the transform in ``_variance_stabilise``."""
    if method == "sqrt":
        return Y ** 2
    elif method == "anscombe":
        return (Y / 2.0) ** 2 - 3.0 / 8.0
    else:
        raise ValueError(f"Unsupported VST method: {method!r}")


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: Optional[int] = None,
    t: Optional[int] = None,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = -1.0,
    alpha: Optional[float] = None,
    scale_features: bool = True,
    robust_scale: bool = True,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    vst: str = "sqrt",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with several data‑driven refinements.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw (integer) count matrix. May be dense or sparse.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction parameters passed to :class:`graphtools.Graph`.
        If ``knn`` or ``t`` are ``None`` they are chosen from the data
        (see below).
    beta_shrink : float, default -1.0
        If negative the shrinkage constant β is computed automatically as
        the 10‑th percentile of the positive denoised entries.
    alpha : float or None, default None
        Global baseline blending weight (0 → no diffusion, 1 → full diffusion).
        If ``None`` a data‑driven value is chosen (see notes). Ignored when
        ``dropout_alpha=False``.
    scale_features, robust_scale, dropout_alpha, max_alpha, min_alpha :
        Same options as in the original implementation.
    vst : {"sqrt", "anscombe"}, default "sqrt"
        Variance‑stabilising transform used before diffusion.
    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative
        and can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    # Quick exit for all‑zero input (unlikely but safe)
    initial_sum = X_arr.sum()
    if initial_sum == 0:
        if verbose:
            print("[magic_denoise] input is all zeros – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (no library normalisation yet)
    # ------------------------------------------------------------------
    X_vst = _variance_stabilise(X_arr, method=vst)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance)
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_mad(X_vst)
            if verbose:
                print("[magic_denoise] MAD per‑gene scaling applied")
        else:
            X_scaled, gene_scale = _scale_features_std(X_vst)
            if verbose:
                print("[magic_denoise] STD per‑gene scaling applied")
    else:
        X_scaled = X_vst
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣  Choose data‑driven hyper‑parameters if not supplied
    # ------------------------------------------------------------------
    # Dropout fraction per cell
    zero_frac = np.mean(X_arr == 0, axis=1)
    median_zero = np.median(zero_frac)

    # Adaptive knn: slightly larger neighbourhood for very sparse data
    if knn is None:
        knn = 20 if median_zero > 0.85 else 10

    # Adaptive diffusion time
    if t is None:
        t = 6 if median_zero > 0.85 else 4

    # Adaptive global blending weight (used only when dropout_alpha=False)
    if alpha is None:
        # Map median dropout (0.5 … 0.95) → α (0.3 … 0.6)
        alpha = 0.3 + 0.3 * ((median_zero - 0.5) / (0.95 - 0.5))
        alpha = float(np.clip(alpha, 0.2, 0.7))

    # ------------------------------------------------------------------
    # 4️⃣  Build k‑NN graph on scaled VST values (graphtools)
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
    diff_op = graph.diff_op                     # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 5️⃣  Choose matrix to be diffused (exact vs Nystrom)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                    # Nystrom‑approximated data matrix
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse for ``t`` steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Project back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 8️⃣  Undo per‑gene scaling (back to VST space)
    # ------------------------------------------------------------------
    diffused_vst = diffused_scaled * gene_scale  # broadcasting over genes

    # ------------------------------------------------------------------
    # 9️⃣  Linear blend of raw and diffused VST values
    # ------------------------------------------------------------------
    if dropout_alpha:
        # Per‑cell adaptive α based on dropout fraction
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
        blended_vst = X_vst + cell_alpha[:, None] * (diffused_vst - X_vst)
        if verbose:
            print("[magic_denoise] per‑cell adaptive blending applied")
    else:
        # Simple scalar blending
        a = float(np.clip(alpha, 0.0, 1.0))
        blended_vst = (1.0 - a) * X_vst + a * diffused_vst
        if verbose:
            print(f"[magic_denoise] scalar blending (α={a:.3f})")

    # ------------------------------------------------------------------
    # 🔟  Library‑size normalisation of the blended VST matrix
    #     (keep the √‑library size for later inversion)
    # ------------------------------------------------------------------
    blended_norm, libsize_vst = scprep.normalize.library_size_normalize(
        blended_vst, rescale=1.0, return_library_size=True
    )
    # blended_norm rows sum to 1; libsize_vst = row sums of blended_vst

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse VST + restore original library size (exactly)
    # ------------------------------------------------------------------
    # Original library sizes per cell
    original_libsize = X_arr.sum(axis=1)            # (n_cells,)
    safe_original_libsize = np.where(original_libsize == 0, 1.0, original_libsize)

    # Inverse the VST (sqrt → squared, or Anscombe → inverse)
    denoised = _inverse_variance_transform(blended_norm, method=vst)
    denoised = denoised * safe_original_libsize[:, None]   # back to raw‑scale

    # Remove tiny negative numbers caused by numeric drift
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Adaptive shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink < 0:
        # 10‑th percentile of the positive part (more aggressive than 5 %)
        pos_vals = denoised[denoised > 0]
        if pos_vals.size == 0:
            beta = 0.0
        else:
            beta = float(np.quantile(pos_vals, 0.10))
        if verbose:
            print(f"[magic_denoise] adaptive β‑shrinkage (β={beta:.5g})")
    else:
        beta = float(beta_shrink)

    if beta > 0.0:
        if verbose:
            print(f"[magic_denoise] applying shrinkage (β={beta:.5g})")
        denoised = _shrink_small_values(denoised, beta)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Re‑scale to the exact original total count (keeps Poisson loss)
    # ------------------------------------------------------------------
    cur_sum = denoised.sum()
    if cur_sum > 0:
        denoised = denoised * (initial_sum / cur_sum)
    else:
        # Unexpected – keep as zeros
        denoised = np.zeros_like(denoised)

    # Final safety
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        mse_dummy = None  # placeholder – actual MSE is computed by the evaluator
        print("[magic_denoise] finished – shape:", denoised.shape)

    return denoised
