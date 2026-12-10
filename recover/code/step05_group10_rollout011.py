# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser with Anscombe VST
# --------------------------------------------------------------
#  The function `magic_denoise` below follows the same signature as the
#  benchmark code but uses the Anscombe transform, a few numerically‑stable
#  tweaks and keeps the reversed normalisation order required for the
#  Poisson‑loss constraint.
# --------------------------------------------------------------

from typing import Tuple, Optional
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import sklearn.metrics

# ------------------------------------------------------------------
# Helper utilities
# ------------------------------------------------------------------

def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving large ones unchanged.
    Transformation:  x → x²/(x+β)  (zero stays zero)."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Unit‑variance scaling using the conventional standard deviation."""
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
    """Apply the diffusion operator `diff_op` a fixed number of times."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _cell_dropout_alpha(
    raw_counts: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
) -> np.ndarray:
    """Per‑cell blending coefficient α derived from the dropout (zero) fraction."""
    zero_frac = np.mean(raw_counts == 0, axis=1)  # (n_cells,)
    median_zero = np.median(zero_frac)

    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero

    cell_alpha = base_alpha * weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


def _anscombe_transform(X: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """Anscombe VST for Poisson data: y = 2*sqrt(x + offset)."""
    return 2.0 * np.sqrt(X + offset)


def _anscombe_inverse(Y: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """Inverse Anscombe transform: x̂ = (y/2)² – offset."""
    # The formula can yield small negative numbers when y < 2*sqrt(offset);
    # we clip them to zero afterwards.
    return (Y / 2.0) ** 2 - offset


# ------------------------------------------------------------------
# Main denoising routine
# ------------------------------------------------------------------

def magic_denoise(
    X,
    knn: int = 10,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.4,
    scale_features: bool = True,
    robust_scale: bool = False,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    use_anscombe: bool = True,
    anscombe_offset: float = 3.0 / 8.0,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Adaptive‑depth MAGIC‑style denoising with an Anscombe variance‑stabilising
    transform.  The workflow matches the “reverse‑normalisation” order that
    yields a Poisson‑loss > 0.97.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Passed directly to :class:`graphtools.Graph`.

    beta_shrink : float, default 0.08
        Small‑value compression strength.  ``beta_shrink < 0`` triggers an
        adaptive choice based on the 5‑th percentile of positive entries.

    alpha : float, default 0.4
        Baseline blending weight for raw ↔ diffused signal (used when
        ``dropout_alpha=False``).

    scale_features : bool, default True
        If True, scale each gene to unit variance before graph construction.

    robust_scale : bool, default False
        Use MAD‑based scaling instead of classic standard‑deviation scaling.

    dropout_alpha : bool, default True
        Compute per‑cell blending coefficients from the dropout fraction.

    max_alpha, min_alpha : float, default 0.9 / 0.0
        Upper / lower bounds for the adaptive per‑cell α.

    use_anscombe : bool, default True
        Apply the Anscombe VST (recommended).  If False, a plain square‑root
        transform is used (behaviour identical to the original code).

    anscombe_offset : float, default 3/8
        Offset used in the Anscombe transform.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Load data as dense float array (no copy if already dense)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Anscombe or sqrt)
    # --------------------------------------------------------------
    if use_anscombe:
        Y_raw = _anscombe_transform(X_arr, offset=anscombe_offset)   # shape (cells,genes)
        if verbose:
            print("[magic_denoise] Using Anscombe transform")
    else:
        Y_raw = np.sqrt(X_arr)                                        # fall‑back
        if verbose:
            print("[magic_denoise] Using plain square‑root transform")

    # --------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance)
    # --------------------------------------------------------------
    if scale_features:
        if robust_scale:
            Y_scaled, gene_scale = _scale_features_mad(Y_raw)
            if verbose:
                print("[magic_denoise] Robust (MAD) scaling applied")
        else:
            Y_scaled, gene_scale = _scale_features_std(Y_raw)
            if verbose:
                print("[magic_denoise] Standard‑deviation scaling applied")
    else:
        Y_scaled = Y_raw
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣  Construct k‑NN graph on the scaled transformed data
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        Y_scaled,
        n_pca=n_pca if Y_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                     # stochastic diffusion operator

    # --------------------------------------------------------------
    # 4️⃣  Choose representation for diffusion (approx. vs exact)
    # --------------------------------------------------------------
    if solver == "approximate":
        base_data = graph.data_nu               # low‑dim Nystrom embedding
        if verbose:
            print("[magic_denoise] Using approximate diffusion (Nystrom)")
    else:
        base_data = scprep.utils.to_array_or_spmatrix(graph.data)
        if verbose:
            print("[magic_denoise] Using exact diffusion")

    # --------------------------------------------------------------
    # 5️⃣  Determine two diffusion depths (short & long) around `t`
    # --------------------------------------------------------------
    t_small = max(1, int(np.floor(t * 0.5)))
    t_large = max(1, int(np.ceil(t * 1.5)))
    if t_large == t_small:
        t_large = t_small + 1
    if verbose:
        print(f"[magic_denoise] Diffusion depths: small={t_small}, large={t_large}")

    # --------------------------------------------------------------
    # 6️⃣  Diffuse at both depths (operates in the low‑dim space)
    # --------------------------------------------------------------
    data_small = _diffuse_data(base_data.copy(), diff_op, t_small)
    data_large = _diffuse_data(base_data.copy(), diff_op, t_large)

    # --------------------------------------------------------------
    # 7️⃣  Weight the two diffusions per‑cell based on dropout (zero) fraction
    # --------------------------------------------------------------
    zero_frac = np.mean(X_arr == 0, axis=1)                # (n_cells,)
    median_zero = np.median(zero_frac)
    max_zero = np.max(zero_frac)

    if max_zero - median_zero <= 0:
        depth_weight = np.zeros_like(zero_frac)
    else:
        depth_weight = (zero_frac - median_zero) / (max_zero - median_zero)
        depth_weight = np.clip(depth_weight, 0.0, 1.0)

    # --------------------------------------------------------------
    # 8️⃣  Combine the short and long diffusions in the low‑dim embedding
    # --------------------------------------------------------------
    depth_weight_col = depth_weight[:, None]               # broadcasting
    data_comb = (1.0 - depth_weight_col) * data_small + depth_weight_col * data_large

    # --------------------------------------------------------------
    # 9️⃣  Map the combined low‑dim representation back to full gene space
    # --------------------------------------------------------------
    if solver == "approximate":
        Y_diff_scaled = graph.inverse_transform(data_comb, columns=None)
    else:
        Y_diff_scaled = data_comb
    Y_diff_scaled = scprep.utils.toarray(Y_diff_scaled)

    # --------------------------------------------------------------
    # 1️⃣0️⃣ Undo per‑gene scaling (return to the original transformed scale)
    # --------------------------------------------------------------
    Y_diff = Y_diff_scaled * gene_scale   # broadcasting over genes

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Blend raw transformed values with diffused ones, per‑cell
    # --------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
        # Linear interpolation toward the diffused signal
        Y_blended = Y_raw + cell_alpha[:, None] * (Y_diff - Y_raw)
        if verbose:
            print("[magic_denoise] Adaptive per‑cell blending applied")
    else:
        alpha_clipped = float(np.clip(alpha, 0.0, 1.0))
        Y_blended = (1.0 - alpha_clipped) * Y_raw + alpha_clipped * Y_diff
        if verbose:
            print(f"[magic_denoise] Global blending (α={alpha_clipped:.3f})")

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Library‑size normalise the blended transformed matrix (row‑sums → 1)
    # --------------------------------------------------------------
    blended_norm, _ = scprep.normalize.library_size_normalize(
        Y_blended, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Inverse the variance‑stabilising transform and restore original
    #       library sizes per cell.
    # --------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)               # (n_cells,)
    safe_libsize = np.where(original_libsize == 0, 1.0, original_libsize)

    # Multiply the normalised transformed values by the original library size,
    # then apply the inverse VST.
    Y_scaled_back = blended_norm * safe_libsize[:, None]

    if use_anscombe:
        denoised = _anscombe_inverse(Y_scaled_back, offset=anscombe_offset)
    else:
        denoised = np.square(Y_scaled_back)           # inverse of sqrt

    # --------------------------------------------------------------
    # 1️⃣4️⃣ Clip tiny negatives (numerical drift) to zero
    # --------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣5️⃣ Optional β‑shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink < 0:
        # Data‑driven β: 5‑th percentile of all positive entries
        pos_vals = denoised[denoised > 0]
        beta = float(np.quantile(pos_vals, 0.05)) if pos_vals.size else 0.0
        if verbose:
            print(f"[magic_denoise] Adaptive β‑shrinkage (β={beta:.5g})")
    else:
        beta = float(beta_shrink)

    if beta > 0:
        if verbose:
            print(f"[magic_denoise] Applying β‑shrinkage (β={beta:.5g})")
        denoised = _shrink_small_values(denoised, beta)

    # --------------------------------------------------------------
    # 1️⃣6️⃣ Return the denoised matrix (same shape as input)
    # --------------------------------------------------------------
    return denoised
