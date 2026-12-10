# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import scprep.normalize
import graphtools
import scanpy as sc  # only for neighbour normalisation utilities
from typing import Tuple


# ------------------------------------------------------------------
# Helper utilities (all defined at module level – no closures)
# ------------------------------------------------------------------

def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation x ↦ x²/(x+β) is applied.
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

    Parameters
    ----------
    raw_counts : np.ndarray
        Integer count matrix (cells × genes).
    base_alpha : float
        Baseline blending weight that will be scaled by the dropout
        fraction.
    max_alpha, min_alpha : float
        Global clipping bounds for the final per‑cell α.

    Returns
    -------
    np.ndarray
        Vector of shape (n_cells,) containing α for each cell.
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


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data:
        y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    X : np.ndarray
        Non‑negative integer counts.

    Returns
    -------
    np.ndarray
        Transformed matrix (same shape as ``X``).
    """
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _anscombe_inverse(Y: np.ndarray) -> np.ndarray:
    """
    Inverse of the Anscombe transform:
        x̂ = (y/2)² – 3/8

    Parameters
    ----------
    Y : np.ndarray
        Matrix that has been transformed with :func:`_anscombe_transform`.

    Returns
    -------
    np.ndarray
        Approximate recovered counts (may contain small negatives).
    """
    return (Y / 2.0) ** 2 - 3.0 / 8.0


# ------------------------------------------------------------------
#  Main denoising routine
# ------------------------------------------------------------------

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
    robust_scale: bool = False,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    verbose: bool = False,
    transform: str = "anscombe",
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts with an adaptive‑depth diffusion
    (MAGIC‑style) that respects the “reverse‑normalisation” order
    required for the Poisson loss.

    The implementation builds on the reference code but replaces the
    simple square‑root stabilisation with the Anscombe transform,
    optionally uses robust (MAD) scaling, and retains the per‑cell
    adaptive depth & blending logic.  All operations are performed on
    dense ``float64`` arrays and the function returns a dense array of
    the same shape as the input.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Passed directly to :class:`graphtools.Graph`.
    beta_shrink : float, default 0.08
        Strength of the final “shrink‑to‑zero” step (β‑shrinkage).  If
        negative, β is chosen automatically as the 5‑th percentile of
        positive denoised values.
    alpha : float, default 0.4
        Baseline blending weight for raw vs. diffused signal.
    scale_features : bool, default True
        If True, each gene is scaled to (approximately) unit variance.
    robust_scale : bool, default False
        Use MAD‑based scaling instead of classic standard‑deviation.
    dropout_alpha : bool, default True
        Compute per‑cell α based on dropout (zero) fraction.
    max_alpha, min_alpha : float, default 0.9 / 0.0
        Global limits for the adaptive per‑cell α.
    verbose : bool, default False
        Print progress information.
    transform : {"anscombe", "sqrt"}, default "anscombe"
        Which variance‑stabilising transform to use before diffusion.
        ``"anscombe"`` is the recommended choice (better low‑count
        behaviour); ``"sqrt"`` reproduces the original MAGIC pipeline.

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
        print("[magic_denoise] data shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Library size (total counts per cell) – needed for the final
    #     inverse‑transform step.
    # ------------------------------------------------------------------
    raw_libsize = X_arr.sum(axis=1)                     # (n_cells,)
    safe_libsize = np.where(raw_libsize == 0, 1.0, raw_libsize)

    # ------------------------------------------------------------------
    # 2️⃣  Choose variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "anscombe":
        # 2 * sqrt(x + 3/8)
        X_trans = _anscombe_transform(X_arr)
        inverse_transform = _anscombe_inverse
        inv_scale_factor = 0.25          # 1/4 appears in the inverse formula
    elif transform == "sqrt":
        X_trans = np.sqrt(X_arr)
        inverse_transform = lambda y: y**2
        inv_scale_factor = 1.0
    else:
        raise ValueError("transform must be 'anscombe' or 'sqrt'")

    # ------------------------------------------------------------------
    # 3️⃣  (Optional) Gene‑wise scaling to unit variance
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_mad(X_trans)
            if verbose:
                print("[magic_denoise] robust (MAD) scaling applied")
        else:
            X_scaled, gene_scale = _scale_features_std(X_trans)
            if verbose:
                print("[magic_denoise] standard‑deviation scaling applied")
    else:
        X_scaled = X_trans
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 4️⃣  Build the k‑NN graph on the scaled data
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
    # 5️⃣  Decide which internal representation to diffuse
    # ------------------------------------------------------------------
    if solver == "approximate":
        base_data = graph.data_nu          # Nystrom embedding (low‑dim)
    else:
        base_data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 6️⃣  Two diffusion depths (short & long) – later blended per cell
    # ------------------------------------------------------------------
    t_small = max(1, int(np.floor(t * 0.5)))
    t_large = max(1, int(np.ceil(t * 1.5)))
    if t_large == t_small:
        t_large = t_small + 1
    if verbose:
        print(f"[magic_denoise] diffusion steps – small:{t_small}, large:{t_large}")

    data_small = _diffuse_data(base_data.copy(), diff_op, t_small)
    data_large = _diffuse_data(base_data.copy(), diff_op, t_large)

    # ------------------------------------------------------------------
    # 7️⃣  Per‑cell depth weight (based on dropout fraction)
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
    # 1️⃣0️⃣  Undo gene‑wise scaling (return to the chosen transformed space)
    # ------------------------------------------------------------------
    diff_trans = diff_scaled * gene_scale  # broadcasting over genes

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Linear blend of raw and diffused transformed values
    # ------------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
        blended_trans = X_trans + cell_alpha[:, None] * (diff_trans - X_trans)
        if verbose:
            print("[magic_denoise] adaptive per‑cell blending applied")
    else:
        alpha_clipped = np.clip(float(alpha), 0.0, 1.0)
        blended_trans = (1.0 - alpha_clipped) * X_trans + alpha_clipped * diff_trans
        if verbose:
            print(f"[magic_denoise] scalar blending (α={alpha_clipped:.3f})")

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Library‑size normalise the blended transformed matrix
    # ------------------------------------------------------------------
    # Rows are scaled to sum = 1 (in the transformed space)
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended_trans, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Inverse transform + restore original library size
    # ------------------------------------------------------------------
    # For the Anscombe case the inverse is
    #   x̂ = ( (y_norm)² * libsize ) / 4  – 3/8
    # where the factor 1/4 = inv_scale_factor.
    denoised = (blended_norm ** 2) * safe_libsize[:, None] * inv_scale_factor
    denoised -= 3.0 / 8.0 if transform == "anscombe" else 0.0

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Clip tiny negatives (numerical drift) to zero
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Optional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink < 0:
        # adaptive β based on the 5‑th percentile of positive outputs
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
    # 1️⃣6️⃣ Return the denoised matrix (same shape as the input)
    # ------------------------------------------------------------------
    return denoised
