# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser with gene‑wise adaptive smoothing
# --------------------------------------------------------------

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from typing import Tuple


# ------------------------------------------------------------------
# Helper utilities (must stay top‑level – no closures / lambdas)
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
    """Unit‑variance scaling using the classical standard deviation."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std, dtype=np.float64)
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
        Raw (non‑negative) count matrix (cells × genes).
    base_alpha : float
        Baseline blending weight.
    max_alpha, min_alpha : float
        Limits for the per‑cell weight.

    Returns
    -------
    np.ndarray
        Vector (n_cells,) with values in ``[min_alpha, max_alpha]``.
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


def _gene_dropout_alpha(
    raw_counts: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
) -> np.ndarray:
    """
    Per‑gene blending weight α based on gene‑wise dropout fraction.
    Genes that are rarely detected receive a larger α (more smoothing).

    Parameters
    ----------
    raw_counts : np.ndarray
        Raw (non‑negative) count matrix (cells × genes).
    base_alpha : float
        Baseline blending weight (same parameter as for cells).
    max_alpha, min_alpha : float
        Limits for the per‑gene weight.

    Returns
    -------
    np.ndarray
        Vector (n_genes,) with values in ``[min_alpha, max_alpha]``.
    """
    zero_frac = np.mean(raw_counts == 0, axis=0)  # fraction per gene
    median_zero = np.median(zero_frac)
    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero
    gene_alpha = base_alpha * weight
    gene_alpha = np.clip(gene_alpha, min_alpha, max_alpha)
    return gene_alpha


def _combine_alpha(cell_alpha: np.ndarray,
                   gene_alpha: np.ndarray,
                   max_alpha: float = 0.9,
                   min_alpha: float = 0.0) -> np.ndarray:
    """
    Combine per‑cell and per‑gene α values.
    Uses a union‑probability formulation:
        α_ij = 1 - (1 - α_i) (1 - α_j)

    Parameters
    ----------
    cell_alpha : np.ndarray, shape (n_cells,)
    gene_alpha : np.ndarray, shape (n_genes,)
    max_alpha, min_alpha : float
        Bounds to enforce after combination.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Combined smoothing weights.
    """
    # broadcast to (cells, genes)
    combined = 1.0 - (1.0 - cell_alpha[:, None]) * (1.0 - gene_alpha[None, :])
    combined = np.clip(combined, min_alpha, max_alpha)
    return combined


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
    knn_max: int | None = None,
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
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an adaptive‑depth,
    MAGIC‑style diffusion with an extra gene‑wise smoothing term.
    The implementation follows the “reverse‑normalisation” order that
    is required for the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Passed directly to :class:`graphtools.Graph`.
    beta_shrink : float, default 0.08
        Shrinkage strength for the final “β‑shrink” step.
        ``beta_shrink < 0`` triggers adaptive quantile‑based β.
    alpha : float, default 0.4
        Baseline blending weight for raw vs. diffused signal.
    scale_features : bool, default True
        Whether to scale each gene to (approximately) unit variance.
    robust_scale : bool, default False
        If True, use MAD‑based scaling instead of the classical standard‑deviation.
    dropout_alpha : bool, default True
        If True, use per‑cell dropout‑based blending; otherwise a scalar α is used.
    max_alpha, min_alpha : float, default 0.9 / 0.0
        Bounds for adaptive per‑cell / per‑gene α values.
    verbose : bool, default False
        Print simple progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Load data as dense float array (keeping a copy is cheap because we
    #      will need the original for dropout calculations anyway).
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Square‑root variance stabilising transform (VST for Poisson data)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit‑variance)
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_mad(X_sqrt)
            if verbose:
                print("[magic_denoise] Robust (MAD) gene scaling applied")
        else:
            X_scaled, gene_scale = _scale_features_std(X_sqrt)
            if verbose:
                print("[magic_denoise] Standard‑deviation gene scaling applied")
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣  Build a k‑NN graph on the (scaled) √‑values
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
    # 4️⃣  Choose low‑dimensional data representation for diffusion
    # ------------------------------------------------------------------
    if solver == "approximate":
        base_data = graph.data_nu          # Nystrom low‑dim embedding
    else:
        base_data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Determine two diffusion depths (short & long) and diffuse
    # ------------------------------------------------------------------
    t_small = max(1, int(np.floor(t * 0.5)))
    t_large = max(1, int(np.ceil(t * 1.5)))
    if t_large == t_small:
        t_large = t_small + 1
    if verbose:
        print(f"[magic_denoise] Diffusion steps – t_small:{t_small}, t_large:{t_large}")

    data_small = _diffuse_data(base_data.copy(), diff_op, t_small)
    data_large = _diffuse_data(base_data.copy(), diff_op, t_large)

    # ------------------------------------------------------------------
    # 6️⃣  Combine the two diffusions **in the low‑dim space** based on cell
    #      dropout fraction (the same idea as the original adaptive‑depth).
    # ------------------------------------------------------------------
    zero_frac_cells = np.mean(X_arr == 0, axis=1)                # (n_cells,)
    median_zero = np.median(zero_frac_cells)
    max_zero = np.max(zero_frac_cells)
    if max_zero - median_zero <= 0:
        depth_weight = np.zeros_like(zero_frac_cells)
    else:
        depth_weight = (zero_frac_cells - median_zero) / (max_zero - median_zero)
        depth_weight = np.clip(depth_weight, 0.0, 1.0)          # (n_cells,)

    depth_weight_col = depth_weight[:, None]                     # broadcast column
    data_comb = (1.0 - depth_weight_col) * data_small + depth_weight_col * data_large

    # ------------------------------------------------------------------
    # 7️⃣  Map the combined diffusion back to the full gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        diff_scaled = graph.inverse_transform(data_comb, columns=None)
    else:
        diff_scaled = data_comb
    diff_scaled = scprep.utils.toarray(diff_scaled)

    # Undo gene‑wise scaling → back to √‑space
    diff_sqrt = diff_scaled * gene_scale  # broadcasting over genes

    # ------------------------------------------------------------------
    # 8️⃣  Adaptive blending of raw √‑values and diffused √‑values.
    #      We now blend per‑cell *and* per‑gene, using a union‑probability
    #      formulation so that either a poor cell or a poor gene increases
    #      smoothing for the specific (cell,gene) entry.
    # ------------------------------------------------------------------
    if dropout_alpha:
        # per‑cell smoothing weight
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
        # per‑gene smoothing weight
        gene_alpha = _gene_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
        # combine (union probability) – shape (cells, genes)
        combined_alpha = _combine_alpha(cell_alpha, gene_alpha, max_alpha, min_alpha)

        # linear blend in √‑space
        diff_delta = diff_sqrt - X_sqrt
        blended_sqrt = X_sqrt + combined_alpha * diff_delta
        if verbose:
            print("[magic_denoise] adaptive per‑cell & per‑gene blending applied")
    else:
        # scalar blending (fallback, exactly as the original)
        alpha_clipped = np.clip(float(alpha), min_alpha, max_alpha)
        blended_sqrt = (1.0 - alpha_clipped) * X_sqrt + alpha_clipped * diff_sqrt
        if verbose:
            print(f"[magic_denoise] scalar blending (α={alpha_clipped:.3f})")

    # ------------------------------------------------------------------
    # 9️⃣  Library‑size normalise the blended √‑matrix (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 🔟  Inverse √‑transform + restore original library size
    # ------------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)            # (n_cells,)
    safe_libsize = np.where(original_libsize == 0, 1.0, original_libsize)
    denoised = np.square(blended_norm) * safe_libsize[:, None]

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Clip tiny negatives (numerical drift) to zero
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Shrinkage of very small positive values (optional)
    # ------------------------------------------------------------------
    if beta_shrink < 0:
        # adaptive β based on the 5‑th percentile of the positive output values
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
    # 1️⃣3️⃣  Return denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return denoised
