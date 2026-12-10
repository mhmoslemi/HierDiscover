# --------------------------------------------------------------
#  Improved MAGIC‑style denoising
# --------------------------------------------------------------
#  The implementation follows the same API as the original
#  `magic_denoise` while adding the improvements described
#  above.  All helper functions are defined at module level,
#  no closures or file I/O are used.
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Tuple, Optional


def _sqrt_offset_transform(X: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Variance‑stabilising transform for Poisson data:
    y = sqrt(x + offset) .
    """
    return np.sqrt(X + offset)


def _inverse_sqrt_offset_transform(Y: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Inverse of ``_sqrt_offset_transform``.
    Returns max(y**2 - offset, 0) to keep counts non‑negative.
    """
    out = Y * Y - offset
    np.maximum(out, 0, out=out)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Unit‑variance scaling using the classical standard deviation."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    return X / scale, scale


def _scale_features_mad(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Unit‑variance scaling using the median‑absolute‑deviation (MAD)."""
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    scale = mad * 1.4826  # conversion factor to Gaussian std
    scale[scale < eps] = 1.0
    return X / scale, scale


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """Repeatedly apply the diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _cell_dropout_alpha(
    raw_counts: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    use_sigmoid: bool = False,
) -> np.ndarray:
    """Per‑cell blending weight α based on dropout (zero) fraction."""
    zero_frac = np.mean(raw_counts == 0, axis=1)  # (n_cells,)
    median_zero = np.median(zero_frac)

    if use_sigmoid:
        # Smooth mapping with a sigmoid centred on the median dropout.
        # Scale the slope so that values roughly stay in [0,1].
        slope = 10.0
        weight = 1.0 / (1.0 + np.exp(-slope * (zero_frac - median_zero)))
    else:
        # Linear mapping – same as the original implementation.
        weight = zero_frac / (median_zero + 1e-12)

    cell_alpha = base_alpha * weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


def _gene_dropout_alpha(
    raw_counts: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
) -> np.ndarray:
    """Per‑gene blending weight β based on dropout (zero) fraction."""
    zero_frac = np.mean(raw_counts == 0, axis=0)  # (n_genes,)
    median_zero = np.median(zero_frac)

    weight = zero_frac / (median_zero + 1e-12)
    gene_alpha = base_alpha * weight
    gene_alpha = np.clip(gene_alpha, min_alpha, max_alpha)
    return gene_alpha


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving large ones unchanged.
    For each x>0 the transformation  x ↦ x²/(x+β)  is applied.
    Zero entries stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 4,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.0,               # default: no shrinkage
    alpha: float = 0.4,                     # base cell‑wise blending weight
    gene_alpha: float = 0.4,                # base gene‑wise blending weight
    offset: float = 0.5,                    # VST offset (Freeman–Tukey like)
    scale_features: bool = True,
    robust_scale: bool = False,
    dropout_alpha: bool = True,            # per‑cell α
    gene_dropout_alpha: bool = True,       # per‑gene β
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    zero_thr: float = 0.5,                  # final zero‑threshold
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts using an adaptive‑depth, per‑cell & per‑gene
    MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`.

    beta_shrink : float, default 0.0
        Small‑value shrinkage parameter. ``0`` disables shrinkage.

    alpha, gene_alpha : float, default 0.4
        Baseline blending weights for cells and genes, respectively.
        Larger values → stronger diffusion contribution.

    offset : float, default 0.5
        Offset used in the variance‑stabilising sqrt transform
        (Freeman–Tukey style).

    scale_features, robust_scale : bool
        If ``True`` scale each gene to roughly unit variance.
        ``robust_scale`` switches from standard‑deviation to MAD scaling.

    dropout_alpha, gene_dropout_alpha : bool
        Whether to compute per‑cell / per‑gene adaptive blending
        weights based on dropout fractions.

    max_alpha, min_alpha : float
        Upper / lower bounds for the adaptive blending weights.

    zero_thr : float, default 0.5
        After the inverse transform, values smaller than this are set to zero.
        This helps the Poisson NLL without hurting MSE much.

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Load data as dense float array
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Variance‑stabilising sqrt transform with offset
    # --------------------------------------------------------------
    X_vst = _sqrt_offset_transform(X_arr, offset=offset)   # shape (cells, genes)

    # --------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling to unit variance
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 3️⃣  Build k‑NN graph on the scaled √‑values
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
    diff_op = graph.diff_op   # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 4️⃣  Choose data representation for diffusion (approx. vs exact)
    # --------------------------------------------------------------
    if solver == "approximate":
        base_data = graph.data_nu   # low‑dim Nystrom embedding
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
        print(f"[magic_denoise] Diffusion steps – small:{t_small}, large:{t_large}")

    # --------------------------------------------------------------
    # 6️⃣  Diffuse at both depths (low‑dim space)
    # --------------------------------------------------------------
    data_small = _diffuse_data(base_data.copy(), diff_op, t_small)
    data_large = _diffuse_data(base_data.copy(), diff_op, t_large)

    # --------------------------------------------------------------
    # 7️⃣  Per‑cell depth weight (based on dropout)
    # --------------------------------------------------------------
    zero_frac_cells = np.mean(X_arr == 0, axis=1)      # (n_cells,)
    median_zero_cells = np.median(zero_frac_cells)
    max_zero_cells = np.max(zero_frac_cells)

    if max_zero_cells - median_zero_cells <= 0:
        depth_weight = np.zeros_like(zero_frac_cells)
    else:
        depth_weight = (zero_frac_cells - median_zero_cells) / (max_zero_cells - median_zero_cells)
        depth_weight = np.clip(depth_weight, 0.0, 1.0)   # (n_cells,)

    # --------------------------------------------------------------
    # 8️⃣  Combine the two diffusions in low‑dim space
    # --------------------------------------------------------------
    depth_weight_col = depth_weight[:, None]           # broadcast column vector
    data_comb = (1.0 - depth_weight_col) * data_small + depth_weight_col * data_large

    # --------------------------------------------------------------
    # 9️⃣  Map back to full gene space (inverse Nystrom or identity)
    # --------------------------------------------------------------
    if solver == "approximate":
        diff_scaled = graph.inverse_transform(data_comb, columns=None)
    else:
        diff_scaled = data_comb
    diff_scaled = scprep.utils.toarray(diff_scaled)    # dense

    # --------------------------------------------------------------
    # 1️⃣0️⃣ Undo per‑gene scaling (return to VST space)
    # --------------------------------------------------------------
    diff_vst = diff_scaled * gene_scale   # broadcasting over genes

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Compute adaptive blending weight per cell and per gene
    # --------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
    else:
        cell_alpha = np.full(n_cells, np.clip(alpha, 0.0, 1.0))

    if gene_dropout_alpha:
        gene_alpha_arr = _gene_dropout_alpha(
            X_arr,
            base_alpha=gene_alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
    else:
        gene_alpha_arr = np.full(n_genes, np.clip(gene_alpha, 0.0, 1.0))

    # Final blending weight is the outer product of cell and gene weights.
    # Shape (cells, genes) – each entry ∈ [0,1].
    blend_weight = cell_alpha[:, None] * gene_alpha_arr[None, :]

    # Linear blend in the VST space
    blended_vst = (1.0 - blend_weight) * X_vst + blend_weight * diff_vst

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Library‑size normalise the blended VST matrix (rows → sum = 1)
    # --------------------------------------------------------------
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended_vst, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Inverse VST (+offset) and restore original library size
    # --------------------------------------------------------------
    inv_vst = _inverse_sqrt_offset_transform(blended_norm, offset=offset)

    original_libsize = X_arr.sum(axis=1)   # (n_cells,)
    safe_libsize = np.where(original_libsize == 0, 1.0, original_libsize)

    denoised = inv_vst * safe_libsize[:, None]   # back to count scale

    # --------------------------------------------------------------
    # 1️⃣4️⃣ Final tiny‑value thresholding (helps Poisson NLL)
    # --------------------------------------------------------------
    if zero_thr > 0:
        denoised[denoised < zero_thr] = 0.0

    # --------------------------------------------------------------
    # 1️⃣5️⃣ Optional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (β={beta_shrink:.5g})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣6️⃣ Return denoised matrix (same shape as input)
    # --------------------------------------------------------------
    return denoised
