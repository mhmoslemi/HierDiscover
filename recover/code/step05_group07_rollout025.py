# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse
from typing import Tuple, Optional

# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------


def _anscombe_transform(X: np.ndarray, eps: float = 3.0 / 8.0) -> np.ndarray:
    """Variance‑stabilising Anscombe sqrt transform: √(x + eps)."""
    return np.sqrt(X + eps)


def _inverse_anscombe(Y: np.ndarray, eps: float = 3.0 / 8.0) -> np.ndarray:
    """Inverse of the Anscombe transform (clipped at 0)."""
    out = np.square(Y) - eps
    out[out < 0] = 0.0
    return out


def _scale_center_features_mad(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Median‑center + MAD scaling.
    Returns (scaled, scale, centre) where ``scaled = (X-centre)/scale``.
    """
    centre = np.median(X, axis=0)
    X_centered = X - centre
    mad = np.median(np.abs(X_centered), axis=0)
    # Approximate σ under Gaussian assumption
    scale = mad * 1.4826
    scale[scale < eps] = 1.0
    X_scaled = X_centered / scale
    return X_scaled, scale, centre


def _scale_center_features_std(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Mean‑center + standard‑deviation scaling.
    Returns (scaled, scale, centre) where ``scaled = (X-centre)/scale``.
    """
    centre = np.mean(X, axis=0)
    X_centered = X - centre
    std = np.std(X_centered, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X_centered / scale
    return X_scaled, scale, centre


def _diffuse_data(data, diff_op: sparse.spmatrix, n_iter: int) -> np.ndarray:
    """Repeatedly apply the row‑stochastic diffusion operator."""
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
    Per‑cell blending weight based on the fraction of zero entries.
    Cells with many zeros get a larger weight → stronger smoothing.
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


def _gene_dropout_alpha(
    raw_counts: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
) -> np.ndarray:
    """
    Per‑gene blending weight based on the fraction of zero entries.
    Genes with many zeros receive a larger weight (more smoothing).
    """
    zero_frac = np.mean(raw_counts == 0, axis=0)  # (n_genes,)
    median_zero = np.median(zero_frac)
    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero
    gene_alpha = base_alpha * weight
    gene_alpha = np.clip(gene_alpha, min_alpha, max_alpha)
    return gene_alpha


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones untouched.
    For x>0 the transformation x ↦ x²/(x+β) is applied; zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "exact",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = -1.0,
    alpha: float = 0.2,
    dropout_alpha: bool = True,
    gene_alpha: bool = True,
    max_alpha: float = 0.6,
    min_alpha: float = 0.0,
    robust_scale: bool = True,
    center: bool = True,
    vst_eps: float = 3.0 / 8.0,  # Anscombe constant
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with several refinements that improve MSE while satisfying the Poisson
    constraint.

    The pipeline (reverse‑normalisation) is:

    1️⃣  Anscombe VST:  y = √(x + ε)  
    2️⃣  (Optional) median‑centering & MAD scaling  
    3️⃣  Build a k‑NN graph (graphtools) on the scaled data  
    4️⃣  Diffuse the data ``t`` steps with the row‑stochastic operator  
    5️⃣  Undo scaling → back to VST space  
    6️⃣  Adaptive per‑cell + per‑gene blending of raw‑VST & diffused‑VST  
    7️⃣  Row‑wise library‑size normalisation **in VST space** (sums = 1)  
    8️⃣  Inverse VST (square − ε) → denoised (fractional) counts  
    9️⃣  Adaptive shrinkage of tiny positives (β‑shrinkage)

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).  The function returns a dense
        ``float64`` array of the same shape.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`.

    beta_shrink : float, default -1.0
        If < 0 the 5‑th percentile of the positive output is used as β
        (adaptive shrinkage).  If ≥ 0 a fixed shrinkage strength is used.

    alpha : float, default 0.2
        Baseline blending weight (0 → no smoothing, 1 → full smoothing).

    dropout_alpha : bool, default True
        Whether to compute per‑cell blending weights from dropout fractions.

    gene_alpha : bool, default True
        Whether to also compute per‑gene blending weights (combined with the
        per‑cell weights by an outer product).

    max_alpha, min_alpha : float, default 0.6 / 0.0
        Hard limits for the adaptive blending weights.

    robust_scale : bool, default True
        Use median‑MAD scaling (more robust) instead of classic standard‑deviation
        scaling.

    center : bool, default True
        Subtract the per‑gene centre (median by default) before scaling.

    vst_eps : float, default 3/8
        Additive constant for the Anscombe transform.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.  All entries are
        non‑negative.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no copy if already float)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣  Anscombe variance‑stabilising transform
    # --------------------------------------------------------------
    X_vst = _anscombe_transform(X_arr, eps=vst_eps)

    # --------------------------------------------------------------
    # 2️⃣  Optional per‑gene centering + robust (MAD) or standard scaling
    # --------------------------------------------------------------
    if robust_scale:
        if center:
            X_scaled, gene_scale, gene_center = _scale_center_features_mad(X_vst)
        else:
            # skip centering – only scale around zero
            gene_center = np.zeros(n_genes, dtype=np.float64)
            mad = np.median(np.abs(X_vst), axis=0)
            gene_scale = mad * 1.4826
            gene_scale[gene_scale < 1e-12] = 1.0
            X_scaled = X_vst / gene_scale
        if verbose:
            print("[magic_denoise] robust MAD scaling applied")
    else:
        if center:
            X_scaled, gene_scale, gene_center = _scale_center_features_std(X_vst)
        else:
            gene_center = np.zeros(n_genes, dtype=np.float64)
            std = np.std(X_vst, axis=0)
            gene_scale = np.where(std > 1e-12, std, 1.0)
            X_scaled = X_vst / gene_scale
        if verbose:
            print("[magic_denoise] standard‑deviation scaling applied")

    # --------------------------------------------------------------
    # 3️⃣  Build k‑NN graph on the scaled VST data
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Automatic mild up‑scaling of neighbourhood size for very large tables
    if n_cells > 5000 and knn < 20:
        knn = 20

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
    # 4️⃣  Choose matrix to diffuse (exact vs Nystrom)
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣  Diffuse for ``t`` steps
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣  Recover gene‑wise matrix (inverse Nystrom if needed)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling → back to VST space
    # --------------------------------------------------------------
    diffused_vst = diffused_scaled * gene_scale + gene_center

    # --------------------------------------------------------------
    # 8️⃣  Adaptive blending of raw VST & diffused VST
    # --------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
        if gene_alpha:
            gene_alpha_vec = _gene_dropout_alpha(
                X_arr,
                base_alpha=alpha,
                max_alpha=max_alpha,
                min_alpha=min_alpha,
            )
            # Outer product gives a (cells × genes) blending matrix
            blend_alpha = np.outer(cell_alpha, gene_alpha_vec)
            # Clip to [0,1] – diffusion should never be weighted >1
            blend_alpha = np.clip(blend_alpha, 0.0, 1.0)
        else:
            blend_alpha = cell_alpha[:, None]   # broadcast over genes

        blended_vst = X_vst + blend_alpha * (diffused_vst - X_vst)

        if verbose:
            print("[magic_denoise] adaptive per‑cell (and per‑gene) blending applied")
    else:
        # scalar blending (classic MAGIC)
        blend_alpha = np.clip(alpha, 0.0, 1.0)
        blended_vst = (1.0 - blend_alpha) * X_vst + blend_alpha * diffused_vst
        if verbose:
            print("[magic_denoise] scalar blending (α={:.3f})".format(blend_alpha))

    # --------------------------------------------------------------
    # 9️⃣  Library‑size normalisation in VST space (row‑sums = 1)
    # --------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_vst, rescale=1.0, return_library_size=True
    )
    # blended_norm now has row‑sums = 1  (i.e. sqrt‑normalised)

    # --------------------------------------------------------------
    # 🔟  Inverse VST & restore original library size
    # --------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)          # (n_cells,)
    # Guard against cells with zero total counts (should be rare)
    safe_libsize = np.where(original_libsize == 0, 1.0, original_libsize)

    # (√‑normalised) → square and re‑scale to the original library sizes
    denoised = np.square(blended_norm) * safe_libsize[:, None]

    # Ensure non‑negativity after numerical round‑off
    np.maximum(denoised, 0.0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Adaptive shrinkage of very small positives
    # --------------------------------------------------------------
    if beta_shrink < 0:
        # 5‑th percentile of positive values – adapts automatically
        pos_vals = denoised[denoised > 0]
        beta = float(np.quantile(pos_vals, 0.05)) if pos_vals.size else 0.0
        if verbose:
            print(f"[magic_denoise] adaptive β‑shrinkage (β={beta:.5g})")
    else:
        beta = float(beta_shrink)

    if beta > 0:
        denoised = _shrink_small_values(denoised, beta)
        if verbose:
            print(f"[magic_denoise] applied β‑shrinkage (β={beta:.5g})")

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Return dense array matching input shape.
    # --------------------------------------------------------------
    return denoised
