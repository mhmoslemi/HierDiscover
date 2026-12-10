# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (v2)
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse
from typing import Tuple, Optional, Any, Dict


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Shrink very small positive entries while leaving larger ones untouched.
    For x > 0 the mapping   x → x² / (x + β)   is applied (zero stays zero).

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative matrix.
    beta : float
        Positive shrinkage strength.

    Returns
    -------
    np.ndarray, same shape as X
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_center_features_mad(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Median‑absolute‑deviation (MAD) scaling with optional centering.

    Returns the scaled matrix, per‑gene scale (≈σ) and per‑gene centre
    (median).  If a gene has zero MAD its scale is set to 1 to avoid
    division by zero.
    """
    centre = np.median(X, axis=0)
    X_centered = X - centre
    mad = np.median(np.abs(X_centered), axis=0)
    scale = mad * 1.4826          # Gaussian conversion
    scale[scale < eps] = 1.0
    X_scaled = X_centered / scale
    return X_scaled, scale, centre


def _scale_center_features_std(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Standard‑deviation scaling with optional centering.
    """
    centre = np.mean(X, axis=0)
    X_centered = X - centre
    std = np.std(X_centered, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X_centered / scale
    return X_scaled, scale, centre


def _diffuse_data(data: np.ndarray, diff_op: sparse.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply the diffusion operator `diff_op` repeatedly `n_iter` times.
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
    Per‑cell blending weight derived from the fraction of zero entries.
    Cells with many zeros receive a larger α.

    Parameters
    ----------
    raw_counts : np.ndarray, shape (n_cells, n_genes)
    base_alpha : float – baseline α (0 ≤ α ≤ 1)
    max_alpha, min_alpha : float – caps for α

    Returns
    -------
    np.ndarray, shape (n_cells,)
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


def _gene_dropout_alpha(
    raw_counts: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
) -> np.ndarray:
    """
    Per‑gene blending weight derived from the fraction of zero entries.
    Genes that are frequently zero receive a larger α.

    Parameters
    ----------
    raw_counts : np.ndarray, shape (n_cells, n_genes)
    base_alpha : float – baseline α (0 ≤ α ≤ 1)
    max_alpha, min_alpha : float – caps for α

    Returns
    -------
    np.ndarray, shape (n_genes,)
    """
    zero_frac = np.mean(raw_counts == 0, axis=0)          # (n_genes,)
    median_zero = np.median(zero_frac)
    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero
    gene_alpha = base_alpha * weight
    gene_alpha = np.clip(gene_alpha, min_alpha, max_alpha)
    return gene_alpha


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state: Optional[Any] = None,
    n_jobs: int = 2,
    beta_shrink: float = -1.0,
    alpha: float = 0.4,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    robust_scale: bool = True,
    center: bool = True,
    vst_eps: float = 3.0 / 8.0,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style diffusion.
    The pipeline follows the “reverse‑normalisation” order that preserves the
    Poisson‑loss constraint while several new tricks (per‑gene blending,
    adaptive shrinkage, slightly larger neighbourhood) improve the MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Passed directly to :class:`graphtools.Graph`.

    beta_shrink : float, default -1.0
        If < 0, β is automatically set to the 5‑th percentile of the positive
        denoised entries.  If ≥ 0 a fixed β is used.  β = 0 disables shrinkage.

    alpha : float, default 0.4
        Baseline blending weight (used for both cells and genes).

    dropout_alpha : bool, default True
        Whether to compute per‑cell α from dropout fraction.
        (If False a scalar α is used.)

    max_alpha, min_alpha : float, default 0.9 / 0.0
        Hard limits for adaptive per‑cell / per‑gene α.

    robust_scale, center : bool, default True / True
        Use MAD scaling (+ optional centering) instead of classic
        standard‑deviation scaling.

    vst_eps : float, default 3/8
        Additive constant for the Anscombe variance‑stabilising transform.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts, non‑negative.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] input shape :", X_arr.shape)

    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Anscombe variance‑stabilising transform (sqrt(x + ε))
    # ------------------------------------------------------------------
    X_vst = np.sqrt(X_arr + vst_eps)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene centering + scaling (robust or classic)
    # ------------------------------------------------------------------
    if robust_scale:
        if center:
            X_scaled, gene_scale, gene_center = _scale_center_features_mad(X_vst)
        else:
            # No centering, only robust scaling around zero
            X_centered = X_vst
            mad = np.median(np.abs(X_centered), axis=0)
            gene_scale = mad * 1.4826
            gene_scale[gene_scale < 1e-12] = 1.0
            gene_center = np.zeros(n_genes, dtype=np.float64)
            X_scaled = X_centered / gene_scale
        if verbose:
            print("[magic_denoise] robust (MAD) scaling applied")
    else:
        if center:
            X_scaled, gene_scale, gene_center = _scale_center_features_std(X_vst)
        else:
            X_centered = X_vst
            std = np.std(X_centered, axis=0)
            gene_scale = np.where(std > 1e-12, std, 1.0)
            gene_center = np.zeros(n_genes, dtype=np.float64)
            X_scaled = X_centered / gene_scale
        if verbose:
            print("[magic_denoise] standard‑deviation scaling applied")

    # ------------------------------------------------------------------
    # 3️⃣  Build a k‑NN graph on the scaled VST data (graphtools)
    # ------------------------------------------------------------------
    # If knn_max is not supplied we keep the classic rule knn_max = 3*knn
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
    diff_op = graph.diff_op                 # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Choose matrix that will be diffused (exact vs Nystrom)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                # low‑rank representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse for ``t`` steps (simple power of the diffusion operator)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Project back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling (and centering) → back to VST space
    # ------------------------------------------------------------------
    diffused_vst = diffused_scaled * gene_scale + gene_center   # (cells × genes)

    # ------------------------------------------------------------------
    # 8️⃣  Adaptive blending in VST space: per‑cell AND per‑gene α
    # ------------------------------------------------------------------
    # Cell‑wise α (if requested)
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )                                 # (n_cells,)
    else:
        cell_alpha = np.full(n_cells, np.clip(alpha, min_alpha, max_alpha))

    # Gene‑wise α – always computed (adds negligible overhead)
    gene_alpha = _gene_dropout_alpha(
        X_arr,
        base_alpha=alpha,
        max_alpha=max_alpha,
        min_alpha=min_alpha,
    )                                     # (n_genes,)

    # Combine the two – we use the maximum so that a high dropout in *either*
    # direction enforces strong smoothing.
    combined_alpha = np.maximum(cell_alpha[:, None], gene_alpha[None, :])
    combined_alpha = np.clip(combined_alpha, min_alpha, max_alpha)

    blended_vst = X_vst + combined_alpha * (diffused_vst - X_vst)

    if verbose:
        print("[magic_denoise] adaptive per‑cell & per‑gene blending applied")

    # ------------------------------------------------------------------
    # 9️⃣  Library‑size normalisation in VST space (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended_vst, rescale=1.0, return_library_size=True
    )
    # blended_norm now has row‑sums = 1

    # ------------------------------------------------------------------
    # 🔟  Inverse VST + restore original library size
    # ------------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)               # (n_cells,)
    safe_libsize = np.where(original_libsize == 0, 1.0, original_libsize)

    # (sqrt‑normalised) → square and re‑scale to original library sizes
    denoised = np.square(blended_norm) * safe_libsize[:, None]

    # Numerical noise can produce tiny negatives – clip to zero
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Adaptive shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink < 0:
        # Adaptive β: 5‑th percentile of the positive output values
        pos_vals = denoised[denoised > 0]
        if pos_vals.size == 0:
            beta = 0.0
        else:
            beta = np.quantile(pos_vals, 0.05)
        if verbose:
            print(f"[magic_denoise] adaptive β‑shrinkage (β={beta:.5g})")
    else:
        beta = float(beta_shrink)

    if beta > 0:
        if verbose:
            print(f"[magic_denoise] applying shrinkage (β={beta:.5g})")
        denoised = _shrink_small_values(denoised, beta)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Return dense array matching input shape.
    # ------------------------------------------------------------------
    return denoised
