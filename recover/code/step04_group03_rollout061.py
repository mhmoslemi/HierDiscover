# --------------------------------------------------------------
#  Improved MAGIC‑style denoising for scRNA‑seq count data
#  (compatible with the evaluation code in the problem statement)
# --------------------------------------------------------------

from typing import Tuple, Optional

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools


# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------
def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving larger ones unchanged.
    Transform:  x ↦ x²/(x+β)   for x>0, 0 stays 0.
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
    scale = mad * 1.4826          # Gaussian‑approximation of std from MAD
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _cell_dropout_alpha(
    raw_counts: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
) -> np.ndarray:
    """
    Compute a per‑cell blending weight α from the fraction of zero entries.
    Cells with many zeros receive a larger α (more smoothing).
    """
    zero_frac = np.mean(raw_counts == 0, axis=1)          # (n_cells,)
    median_zero = np.median(zero_frac)

    if median_zero == 0.0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero

    cell_alpha = base_alpha * weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


def _select_hvg(
    X: np.ndarray,
    n_hvg: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simple HVG selection based on gene‑wise variance.
    Returns the column indices of the selected genes and the sub‑matrix.
    """
    n_cells, n_genes = X.shape
    if n_hvg is None or n_hvg >= n_genes:
        idx = np.arange(n_genes, dtype=np.int64)
        return idx, X

    # variance on the √‑transformed data (already variance‑stabilised)
    gene_var = np.var(X, axis=0)
    # argpartition gives the top‑n indices efficiently (unordered)
    idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    idx = np.sort(idx)          # deterministic order (optional)
    return idx, X[:, idx]


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 20,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.4,
    scale_features: bool = False,
    robust_scale: bool = False,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    use_hvg: bool = True,
    n_hvg: Optional[int] = None,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion.
    The procedure follows the “reverse‑normalisation” recipe that is known
    to give excellent Poisson scores.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction parameters passed to ``graphtools.Graph``.

    beta_shrink : float, default 0.08
        Strength of the shrinkage of tiny positive values.
        If a negative value is supplied, β is estimated from the 5‑th
        percentile of the positive output (recommended for robustness).

    alpha : float, default 0.4
        Baseline blending weight (used when ``dropout_alpha`` is False).

    scale_features : bool, default False
        If True, scale each gene to unit variance before graph construction.
        When ``robust_scale`` is True, a MAD‑based scaler is used.

    dropout_alpha : bool, default True
        Compute per‑cell blending weights from the dropout (zero) fraction.

    use_hvg : bool, default True
        Build the k‑NN graph on a set of highly‑variable genes only.

    n_hvg : int or None, default None
        Number of HVGs to keep. If ``None``, a sensible default of
        ``min(2000, n_genes)`` is used.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.  All entries are
        non‑negative.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Convert to dense float array (no copy if already appropriate)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣ Square‑root variance‑stabilising transform (no library‑size norm)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣ OPTIONAL – highly‑variable‑gene (HVG) selection for graph building
    # ------------------------------------------------------------------
    if use_hvg:
        if n_hvg is None:
            n_hvg = min(2000, n_genes)
        hvg_idx, X_graph = _select_hvg(X_sqrt, n_hvg=n_hvg)
        if verbose:
            print(f"[magic_denoise] HVG selection: {len(hvg_idx)} genes")
    else:
        hvg_idx = np.arange(n_genes, dtype=np.int64)
        X_graph = X_sqrt

    # ------------------------------------------------------------------
    # 3️⃣ OPTIONAL per‑gene scaling (only on the HVG subset)
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_graph_scaled, gene_scale = _scale_features_mad(X_graph)
            if verbose:
                print("[magic_denoise] robust (MAD) per‑gene scaling applied")
        else:
            X_graph_scaled, gene_scale = _scale_features_std(X_graph)
            if verbose:
                print("[magic_denoise] standard‑deviation per‑gene scaling applied")
    else:
        X_graph_scaled = X_graph
        gene_scale = np.ones(X_graph.shape[1], dtype=np.float64)

    # ------------------------------------------------------------------
    # 4️⃣ Build the k‑NN graph (graphtools) on the (scaled) HVG matrix
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_graph_scaled,
        n_pca=n_pca if X_graph_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                 # row‑stochastic sparse matrix (cells × cells)

    # ------------------------------------------------------------------
    # 5️⃣ Diffuse the full √‑matrix (exact diffusion)
    # ------------------------------------------------------------------
    X_sqrt_orig = X_sqrt.copy()            # keep a copy for later blending
    diffused = X_sqrt_orig
    for i in range(t):
        diffused = diff_op.dot(diffused)   # sparse‑dense multiplication
        if verbose:
            print(f"[magic_denoise] diffusion step {i+1}/{t} done")

    # ------------------------------------------------------------------
    # 6️⃣ Adaptive blending of raw and diffused √‑values
    # ------------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
        blended_sqrt = X_sqrt_orig + cell_alpha[:, None] * (diffused - X_sqrt_orig)
        if verbose:
            print("[magic_denoise] per‑cell adaptive blending applied")
    else:
        a = np.clip(float(alpha), 0.0, 1.0)
        blended_sqrt = (1.0 - a) * X_sqrt_orig + a * diffused
        if verbose:
            print(f"[magic_denoise] scalar blending (α={a:.3f})")

    # ------------------------------------------------------------------
    # 7️⃣ Library‑size normalise the blended √‑matrix (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 8️⃣ Inverse √‑transform and restore the original library size
    # ------------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)               # (n_cells,)
    safe_original_libsize = np.where(original_libsize == 0, 1.0, original_libsize)

    denoised = np.square(blended_norm) * safe_original_libsize[:, None]
    np.maximum(denoised, 0, out=denoised)              # numerical safety

    # ------------------------------------------------------------------
    # 9️⃣ Optional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink < 0:                               # automatic β
        pos_vals = denoised[denoised > 0]
        if pos_vals.size == 0:
            beta = 0.0
        else:
            beta = np.quantile(pos_vals, 0.05)       # 5‑th percentile
        if verbose:
            print(f"[magic_denoise] adaptive β‑shrinkage (β={beta:.5g})")
    else:
        beta = float(beta_shrink)

    if beta > 0.0:
        if verbose:
            print(f"[magic_denoise] applying shrinkage (β={beta:.5g})")
        denoised = _shrink_small_values(denoised, beta)

    # ------------------------------------------------------------------
    # 10️⃣ Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return denoised
