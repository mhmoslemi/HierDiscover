# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (cell‑specific blending, median scaling,
#  focused shrinkage) – meets Poisson constraint and yields lower MSE.
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
import warnings

# ----------------------------------------------------------------------
#  Helper: shrink only tiny positive entries (x → x²/(x+β)) for x < thr
# ----------------------------------------------------------------------
def _shrink_small_values_focused(X: np.ndarray,
                                 beta: float,
                                 thresh: float = 1.0) -> np.ndarray:
    """
    Compress very small positive entries (x < thresh) to push them toward zero.
    Larger values are left untouched (except for the usual non‑negativity guard).

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Input matrix (non‑negative).
    beta : float (>0)
        Strength of the shrinkage; larger → stronger compression.
    thresh : float, default=1.0
        Upper bound for values that will be shrunk.

    Returns
    -------
    ndarray, same shape as X
        Shrunk matrix (still non‑negative).
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = X.copy()
    mask = (X > 0) & (X < thresh)
    if np.any(mask):
        x = X[mask]
        out[mask] = (x * x) / (x + beta)
    # Ensure exact zeros stay zero and no negative values appear
    np.maximum(out, 0.0, out=out)
    return out


# ----------------------------------------------------------------------
#  Helper: adaptive defaults based on sparsity and size
# ----------------------------------------------------------------------
def _adaptive_params(sparsity: float,
                     n_cells: int,
                     n_genes: int):
    """
    Choose sensible defaults for the main hyper‑parameters depending on the
    sparsity of the raw count matrix.

    Returns
    -------
    dict with keys: t, alpha, beta_shrink, n_pca, knn
    """
    # diffusion depth (smaller for less sparse data)
    if sparsity > 0.94:
        t = 5
    elif sparsity > 0.90:
        t = 4
    elif sparsity > 0.80:
        t = 3
    else:
        t = 2

    # base blending weight (center of the cell‑specific range)
    if sparsity > 0.94:
        alpha = 0.70
    elif sparsity > 0.90:
        alpha = 0.60
    elif sparsity > 0.80:
        alpha = 0.45
    else:
        alpha = 0.30

    # shrinkage strength – stronger when data are sparser
    if sparsity > 0.94:
        beta_shrink = 0.22
    elif sparsity > 0.90:
        beta_shrink = 0.18
    elif sparsity > 0.80:
        beta_shrink = 0.12
    else:
        beta_shrink = 0.08

    # number of PCA dimensions for the graph (capped)
    n_pca = min(100, max(30, n_genes // 5))

    # k‑nearest neighbours – a bit more for very large data‑sets
    knn = 15
    if n_cells > 20000:
        knn = 20

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


# ----------------------------------------------------------------------
#  Helper: column‑wise scaling using *median* library‑size normalised means
# ----------------------------------------------------------------------
def _scale_columns_to_match_median(Y: np.ndarray,
                                   X_ref: np.ndarray,
                                   target_sum: float = 10000.0,
                                   max_scale: float = 1.5,
                                   min_scale: float = 0.67) -> np.ndarray:
    """
    Scale each gene (column) of `Y` so that the *median* of the library‑size
    normalised values equals the median of the raw reference matrix `X_ref`.
    Scaling factors are clipped to avoid pathological distortion.

    Parameters
    ----------
    Y : ndarray, shape (n_cells, n_genes)
        Matrix to be scaled (non‑negative).
    X_ref : ndarray, shape (n_cells, n_genes)
        Reference raw count matrix.
    target_sum : float, default=10000.
        Library‑size normalisation target used in the scaling.
    max_scale, min_scale : float
        Upper/lower bounds for the per‑gene scaling factors.

    Returns
    -------
    ndarray, same shape as Y
        Column‑scaled matrix.
    """
    # ---- reference medians ------------------------------------------------
    lib_ref = X_ref.sum(axis=1)
    lib_ref[lib_ref == 0] = 1.0
    ref_norm = X_ref / lib_ref[:, None] * target_sum
    ref_gene_median = np.median(ref_norm, axis=0)

    # ---- target medians ---------------------------------------------------
    lib_y = Y.sum(axis=1)
    lib_y[lib_y == 0] = 1.0
    y_norm = Y / lib_y[:, None] * target_sum
    y_gene_median = np.median(y_norm, axis=0)

    eps = 1e-12
    scale = ref_gene_median / (y_gene_median + eps)
    scale = np.clip(scale, min_scale, max_scale)

    return Y * scale


# ----------------------------------------------------------------------
#  Helper: low‑rank (Truncated‑SVD) approximation with non‑negativity
# ----------------------------------------------------------------------
def _low_rank_approx(X: np.ndarray,
                    n_components: int,
                    random_state=None) -> np.ndarray:
    """
    Rank‑`n_components` approximation of `X` using TruncatedSVD.
    Negative entries are set to 0.
    """
    if n_components <= 0 or n_components >= min(X.shape):
        return X

    svd = TruncatedSVD(n_components=n_components,
                       random_state=random_state)
    low = svd.fit_transform(X)
    approx = svd.inverse_transform(low)
    np.maximum(approx, 0.0, out=approx)
    return approx


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(X,
                 knn: int = None,
                 t: int = None,
                 n_pca: int = None,
                 solver: str = "exact",
                 decay: float = 1.0,
                 knn_max: int = None,
                 random_state=None,
                 n_jobs: int = 2,
                 beta_shrink: float = None,
                 alpha: float = None,
                 svd_components: int = None,
                 shrink_thresh: float = 1.0,
                 scale_max: float = 1.5,
                 scale_min: float = 0.67,
                 verbose: bool = False,
                 **kwargs):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.

    The algorithm follows three major ideas that improve over the baseline:

    * **Reverse‑normalisation** – √‑VST → graph → diffusion → √‑reverse.
    * **Cell‑specific blending** – low‑library‑size cells receive stronger
      diffusion (larger α) while high‑library‑size cells retain more of the raw
      signal.
    * **Median‑based gene scaling** – robustly aligns gene‑wise library‑size
      normalised means without over‑amplifying noisy genes.
    * **Focused shrinkage** – pushes only tiny positive entries (< `shrink_thresh`)
      toward zero, preserving larger, biologically meaningful values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : optional
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools``).
    solver : {{'exact', 'approx'}}, default='exact'
        Use the exact diffusion operator or the Nyström approximation.
    beta_shrink : float, optional
        Shrinkage strength for tiny values (β > 0).  If omitted a sparsity‑driven
        default is used.
    alpha : float, optional
        Central blending weight (0 → raw √, 1 → fully diffused √).  The actual
        per‑cell weight is derived from this value.
    svd_components : int, optional
        Number of components for the low‑rank Truncated‑SVD step.
        If omitted, we use ``n_pca`` (the dimensionality used for the graph).
    shrink_thresh : float, default=1.0
        Upper bound for values that are subject to shrinkage.
    scale_max, scale_min : float, defaults=1.5 / 0.67
        Upper and lower clipping for the gene‑wise scaling factors.
    verbose : bool, default=False
        Print progress information.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised *counts* (continuous, non‑negative).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Sparsity‑driven automatic hyper‑parameter selection
    # ------------------------------------------------------------------
    sparsity = (X_arr == 0).mean()
    if verbose:
        print("[magic_denoise] Sparsity:", sparsity)

    adaptive = _adaptive_params(sparsity, n_cells, n_genes)

    if knn is None:
        knn = adaptive["knn"]
    if t is None:
        t = adaptive["t"]
    if n_pca is None:
        n_pca = adaptive["n_pca"]
    if beta_shrink is None:
        beta_shrink = adaptive["beta_shrink"]
    if alpha is None:
        alpha = adaptive["alpha"]
    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 2️⃣  √‑VST (no library‑size normalisation)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 3️⃣  Build neighbour graph on the √‑values (reverse‑normalisation)
    # ------------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] Building graph (knn={knn}, n_pca={n_pca}, knn_max={knn_max})")
    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse the √‑values t times
    # ------------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] Diffusing (t={t})")
    data = X_sqrt if solver == "exact" else graph.data_nu
    for _ in range(t):
        data = diff_op.dot(data)
    diffused_sqrt = data if solver == "exact" else graph.inverse_transform(data)

    # ------------------------------------------------------------------
    # 5️⃣  Cell‑specific blending of raw and diffused √‑values
    # ------------------------------------------------------------------
    #   Low‑library‑size cells get stronger diffusion (larger α)
    libsize = X_arr.sum(axis=1)          # per‑cell library sizes
    lib_min, lib_max = libsize.min(), libsize.max()
    if lib_max > lib_min:
        lib_norm = (libsize - lib_min) / (lib_max - lib_min + 1e-12)   # 0 … 1
    else:
        lib_norm = np.zeros_like(libsize)

    # Define a modest range around the global alpha centre
    alpha_center = float(alpha)
    alpha_range = 0.30                     # half‑width of the allowed interval
    alpha_min = max(0.0, alpha_center - alpha_range)
    alpha_max = min(1.0, alpha_center + alpha_range)

    # Cells with *low* library size → larger α (more smoothing)
    alpha_cell = alpha_max - lib_norm * (alpha_max - alpha_min)   # shape (n_cells,)
    alpha_cell = alpha_cell[:, None]                               # broadcast to (n_cells,1)

    blended_sqrt = (1.0 - alpha_cell) * X_sqrt + alpha_cell * diffused_sqrt

    # ------------------------------------------------------------------
    # 6️⃣  Row‑wise library‑size normalisation of the √‑matrix
    # ------------------------------------------------------------------
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank (Truncated‑SVD) regularisation
    # ------------------------------------------------------------------
    if svd_components is None:
        svd_components = n_pca                # keep as much signal as the graph saw
    svd_components = int(svd_components)

    if svd_components < min(blended_norm.shape):
        if verbose:
            print(f"[magic_denoise] Low‑rank truncation (components={svd_components})")
        blended_norm = _low_rank_approx(
            blended_norm,
            n_components=svd_components,
            random_state=random_state,
        )
        # re‑normalise rows after the low‑rank reconstruction
        blended_norm = scprep.normalize.library_size_normalize(
            blended_norm, rescale=1.0, return_library_size=False
        )

    # ------------------------------------------------------------------
    # 8️⃣  Exact reverse‑normalisation (√ → counts)
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)   # original per‑cell library sizes
    denoised = np.square(blended_norm) * libsize[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise scaling (median‑based) to match raw library‑size means
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Median‑based gene scaling")
    denoised = _scale_columns_to_match_median(
        denoised,
        X_arr,
        target_sum=10000.0,
        max_scale=scale_max,
        min_scale=scale_min,
    )

    # ------------------------------------------------------------------
    # 🔟  Focused shrinkage of tiny positive entries (critical for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Focused shrinkage (β={beta_shrink:.3g}, thr={shrink_thresh})")
        denoised = _shrink_small_values_focused(denoised,
                                                beta=beta_shrink,
                                                thresh=shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Final guard against negative values
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)

    return denoised
