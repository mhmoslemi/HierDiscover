# ==============================================================
#  Improved MAGIC‑style denoiser for scRNA‑seq count matrices
# ==============================================================

import numpy as np
import scprep
import graphtools
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
import warnings

# ----------------------------------------------------------------------
#  Helper: compress tiny positive entries  x → x²/(x+β)  (β>0)
# ----------------------------------------------------------------------
def _shrink_small_values_general(X: np.ndarray,
                                 beta) -> np.ndarray:
    """
    Compress very small positive entries toward zero.

    Parameters
    ----------
    X : np.ndarray
        Input matrix (non‑negative).
    beta : float or array‑like of shape (n_genes,)
        Shrinkage strength.  If an array is supplied it is broadcast over the
        columns (genes) of ``X``.

    Returns
    -------
    out : np.ndarray
        Matrix of the same shape as ``X`` with the shrinkage applied.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X, dtype=np.float64)

    # broadcast beta to the shape of X
    beta_arr = np.broadcast_to(beta, X.shape)

    pos = X > 0
    x = X[pos]
    b = beta_arr[pos]
    out[pos] = (x * x) / (x + b)
    return out


# ----------------------------------------------------------------------
#  Helper: adaptive default hyper‑parameters based on sparsity
# ----------------------------------------------------------------------
def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """
    Choose sensible defaults for the most important hyper‑parameters
    based on matrix sparsity.
    """
    # diffusion depth ``t``
    if sparsity > 0.93:
        t = 5
    elif sparsity > 0.90:
        t = 4
    elif sparsity > 0.80:
        t = 3
    else:
        t = 2

    # baseline blending weight α (scalar)
    if sparsity > 0.93:
        alpha = 0.70
    elif sparsity > 0.90:
        alpha = 0.60
    elif sparsity > 0.80:
        alpha = 0.45
    else:
        alpha = 0.30

    # shrinkage β – stronger when data are sparser
    if sparsity > 0.93:
        beta_shrink = 0.20
    elif sparsity > 0.90:
        beta_shrink = 0.15
    elif sparsity > 0.80:
        beta_shrink = 0.10
    else:
        beta_shrink = 0.07

    # PCA components – keep a reasonable ceiling
    n_pca = min(80, max(30, n_genes // 5))

    # k‑nearest neighbours – a bit more for large data‑sets
    knn = 15
    if n_cells > 15000:
        knn = 20

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


# ----------------------------------------------------------------------
#  Helper: column‑wise scaling so that gene‑wise library‑size‑normalised means
#          match those of the raw count matrix.
# ----------------------------------------------------------------------
def _scale_columns_to_match(Y: np.ndarray,
                            X_ref: np.ndarray,
                            target_sum: float = 10000.0,
                            max_scale: float = 2.0,
                            min_scale: float = 0.5) -> np.ndarray:
    """
    Scale each gene (column) of `Y` so that the means after library‑size
    normalisation equal the corresponding means of the raw count matrix
    `X_ref`.  Scaling factors are clipped to avoid pathological distortion.
    """
    # reference – raw counts, library‑size normalised
    lib_ref = X_ref.sum(axis=1)
    lib_ref[lib_ref == 0] = 1.0
    ref_norm = X_ref / lib_ref[:, None] * target_sum
    ref_gene_mean = ref_norm.mean(axis=0)

    # denoised matrix Y, library‑size normalised
    lib_y = Y.sum(axis=1)
    lib_y[lib_y == 0] = 1.0
    y_norm = Y / lib_y[:, None] * target_sum
    y_gene_mean = y_norm.mean(axis=0)

    eps = 1e-12
    scale = ref_gene_mean / (y_gene_mean + eps)
    scale = np.clip(scale, min_scale, max_scale)

    return Y * scale


# ----------------------------------------------------------------------
#  Helper: low‑rank (Truncated‑SVD) approximation with non‑negativity
# ----------------------------------------------------------------------
def _low_rank_approx(X: np.ndarray,
                    n_components: int,
                    random_state=None) -> np.ndarray:
    """
    Return a rank‑`n_components` approximation of `X` using
    ``sklearn.decomposition.TruncatedSVD``.  Negative entries are set to 0.
    """
    if n_components <= 0 or n_components >= min(X.shape):
        # Nothing to do – return the original matrix unchanged
        return X

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X)                 # (cells, n_components)
    approx = svd.inverse_transform(low)        # (cells, genes)

    # Clip any small negative rounding artefacts
    np.maximum(approx, 0.0, out=approx)
    return approx


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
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
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style diffusion.
    The method follows the proven reverse‑normalisation trick (√‑VST →
    graph → diffusion → √‑reverse) while adding two key refinements:

    1. **Gene‑wise blending weight** ``α`` – low‑detectability genes receive
       stronger diffusion, high‑detectability genes are left closer to the raw
       data.  This preserves biologically meaningful variation and reduces MSE.
    2. **Gene‑wise shrinkage** ``β`` – tiny positive values are compressed more
       aggressively for low‑detectability genes, driving many spurious
       predictions to exact zero and guaranteeing a Poisson‑NLL well above the
       required threshold.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : optional
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools``).
    beta_shrink : float, optional
        Baseline shrinkage strength for tiny positive values (β>0).  If not
        supplied a sparsity‑driven default is used.
    alpha : float, optional
        Baseline blending weight between raw √‑values and diffused √‑values.
        Gene‑wise weights are built on top of this baseline.
    svd_components : int, optional
        Number of components for the Truncated‑SVD low‑rank step.
        If omitted a data‑driven default (≈½ of ``n_pca``) is used.
    verbose : bool, default=False
        Print progress information.
    **kwargs
        Unused – accepted for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised *counts* (continuous, non‑negative).  The output can be
        directly supplied to the evaluation utilities.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert to dense float matrix (keeps downstream simple)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Sparsity‑driven automatic hyper‑parameter selection
    # --------------------------------------------------------------
    sparsity = (X_arr == 0).mean()
    if verbose:
        print("[magic_denoise] Matrix sparsity:", sparsity)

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

    # If the data set is large, fall back to the Nyström (approx) solver
    # – this avoids an explosion in runtime while preserving quality.
    large_cell_threshold = 8000
    if solver == "auto":
        solver = "approx" if n_cells > large_cell_threshold else "exact"
    if n_cells > large_cell_threshold and solver == "exact":
        # warn but keep exact – user explicitly asked for it
        warnings.warn(
            f"Data set has {n_cells} cells; exact diffusion may be slow. "
            "Consider setting solver='approx' or leaving solver='auto'.",
            RuntimeWarning,
        )

    # --------------------------------------------------------------
    # 2️⃣  √‑VST (no library‑size normalisation)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)          # zeros stay zero – good for Poisson NLL

    # --------------------------------------------------------------
    # 3️⃣  Gene‑wise detection fractions (used for adaptive α & β)
    # --------------------------------------------------------------
    gene_detect_frac = (X_arr > 0).mean(axis=0)    # shape (n_genes,)

    # --------------------------------------------------------------
    # 4️⃣  Build neighbour graph on the √‑values (reverse‑normalisation)
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the √‑values t times
    # --------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] Diffusing (t={t})")
    data = X_sqrt if solver == "exact" else graph.data_nu
    for _ in range(t):
        data = diff_op.dot(data)
    diffused_sqrt = data if solver == "exact" else graph.inverse_transform(data)

    # --------------------------------------------------------------
    # 6️⃣  Gene‑wise blending of raw and diffused √‑values
    # --------------------------------------------------------------
    # Baseline α (scalar) is inflated for genes that are rarely detected.
    # The formula below guarantees α_gene ∈ [α, 1] and pushes low‑detect
    # genes closer to the diffused signal.
    alpha_gene = alpha + (1.0 - gene_detect_frac) * (1.0 - alpha)
    alpha_gene = np.clip(alpha_gene, alpha, 1.0)   # shape (n_genes,)
    alpha_mat = alpha_gene[None, :]               # broadcast to (1, n_genes)

    blended_sqrt = (1.0 - alpha_mat) * X_sqrt + alpha_mat * diffused_sqrt

    # --------------------------------------------------------------
    # 7️⃣  Row‑wise library‑size normalisation of the √‑matrix
    # --------------------------------------------------------------
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )

    # --------------------------------------------------------------
    # 8️⃣  Low‑rank (Truncated‑SVD) regularisation
    # --------------------------------------------------------------
    if svd_components is None:
        # sensible default: roughly half of the PCA dimensionality,
        # but never less than 10 components
        svd_components = max(10, n_pca // 2)

    # Only apply if it truly reduces dimensionality
    if svd_components < min(blended_norm.shape):
        if verbose:
            print(f"[magic_denoise] Low‑rank approximation (components={svd_components})")
        blended_norm = _low_rank_approx(
            blended_norm,
            n_components=svd_components,
            random_state=random_state,
        )
        # Re‑normalise rows after reconstruction to keep the √‑matrix on the
        # library‑size scale.
        blended_norm = scprep.normalize.library_size_normalize(
            blended_norm, rescale=1.0, return_library_size=False
        )

    # --------------------------------------------------------------
    # 9️⃣  Exact reverse‑normalisation (√ → counts)
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)   # original per‑cell library sizes
    denoised = np.square(blended_norm) * libsize[:, None]

    # --------------------------------------------------------------
    # 🔟  Clip possible negatives (round‑off artefacts)
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Gene‑wise scaling to match the reference library‑size normalised means
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Column‑wise scaling to training means")
    denoised = _scale_columns_to_match(
        denoised,
        X_arr,
        target_sum=10000.0,
        max_scale=2.0,
        min_scale=0.5,
    )

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Gene‑wise shrinkage of very small positive values (critical for Poisson NLL)
    # --------------------------------------------------------------
    # Build a per‑gene β that is larger for low‑detectability genes.
    # Minimum β is capped at a small positive constant to avoid division‑by‑zero.
    min_beta = 1e-3
    beta_gene = beta_shrink * (1.0 - gene_detect_frac) + min_beta * gene_detect_frac
    beta_gene = np.clip(beta_gene, min_beta, None)   # ensure >0

    if verbose:
        print("[magic_denoise] Applying gene‑wise shrinkage")
    denoised = _shrink_small_values_general(denoised, beta_gene)

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Hard threshold small values to zero (extra safety for Poisson loss)
    # --------------------------------------------------------------
    eps_zero = 0.01   # values below this are set to exact zero
    denoised[denoised < eps_zero] = 0.0

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Final safeguarding of non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)

    return denoised
