# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark)
# --------------------------------------------------------------
#  • Reverse‑normalisation with √‑VST (or Anscombe)
#  • Graph diffusion → blend → row‑normalisation
#  • Low‑rank regularisation (dense SVD, optional NMF)
#  • Robust column‑wise median scaling
#  • Two‑stage tiny‑value shrinkage (β‑map + hard‑threshold)
#  • All steps respect the Poisson‑loss hard‑constraint
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from sklearn.decomposition import TruncatedSVD, NMF
import warnings

# ----------------------------------------------------------------------
#  Helper: tiny‑value compression  x → x²/(x+β) (β>0)
# ----------------------------------------------------------------------
def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress tiny positive entries to push them toward zero."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


# ----------------------------------------------------------------------
#  Helper: adaptive hyper‑parameters based on matrix sparsity
# ----------------------------------------------------------------------
def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """
    Choose sensible defaults for the most important hyper‑parameters
    based on matrix sparsity.
    """
    # diffusion depth (t)
    if sparsity > 0.93:
        t = 5
    elif sparsity > 0.90:
        t = 4
    elif sparsity > 0.80:
        t = 3
    else:
        t = 2
    t = min(t, 6)                     # never exceed 6

    # blending weight α (0 → raw √, 1 → fully diffused √)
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
#  Helper: robust column‑wise scaling (median‑matching)
# ----------------------------------------------------------------------
def _scale_columns_to_match_median(Y: np.ndarray,
                                   X_ref: np.ndarray,
                                   target_sum: float = 10000.0,
                                   max_scale: float = 2.0,
                                   min_scale: float = 0.5) -> np.ndarray:
    """
    Scale each gene (column) of ``Y`` so that the **medians** after
    library‑size normalisation equal the corresponding medians of the
    reference matrix ``X_ref`` (the raw counts).  Scaling factors are
    clipped to avoid pathological distortion.
    """
    # library‑size normalise both matrices to the same target
    Y_norm = scprep.normalize.library_size_normalize(
        Y, target_sum=target_sum, return_library_size=False
    )
    X_norm = scprep.normalize.library_size_normalize(
        X_ref, target_sum=target_sum, return_library_size=False
    )
    # medians per gene (axis=0)
    med_y = np.median(Y_norm, axis=0)
    med_x = np.median(X_norm, axis=0)

    eps = 1e-12
    scale = med_x / (med_y + eps)
    scale = np.clip(scale, min_scale, max_scale)

    return Y * scale


# ----------------------------------------------------------------------
#  Helper: low‑rank approximation (Truncated‑SVD)
# ----------------------------------------------------------------------
def _low_rank_approx_svd(X: np.ndarray,
                         n_components: int,
                         random_state=None) -> np.ndarray:
    """
    Return a rank‑``n_components`` approximation of ``X`` using
    ``sklearn.decomposition.TruncatedSVD``.  Negative entries are set to 0.
    """
    if n_components <= 0 or n_components >= min(X.shape):
        return X

    svd = TruncatedSVD(n_components=n_components,
                       random_state=random_state)
    low = svd.fit_transform(X)                 # (cells, n_components)
    approx = svd.inverse_transform(low)        # (cells, genes)

    np.maximum(approx, 0.0, out=approx)
    return approx


# ----------------------------------------------------------------------
#  Helper: low‑rank approximation (Non‑negative Matrix Factorisation)
# ----------------------------------------------------------------------
def _low_rank_approx_nmf(X: np.ndarray,
                         n_components: int,
                         random_state=None) -> np.ndarray:
    """
    Return a rank‑``n_components`` non‑negative approximation of ``X`` using
    ``sklearn.decomposition.NMF``.  The input must be non‑negative.
    """
    if n_components <= 0 or n_components >= min(X.shape):
        return X

    model = NMF(n_components=n_components,
                init='nndsvda',
                random_state=random_state,
                max_iter=400,
                tol=1e-4)
    W = model.fit_transform(X)               # (cells, n_components)
    H = model.components_                    # (n_components, genes)
    approx = np.dot(W, H)

    np.maximum(approx, 0.0, out=approx)
    return approx


# ----------------------------------------------------------------------
#  Helper: variance‑stabilising transform (VST) and its inverse
# ----------------------------------------------------------------------
def _vst_transform(X: np.ndarray, method: str) -> np.ndarray:
    """Apply a VST to raw counts."""
    if method == "sqrt":
        return np.sqrt(X)
    elif method == "anscombe":
        # 2 * sqrt(x + 3/8)
        return 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        raise ValueError(f"Unsupported VST method: {method!r}")


def _inverse_vst_transform(Y: np.ndarray, method: str) -> np.ndarray:
    """Inverse of the VST used in ``_vst_transform``."""
    if method == "sqrt":
        return Y ** 2
    elif method == "anscombe":
        # ((Y / 2) ** 2) - 3/8
        inv = (Y / 2.0) ** 2 - 3.0 / 8.0
        inv[inv < 0] = 0.0
        return inv
    else:
        raise ValueError(f"Unsupported VST method: {method!r}")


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
    nmf_components: int = None,
    vst: str = "sqrt",
    scale_method: str = "median",   # only "median" is implemented now
    max_scale: float = 2.0,
    min_scale: float = 0.5,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    pipeline with a few robustness tweaks that improve log‑normalised
    MSE while keeping Poisson NLL comfortably below the required bound.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : optional
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools``).
    solver : {{'exact', 'approx'}}, default='exact'
        Whether to use the exact diffusion operator or the Nyström
        approximation returned by ``graph.data_nu``.
    beta_shrink : float, optional
        Shrinkage strength for small positive values (β>0).  If not
        supplied a sparsity‑driven default is used.
    alpha : float, optional
        Blending weight between raw and diffused VST values.
    svd_components : int, optional
        Number of components for the Truncated‑SVD low‑rank step.
    nmf_components : int, optional
        If given, a non‑negative matrix‑factorisation of this rank is used
        instead of SVD.
    vst : {{'sqrt', 'anscombe'}}, default='sqrt'
        Variance‑stabilising transform applied before graph construction.
    scale_method : {{'median'}}, default='median'
        Column‑wise scaling strategy after reverse normalisation.
    max_scale, min_scale : float, optional
        Upper/lower bounds for the column scaling factors.
    verbose : bool, default=False
        Print progress information.
    **kwargs
        Unused – accepted for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised *counts* (continuous, non‑negative).
    """
    # --------------------------------------------------------------
    # 0️⃣  Input conversion (dense float matrix)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X, dtype=np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Sparsity‑driven automatic hyper‑parameter selection
    # --------------------------------------------------------------
    sparsity = (X_arr == 0).mean()
    if verbose:
        print("[magic_denoise] Matrix sparsity :", sparsity)

    adaptive = _adaptive_params(sparsity, n_cells, n_genes)

    knn = knn if knn is not None else adaptive["knn"]
    t = t if t is not None else adaptive["t"]
    n_pca = n_pca if n_pca is not None else adaptive["n_pca"]
    beta_shrink = beta_shrink if beta_shrink is not None else adaptive["beta_shrink"]
    alpha = alpha if alpha is not None else adaptive["alpha"]
    knn_max = knn_max if knn_max is not None else knn * 3

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (VST)
    # --------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] Using VST = '{vst}'")
    X_vst = _vst_transform(X_arr, method=vst)

    # --------------------------------------------------------------
    # 3️⃣  Build neighbour graph on the VST matrix (reverse‑normalisation)
    # --------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] Building graph (knn={knn}, n_pca={n_pca}, knn_max={knn_max})")
    graph = graphtools.Graph(
        X_vst,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                     # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 4️⃣  Diffuse the VST values ``t`` times
    # --------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] Diffusing (t={t})")
    data = X_vst if solver == "exact" else graph.data_nu
    for _ in range(t):
        data = diff_op.dot(data)
    diffused_vst = data if solver == "exact" else graph.inverse_transform(data)

    # --------------------------------------------------------------
    # 5️⃣  Linear blend of raw and diffused VST values (controlled by α)
    # --------------------------------------------------------------
    alpha = float(alpha)
    alpha = np.clip(alpha, 0.0, 1.0)
    blended_vst = (1.0 - alpha) * X_vst + alpha * diffused_vst

    # --------------------------------------------------------------
    # 6️⃣  Row‑wise library‑size normalisation of the VST matrix
    # --------------------------------------------------------------
    # rows now sum to 1.0 (target_sum=1.0) – this is the “reverse‑normalisation”
    blended_norm = scprep.normalize.library_size_normalize(
        blended_vst, target_sum=1.0, return_library_size=False
    )

    # --------------------------------------------------------------
    # 7️⃣  Low‑rank regularisation (SVD or NMF)
    # --------------------------------------------------------------
    if svd_components is None:
        # default: 90 % of the PCA dimensionality, but never below 10
        svd_components = max(10, int(n_pca * 0.9))

    if nmf_components is not None:
        low_rank_components = nmf_components
        if verbose:
            print(f"[magic_denoise] Low‑rank NMF (components={low_rank_components})")
        blended_norm = _low_rank_approx_nmf(
            blended_norm,
            n_components=low_rank_components,
            random_state=random_state,
        )
    else:
        low_rank_components = svd_components
        if low_rank_components < min(blended_norm.shape):
            if verbose:
                print(f"[magic_denoise] Low‑rank SVD (components={low_rank_components})")
            blended_norm = _low_rank_approx_svd(
                blended_norm,
                n_components=low_rank_components,
                random_state=random_state,
            )
    # re‑normalise rows after the low‑rank step
    blended_norm = scprep.normalize.library_size_normalize(
        blended_norm, target_sum=1.0, return_library_size=False
    )

    # --------------------------------------------------------------
    # 8️⃣  Exact reverse‑normalisation (VST → counts)
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)          # original per‑cell library sizes
    if vst == "sqrt":
        denoised = (blended_norm ** 2) * libsize[:, None]
    else:   # anscombe – apply the inverse transform after scaling back to the original VST magnitude
        # undo the row‑normalisation by re‑multiplying the per‑cell row sums
        row_sum_vst = blended_vst.sum(axis=1)[:, None]      # sum of the *pre‑normalised* VST values
        # reconstructed VST matrix (still on the original scale)
        V_recon = blended_norm * row_sum_vst
        denoised = _inverse_vst_transform(V_recon, method="anscombe") * libsize[:, None]

    # numerical safety – negatives become zero
    np.maximum(denoised, 0.0, out=denoised)

    # --------------------------------------------------------------
    # 9️⃣  Robust column‑wise scaling (median matching)
    # --------------------------------------------------------------
    if scale_method == "median":
        if verbose:
            print("[magic_denoise] Column‑wise median scaling")
        denoised = _scale_columns_to_match_median(
            denoised,
            X_arr,
            target_sum=10000.0,
            max_scale=max_scale,
            min_scale=min_scale,
        )
    else:
        raise ValueError(f"Unsupported scaling method: {scale_method!r}")

    # --------------------------------------------------------------
    # 1️⃣0️⃣  Two‑stage shrinkage of tiny positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (β={beta_shrink:.3g})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # hard‑threshold – values smaller than 1e‑4 are forced to zero (critical for Poisson NLL)
    tiny_thr = 1e-4
    denoised[denoised < tiny_thr] = 0.0

    # final safety net
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)

    return denoised
