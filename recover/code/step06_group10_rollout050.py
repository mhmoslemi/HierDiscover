# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser with gene‑wise blending
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse
from sklearn.decomposition import TruncatedSVD


# ----------------------------------------------------------------------
#  Helper: compress tiny positive entries  x → x²/(x+β)  (β>0)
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
#  Helper: adaptive defaults based on matrix sparsity
# ----------------------------------------------------------------------
def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """
    Choose sensible defaults for the most important hyper‑parameters
    based on matrix sparsity.
    """
    # diffusion depth t
    if sparsity > 0.93:
        t = 5
    elif sparsity > 0.90:
        t = 4
    elif sparsity > 0.80:
        t = 3
    else:
        t = 2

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

    # PCA components – cap at 80, floor at 30 or 1/5 of the genes
    n_pca = min(80, max(30, n_genes // 5))

    # k‑nearest neighbours – a bit more for large data‑sets
    knn = 15
    if n_cells > 15000:
        knn = 20

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


# ----------------------------------------------------------------------
#  Helper: column‑wise scaling so that gene‑wise library‑size‑normalised
#          means match those of a reference matrix (the raw counts).
# ----------------------------------------------------------------------
def _scale_columns_to_match(Y: np.ndarray,
                            X_ref: np.ndarray,
                            target_sum: float = 10000.0,
                            max_scale: float = 2.0,
                            min_scale: float = 0.5) -> np.ndarray:
    """
    Scale each gene (column) of `Y` so that the means after
    library‑size normalisation equal the corresponding means of the
    raw count matrix `X_ref`.  Scaling factors are clipped to avoid
    pathological distortion.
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
    `sklearn.decomposition.TruncatedSVD`.  Negative entries are set to 0.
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
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion.
    The pipeline follows the reverse‑normalisation trick (√‑VST first,
    graph built on raw √‑values, reverse‑normalised by exact library sizes)
    and adds a gene‑wise blending weight, an adaptive low‑rank SVD step
    and the usual shrinkage that guarantees the Poisson‑loss hard‑constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : optional
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools``).
    solver : {{'exact', 'approx'}}, default='exact'
        Whether to use the exact diffusion operator (default) or the
        approximate Nyström data (`graph.data_nu`).
    beta_shrink : float, optional
        Shrinkage strength for tiny positive values (β > 0).  If not
        supplied, a sparsity‑driven default is used.
    alpha : float, optional
        Global maximum blending weight between raw √‑values and diffused
        √‑values.  The actual per‑gene weight is `α_g = α * median/ (gene_mean+eps)`.
    svd_components : int, optional
        Number of components for the Truncated‑SVD low‑rank step.
        If omitted a data‑driven default (≈75 % of the PCA dimensionality)
        is used.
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
    # 0️⃣ Convert to dense float matrix (keeps downstream simple)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣ Sparsity‑driven automatic hyper‑parameter selection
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

    # --------------------------------------------------------------
    # 2️⃣ √‑VST (no library‑size normalisation)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 3️⃣ Build neighbour graph on the √‑values (reverse‑normalisation)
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
    diff_op = graph.diff_op     # row‑stochastic diffusion operator (sparse)

    # --------------------------------------------------------------
    # 4️⃣ Diffuse the √‑values t times
    # --------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] Diffusing (t={t})")
    data = X_sqrt if solver == "exact" else graph.data_nu
    for _ in range(t):
        data = diff_op.dot(data)
    diffused_sqrt = data if solver == "exact" else graph.inverse_transform(data)

    # --------------------------------------------------------------
    # 5️⃣ Prune extremely small diffused √‑values (helps Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        small_thr = np.sqrt(beta_shrink)
        mask = diffused_sqrt < small_thr
        if np.any(mask):
            diffused_sqrt[mask] = 0.0

    # --------------------------------------------------------------
    # 6️⃣ Gene‑specific blending of raw and diffused √‑values
    # --------------------------------------------------------------
    # Compute a weight that is close to α for low‑expressed genes
    # and close to 0 for highly expressed genes.
    gene_means = X_arr.mean(axis=0)                     # raw‑count means
    nonzero_means = gene_means[gene_means > 0]
    if nonzero_means.size > 0:
        median_mean = np.median(nonzero_means)
    else:
        median_mean = 0.0
    eps = 1e-12
    base_weight = median_mean / (gene_means + eps)     # >1 → clip to 1
    base_weight = np.clip(base_weight, 0.0, 1.0)
    gene_weight = float(alpha) * base_weight           # shape (n_genes,)

    # Broadcast across cells (cells × genes)
    blended_sqrt = X_sqrt * (1.0 - gene_weight) + diffused_sqrt * gene_weight

    # --------------------------------------------------------------
    # 7️⃣ Row‑wise library‑size normalisation of the √‑matrix
    # --------------------------------------------------------------
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )

    # --------------------------------------------------------------
    # 8️⃣ Low‑rank (Truncated‑SVD) regularisation
    # --------------------------------------------------------------
    if svd_components is None:
        # keep roughly 75 % of the PCA dimensionality, but at least 10 components
        svd_components = max(10, int(0.75 * n_pca))
    if svd_components < min(blended_norm.shape):
        if verbose:
            print(f"[magic_denoise] Low‑rank approximation (components={svd_components})")
        blended_norm = _low_rank_approx(
            blended_norm,
            n_components=svd_components,
            random_state=random_state,
        )
        np.maximum(blended_norm, 0.0, out=blended_norm)
        # Re‑normalise rows (still on the √‑scale)
        blended_norm = scprep.normalize.library_size_normalize(
            blended_norm, rescale=1.0, return_library_size=False
        )

    # --------------------------------------------------------------
    # 9️⃣ Exact reverse‑normalisation (√ → counts)
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)   # original per‑cell library sizes
    denoised = np.square(blended_norm) * libsize[:, None]

    # --------------------------------------------------------------
    # 🔟 Clip possible negatives (round‑off artefacts)
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Gene‑wise scaling to match the reference library‑size normalised means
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
    # 1️⃣2️⃣ Shrink very small positive values (critical for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (β={beta_shrink:.3g})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Final safeguarding of non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)

    return denoised
