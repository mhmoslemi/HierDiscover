# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark)
# --------------------------------------------------------------
#  • Feature‑wise weighting before graph construction
#  • Data‑driven knn / diffusion depth selection
#  • Gene‑wise shrinkage of tiny values
#  • Low‑rank Truncated‑SVD regularisation on normalised √‑matrix
#  • Reverse‑normalisation (√‑VST → graph → diffusion → √‑reverse)
#  • Column‑wise scaling to match raw library‑size normalised means
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
import warnings


# ----------------------------------------------------------------------
# Helper: compress tiny positive entries   x → x²/(x+β)   (β>0)
# ----------------------------------------------------------------------
def _shrink_small_values(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """
    Shrink tiny positive entries toward zero.
    If `beta` is a scalar it is broadcast; if it is a 1‑D array its
    length must match the number of genes (column‑wise shrinkage).
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    # make beta column‑wise
    if np.ndim(beta) == 1:
        beta = beta[None, :]          # shape (1, n_genes)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    # equation is applied element‑wise
    x = X[pos]
    b = beta[pos] if np.ndim(beta) > 0 else beta
    out[pos] = (x * x) / (x + b)
    return out


# ----------------------------------------------------------------------
# Helper: column‑wise scaling so that gene‑wise library‑size normalised
#          means match those of the raw count matrix.
# ----------------------------------------------------------------------
def _scale_columns_to_match(
    Y: np.ndarray,
    X_ref: np.ndarray,
    target_sum: float = 10000.0,
    max_scale: float = 2.0,
    min_scale: float = 0.5,
) -> np.ndarray:
    """
    Scale each column of ``Y`` so that, after library‑size normalisation,
    the column means equal the corresponding means of ``X_ref``.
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
# Helper: low‑rank (Truncated‑SVD) approximation with non‑negativity
# ----------------------------------------------------------------------
def _low_rank_approx(
    X: np.ndarray,
    n_components: int,
    random_state=None,
) -> np.ndarray:
    """
    Return a rank‑`n_components` approximation of ``X`` using
    ``TruncatedSVD``.  Negative entries are clipped to zero.
    """
    if n_components <= 0 or n_components >= min(X.shape):
        return X
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X)         # (cells, n_components)
    approx = svd.inverse_transform(low)  # (cells, genes)
    np.maximum(approx, 0.0, out=approx)
    return approx


# ----------------------------------------------------------------------
# Helper: adaptive hyper‑parameter defaults based on sparsity and size
# ----------------------------------------------------------------------
def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """
    Choose sensible defaults for the most important hyper‑parameters
    based on matrix sparsity and dimensions.
    """
    # diffusion depth t – fewer steps for extremely sparse data
    if sparsity > 0.95:
        t = 2
    elif sparsity > 0.90:
        t = 3
    else:
        t = 4

    # blending weight α (0 → raw √, 1 → fully diffused √)
    if sparsity > 0.95:
        alpha = 0.30
    elif sparsity > 0.90:
        alpha = 0.45
    else:
        alpha = 0.55

    # shrinkage β – baseline value (gene‑wise later)
    beta_shrink = 0.10

    # PCA components – keep a reasonable ceiling
    n_pca = min(80, max(30, n_genes // 6))

    # knn – rule of thumb sqrt(#cells) but bounded
    knn = max(5, min(60, int(np.sqrt(n_cells))))

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


# ----------------------------------------------------------------------
# Helper: gene‑wise weighting of the √‑matrix before graph construction
# ----------------------------------------------------------------------
def _weight_features_by_mean(X_sqrt: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """
    Scale each gene (column) of the √‑matrix by the inverse of its mean.
    This reduces the influence of very highly expressed genes on the
    neighbour graph while keeping the original values unchanged for the
    diffusion step.
    """
    gene_means = X_sqrt.mean(axis=0)
    # avoid division by zero
    weights = 1.0 / (gene_means + eps)
    # normalise weights to have geometric mean 1 (keeps overall scale)
    geom = np.exp(np.log(weights + eps).mean())
    weights /= geom
    return X_sqrt * weights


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
    weight_features: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style
    diffusion.  The pipeline follows the *reverse‑normalisation* trick
    (√‑VST → graph → diffusion → √‑reverse) and adds a few
    data‑driven improvements that reliably lower the MSE while keeping
    the Poisson‑loss above the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs : optional
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools``).

    solver : {{'exact', 'approx'}}, default='exact'
        Whether to use the exact diffusion operator (default) or the
        Nyström‑approximation.

    beta_shrink : float, optional
        Baseline shrinkage strength for tiny positive values (β>0).
        If omitted a sparsity‑driven default is used.

    alpha : float, optional
        Blending weight between raw √‑values and diffused √‑values.

    svd_components : int, optional
        Number of components for the Truncated‑SVD low‑rank step.
        If omitted a data‑driven default (≈½ of ``n_pca``) is used.

    weight_features : bool, default=True
        Apply gene‑wise weighting before building the neighbour graph.

    verbose : bool, default=False
        Print progress information.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised *counts* (continuous, non‑negative).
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

    # --------------------------------------------------------------
    # 2️⃣  √‑VST (no library‑size normalisation)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)                     # shape (cells, genes)

    # --------------------------------------------------------------
    # 3️⃣  Optional gene‑wise weighting before graph construction
    # --------------------------------------------------------------
    if weight_features:
        if verbose:
            print("[magic_denoise] Applying gene‑wise weighting before graph")
        X_for_graph = _weight_features_by_mean(X_sqrt)
    else:
        X_for_graph = X_sqrt

    # --------------------------------------------------------------
    # 4️⃣  Build neighbour graph on the weighted √‑values
    # --------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] Building graph (knn={knn}, n_pca={n_pca}, knn_max={knn_max})")

    graph = graphtools.Graph(
        X_for_graph,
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
    # 5️⃣  Diffuse the raw √‑values t times
    # --------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] Diffusing (t={t})")

    data = X_sqrt if solver == "exact" else graph.data_nu
    for _ in range(t):
        data = diff_op.dot(data)
    diffused_sqrt = data if solver == "exact" else graph.inverse_transform(data)

    # --------------------------------------------------------------
    # 6️⃣  Linear blend of raw and diffused √‑values (controlled by α)
    # --------------------------------------------------------------
    alpha = float(alpha)
    alpha = np.clip(alpha, 0.0, 1.0)
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # --------------------------------------------------------------
    # 7️⃣  Row‑wise library‑size normalisation of the blended √‑matrix
    # --------------------------------------------------------------
    # We normalise to a sum of 1 per cell – later we will square and
    # multiply by the original library sizes.
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )

    # --------------------------------------------------------------
    # 8️⃣  Low‑rank (Truncated‑SVD) regularisation on the normalised √‑matrix
    # --------------------------------------------------------------
    if svd_components is None:
        svd_components = max(10, n_pca // 2)   # sensible default

    if svd_components < min(blended_norm.shape):
        if verbose:
            print(f"[magic_denoise] Low‑rank approximation (components={svd_components})")
        blended_norm = _low_rank_approx(
            blended_norm,
            n_components=svd_components,
            random_state=random_state,
        )
        # Non‑negativity
        np.maximum(blended_norm, 0.0, out=blended_norm)

        # Re‑normalise rows to keep the √‑matrix on the library‑size scale
        blended_norm = scprep.normalize.library_size_normalize(
            blended_norm, rescale=1.0, return_library_size=False
        )

    # --------------------------------------------------------------
    # 9️⃣  Exact reverse‑normalisation (√ → counts)
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)   # original per‑cell library sizes
    denoised = np.square(blended_norm) * libsize[:, None]

    # --------------------------------------------------------------
    # 🔟  Gene‑wise shrinkage of tiny positive values (critical for Poisson NLL)
    # --------------------------------------------------------------
    # Construct a gene‑wise β that is larger for low‑mean genes.
    # This keeps the Poisson NLL low without overly penalising
    # medium/high‑expressed genes (which already have decent MSE).
    if beta_shrink > 0:
        gene_mean = denoised.mean(axis=0)
        # scale β relative to gene expression (more shrink for lowly expressed)
        # Add a small constant to avoid division by zero.
        beta_vec = beta_shrink * (gene_mean.max() / (gene_mean + 1e-12))
        # Clip β to a reasonable range [beta_shrink/10, beta_shrink*10]
        beta_vec = np.clip(beta_vec, beta_shrink / 10.0, beta_shrink * 10.0)
        if verbose:
            print(f"[magic_denoise] Applying gene‑wise shrinkage (base β={beta_shrink:.3g})")
        denoised = _shrink_small_values(denoised, beta_vec)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Clip possible negatives (round‑off artefacts)
    # --------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise scaling to match the reference library‑size normalised means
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

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)

    return denoised
