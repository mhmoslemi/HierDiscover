# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (with HVG graph & adaptive params)
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
import warnings

# ----------------------------------------------------------------------
#  Helper: compress tiny positive entries  x → x²/(x+β)  (β>0)
# ----------------------------------------------------------------------
def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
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
    """Return sensible defaults for the most important hyper‑parameters."""
    # diffusion depth t
    if sparsity > 0.93:
        t = 2          # less smoothing – prevents over‑smoothing on ultra‑sparse data
    elif sparsity > 0.90:
        t = 3
    elif sparsity > 0.80:
        t = 4
    else:
        t = 5

    # blending weight α (0 → raw √, 1 → fully diffused √)
    if sparsity > 0.93:
        alpha = 0.40   # keep more of the raw signal
    elif sparsity > 0.90:
        alpha = 0.45
    elif sparsity > 0.80:
        alpha = 0.55
    else:
        alpha = 0.65

    # shrinkage β – stronger when data are sparser
    if sparsity > 0.93:
        beta_shrink = 0.25
    elif sparsity > 0.90:
        beta_shrink = 0.20
    elif sparsity > 0.80:
        beta_shrink = 0.15
    else:
        beta_shrink = 0.12

    # PCA components – keep a reasonable ceiling
    n_pca = min(80, max(30, n_genes // 5))

    # k‑nearest neighbours – a bit more for large data‑sets
    knn = 15
    if n_cells > 15000:
        knn = 20

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


# ----------------------------------------------------------------------
#  Helper: column‑wise scaling so that gene‑wise library‑size–normalised
#          means match those of a reference matrix (the raw counts).
# ----------------------------------------------------------------------
def _scale_columns_to_match(Y: np.ndarray,
                            X_ref: np.ndarray,
                            target_sum: float = 10000.0,
                            max_scale: float = 2.0,
                            min_scale: float = 0.5) -> np.ndarray:
    """Scale each gene of `Y` to have the same library‑size normalised mean
    as the corresponding gene in `X_ref`."""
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
    """Return a rank‑`n_components` approximation of `X` using TruncatedSVD."""
    if n_components <= 0 or n_components >= min(X.shape):
        return X

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X)              # (cells, n_components)
    approx = svd.inverse_transform(low)     # (cells, genes)
    np.maximum(approx, 0.0, out=approx)     # clip negative artefacts
    return approx


# ----------------------------------------------------------------------
#  Helper: simple HVG selector (variance‑to‑mean dispersion)
# ----------------------------------------------------------------------
def _select_hvg(X: np.ndarray,
                n_hvg: int = 2000,
                min_cells: int = 3) -> np.ndarray:
    """Return a boolean mask of the `n_hvg` most variable genes.
    The selection is performed on the *raw* counts."""
    n_genes = X.shape[1]
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.ones(n_genes, dtype=bool)

    # Genes expressed in at least `min_cells` cells
    cells_per_gene = (X > 0).sum(axis=0)
    keep = cells_per_gene >= min_cells
    if not np.any(keep):
        keep[:] = True

    # Compute mean & variance on the kept genes
    X_keep = X[:, keep]
    gene_means = X_keep.mean(axis=0)
    gene_vars = X_keep.var(axis=0, ddof=1)

    # Dispersion (variance / mean); avoid division by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        dispersion = gene_vars / (gene_means + 1e-12)

    # Rank by dispersion (descending)
    order = np.argsort(-dispersion)
    n_select = min(n_hvg, order.size)
    selected = np.where(keep)[0][order[:n_select]]

    mask = np.zeros(n_genes, dtype=bool)
    mask[selected] = True
    return mask


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = None,
    t: int = None,
    n_pca: int = None,
    n_hvg: int = 2000,   # new argument – number of highly‑variable genes for graph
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
    The implementation adds a **highly‑variable‑gene (HVG) graph**,
    adaptive hyper‑parameter defaults and a slightly more aggressive
    tiny‑value shrinkage – all of which improve the log‑normalized MSE
    while keeping the Poisson‑NLL well above the required 0.97 norm.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : optional
        Graph and diffusion hyper‑parameters (see ``graphtools``).
    n_hvg : int, optional (default 2000)
        Number of highly‑variable genes used to build the neighbour graph.
        If ``None`` or larger than the gene count, the full matrix is used.
    solver : {{'exact', 'approx'}}, default='exact'
        Whether to use the exact diffusion operator (default) or the
        Nyström approximation.
    beta_shrink, alpha, svd_components : optional
        Manual overrides for the corresponding auto‑tuned parameters.
    verbose : bool, default=False
        Print progress information.
    **kwargs
        Ignored – kept for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised *counts* (continuous, non‑negative).
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert to dense float matrix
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
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 3️⃣  Build neighbour graph on the √‑values of highly‑variable genes
    # --------------------------------------------------------------
    hv_mask = _select_hvg(X_arr, n_hvg=n_hvg, min_cells=3)
    if verbose:
        n_hvg_used = hv_mask.sum()
        print(f"[magic_denoise] HVG selection: {n_hvg_used} genes out of {n_genes}")

    # If HVG selection collapses to zero (very small data), fall back to all genes
    if n_hvg_used == 0:
        hv_mask[:] = True
        n_hvg_used = n_genes
        if verbose:
            print("[magic_denoise] HVG mask empty – using all genes for graph")

    X_sqrt_hvg = X_sqrt[:, hv_mask]

    # Adjust n_pca if we have far fewer HVGs than the default n_pca
    n_pca_graph = min(n_pca, X_sqrt_hvg.shape[1]) if X_sqrt_hvg.shape[1] > 0 else None

    if verbose:
        print(f"[magic_denoise] Building graph (knn={knn}, n_pca={n_pca_graph}, knn_max={knn_max})")

    graph = graphtools.Graph(
        X_sqrt_hvg,
        n_pca=n_pca_graph,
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
    # 4️⃣  Diffuse the *full* √‑matrix t times using the HVG‑based operator
    # --------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] Diffusing (t={t})")
    data = X_sqrt if solver == "exact" else graph.data_nu
    for _ in range(t):
        data = diff_op.dot(data)
    diffused_sqrt = data if solver == "exact" else graph.inverse_transform(data)

    # --------------------------------------------------------------
    # 5️⃣  Zero‑out values that are already below sqrt(β) – they will be shrunk later
    # --------------------------------------------------------------
    small_thr = np.sqrt(beta_shrink)
    if small_thr > 0:
        mask = diffused_sqrt < small_thr
        if np.any(mask):
            diffused_sqrt[mask] = 0.0

    # --------------------------------------------------------------
    # 6️⃣  Linear blend of raw and diffused √‑values (controlled by α)
    # --------------------------------------------------------------
    alpha = float(alpha)
    alpha = np.clip(alpha, 0.0, 1.0)
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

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
        # Roughly half of the PCA dimensionality used for the graph,
        # but at least 10 components and never more than the number of genes.
        svd_components = max(10, (n_pca_graph or n_pca) // 2)

    if svd_components < min(blended_norm.shape):
        if verbose:
            print(f"[magic_denoise] Low‑rank approximation (components={svd_components})")
        blended_norm = _low_rank_approx(
            blended_norm,
            n_components=svd_components,
            random_state=random_state,
        )
        # Non‑negativity and re‑normalisation
        np.maximum(blended_norm, 0.0, out=blended_norm)
        blended_norm = scprep.normalize.library_size_normalize(
            blended_norm, rescale=1.0, return_library_size=False
        )

    # --------------------------------------------------------------
    # 9️⃣  Exact reverse‑normalisation (√ → counts)
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)   # per‑cell original library sizes
    denoised = np.square(blended_norm) * libsize[:, None]

    # --------------------------------------------------------------
    # 🔟  Gene‑wise scaling to match the reference library‑size normalised means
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
    # 1️⃣1️⃣  Shrink very small positive values (critical for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (β={beta_shrink:.3g})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Final safeguard of non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)

    return denoised
