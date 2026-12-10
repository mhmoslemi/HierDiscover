# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark)
# --------------------------------------------------------------
#  • Variable‑gene graph construction (reverse‑normalisation)
#  • Sparsity‑driven adaptive hyper‑parameters
#  • Optional low‑rank Truncated‑SVD regularisation
#  • Gene‑wise scaling with wide clipping bounds
#  • Tiny‑value shrinkage (x²/(x+β)) to satisfy Poisson NLL
# --------------------------------------------------------------

import warnings
from typing import Optional, Tuple

import numpy as np
import scprep
import graphtools
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error


# ----------------------------------------------------------------------
# Helper 1: compress tiny positive entries  x → x²/(x+β)  (β>0)
# ----------------------------------------------------------------------
def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Push tiny positive values toward zero without making them exactly zero."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


# ----------------------------------------------------------------------
# Helper 2: column‑wise scaling so that gene‑wise library‑size normalised
#           means match those of a reference matrix (the raw counts).
# ----------------------------------------------------------------------
def _scale_columns_to_match(
    Y: np.ndarray,
    X_ref: np.ndarray,
    target_sum: float = 10000.0,
    max_scale: float = 5.0,
    min_scale: float = 0.2,
) -> np.ndarray:
    """
    Scale each gene (column) of ``Y`` so that the means after
    library‑size normalisation equal the corresponding means of ``X_ref``.
    Scaling factors are clipped to avoid pathological distortion.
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
# Helper 3: low‑rank (Truncated‑SVD) approximation with non‑negativity
# ----------------------------------------------------------------------
def _low_rank_approx(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Return a rank‑`n_components` approximation of `X` using
    ``sklearn.decomposition.TruncatedSVD``.  Negative artefacts are set to 0.
    """
    if n_components <= 0 or n_components >= min(X.shape):
        return X

    svd = TruncatedSVD(
        n_components=n_components, random_state=random_state, algorithm="randomized"
    )
    low = svd.fit_transform(X)                # (cells, n_components)
    approx = svd.inverse_transform(low)       # (cells, genes)

    np.maximum(approx, 0.0, out=approx)        # enforce non‑negativity
    return approx


# ----------------------------------------------------------------------
# Helper 4: adaptive defaults based on matrix sparsity
# ----------------------------------------------------------------------
def _adaptive_params(
    sparsity: float,
    n_cells: int,
    n_genes: int,
) -> dict:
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

    # number of principal components for the internal Graph PCA
    n_pca = min(80, max(30, n_genes // 5))

    # k‑nearest neighbours – a bit more for large data‑sets
    knn = 15
    if n_cells > 15000:
        knn = 20

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


# ----------------------------------------------------------------------
# Helper 5: select highly‑variable genes (HVGs) for graph construction
# ----------------------------------------------------------------------
def _select_hvgs(
    X: np.ndarray,
    max_hvg: int = 2000,
) -> np.ndarray:
    """
    Return column indices of the most variable genes, measured on a
    sqrt‑VST of the counts.  Genes with zero mean are ignored.
    """
    # sqrt‑transform already stabilises variance
    X_sqrt = np.sqrt(X)

    # ignore genes that are all zeros (mean == 0)
    gene_means = X_sqrt.mean(axis=0)
    nonzero = gene_means > 0
    if np.sum(nonzero) <= max_hvg:
        # fewer genes than the HVG budget – just keep all non‑zero genes
        return np.where(nonzero)[0]

    # dispersion = variance / mean
    gene_vars = X_sqrt.var(axis=0, ddof=1)
    dispersion = gene_vars / (gene_means + 1e-12)

    # take the top‑max_hvg genes by dispersion
    hvg_idx = np.argsort(dispersion[nonzero])[-max_hvg:]
    # map back to original column indices
    all_nonzero = np.where(nonzero)[0]
    return all_nonzero[hvg_idx]


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: Optional[int] = None,
    t: Optional[int] = None,
    n_pca: Optional[int] = None,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    beta_shrink: Optional[float] = None,
    alpha: Optional[float] = None,
    svd_components: Optional[int] = None,
    max_hvg: int = 2000,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion.
    The pipeline follows the “reverse‑normalisation” trick (√‑VST → graph
    → diffusion → √‑reverse) and includes a number of refinements that
    improve log‑space MSE while still satisfying the strict Poisson‑NLL
    constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).  Zeros are interpreted
        as drop‑outs.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : optional
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools``).
    solver : {'exact', 'approx'}, default='exact'
        Whether to use the exact diffusion operator (default) or the
        approximate Nyström data (`graph.data_nu`).  ``exact`` is faster for
        the typical PBMC size.
    beta_shrink : float, optional
        Shrinkage strength for tiny positive values (β > 0).  If omitted a
        sparsity‑driven default is used.
    alpha : float, optional
        Blending weight between raw √‑values and diffused √‑values.
    svd_components : int, optional
        Number of components for the Truncated‑SVD low‑rank step.
    max_hvg : int, default 2000
        Upper bound on the number of highly‑variable genes used for graph
        construction.
    verbose : bool, default=False
        Print progress information.
    **kwargs
        Ignored – accepted for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised *counts* (continuous, non‑negative).  The matrix is still
        in “counts” space; downstream evaluation normalises it again.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert to dense floating‑point matrix (keeps downstream simple)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Sparsity‑driven automatic hyper‑parameter selection
    # --------------------------------------------------------------
    sparsity = float((X_arr == 0).mean())
    if verbose:
        print("[magic_denoise] Sparsity:", sparsity)

    adaptive = _adaptive_params(sparsity, n_cells, n_genes)

    knn = knn if knn is not None else adaptive["knn"]
    t = t if t is not None else adaptive["t"]
    n_pca = n_pca if n_pca is not None else adaptive["n_pca"]
    beta_shrink = beta_shrink if beta_shrink is not None else adaptive["beta_shrink"]
    alpha = alpha if alpha is not None else adaptive["alpha"]
    knn_max = knn_max if knn_max is not None else knn * 3

    # --------------------------------------------------------------
    # 2️⃣  √‑VST (no library‑size normalisation yet)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 3️⃣  Variable‑gene selection for graph construction
    # --------------------------------------------------------------
    if n_genes > max_hvg:
        hvg_idx = _select_hvgs(X_arr, max_hvg=max_hvg)
        if verbose:
            print(f"[magic_denoise] Selected {len(hvg_idx)} HVGs for graph")
        graph_input = X_sqrt[:, hvg_idx]
    else:
        hvg_idx = np.arange(n_genes)          # all genes are used
        graph_input = X_sqrt

    # Adjust n_pca if the HVG matrix is smaller
    n_pca_graph = min(n_pca, graph_input.shape[1])

    # --------------------------------------------------------------
    # 4️⃣  Build neighbour graph on the √‑values of the HVGs
    # --------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] Building KNN graph (knn={knn}, n_pca={n_pca_graph})")
    graph = graphtools.Graph(
        graph_input,
        n_pca=n_pca_graph if graph_input.shape[1] > n_pca_graph else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op            # row‑stochastic diffusion operator (sparse)

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the full √‑matrix (all genes) using the operator
    # --------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] Diffusing (t={t})")
    data = X_sqrt if solver == "exact" else graph.data_nu
    for _ in range(t):
        data = diff_op.dot(data)

    diffused_sqrt = data if solver == "exact" else graph.inverse_transform(data)

    # --------------------------------------------------------------
    # 6️⃣  Optional pruning of extremely small diffused √‑values
    # --------------------------------------------------------------
    small_thr = np.sqrt(beta_shrink) if beta_shrink > 0 else 0.0
    if small_thr > 0:
        mask = diffused_sqrt < small_thr
        if np.any(mask):
            diffused_sqrt[mask] = 0.0

    # --------------------------------------------------------------
    # 7️⃣  Linear blend of raw and diffused √‑values (controlled by α)
    # --------------------------------------------------------------
    alpha = np.clip(float(alpha), 0.0, 1.0)
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # --------------------------------------------------------------
    # 8️⃣  Row‑wise library‑size normalisation of the √‑matrix
    # --------------------------------------------------------------
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )

    # --------------------------------------------------------------
    # 9️⃣  Optional low‑rank (Truncated‑SVD) regularisation
    # --------------------------------------------------------------
    if svd_components is None:
        # Roughly half of the PCA dimensionality, but never less than 10
        svd_components = max(10, n_pca_graph // 2)

    if svd_components < min(blended_norm.shape):
        if verbose:
            print(f"[magic_denoise] Low‑rank reconstruction (components={svd_components})")
        blended_norm = _low_rank_approx(blended_norm,
                                        n_components=svd_components,
                                        random_state=random_state)
        # Re‑normalise rows after low‑rank projection (keeps √‑scale)
        blended_norm = scprep.normalize.library_size_normalize(
            blended_norm, rescale=1.0, return_library_size=False
        )

    # --------------------------------------------------------------
    # 🔟  Exact reverse‑normalisation (√ → counts)
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)
    libsize[libsize == 0] = 1.0               # avoid division‑by‑zero later
    denoised = np.square(blended_norm) * libsize[:, None]

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Gene‑wise scaling to match the reference library‑size normalised means
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Column‑wise scaling to raw library‑size means")
    denoised = _scale_columns_to_match(
        denoised,
        X_arr,
        target_sum=10000.0,
        max_scale=5.0,            # a bit wider than the original 2.0
        min_scale=0.2,
    )

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Shrink very small positive values (critical for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (β={beta_shrink:.4g})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Final safeguard against negative artefacts
    # --------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)

    return denoised
