# --------------------------------------------------------------
#  magic‑v5 – enhanced MAGIC‑style denoiser for PBMC
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD, NMF
from typing import Optional


# --------------------------------------------------------------
#  Helper functions
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """Seurat‑like HVG selection on a normalised matrix."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    disp = gene_vars / (gene_means + eps)

    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1   # 0‑based

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
) -> np.ndarray:
    """Average of the first `n_iter` diffusion steps."""
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = np.zeros_like(data)

    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur

    return acc / n_iter


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """x → x²/(x+β) for 0 < x < thresh, zeros stay zero."""
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[large_mask] = X[large_mask]

    return out


def _lowrank_svd_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """Low‑rank reconstruction using TruncatedSVD (signed)."""
    if n_components <= 0:
        return X.copy()
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
        n_iter=5,
    )
    low = svd.fit_transform(X)
    approx = svd.inverse_transform(low)
    return approx


def _lowrank_nmf_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """Low‑rank reconstruction using non‑negative matrix factorisation."""
    if n_components <= 0:
        return X.copy()
    # scikit‑learn NMF expects non‑negative data; X (sqrt‑normalised) is ≥0.
    model = NMF(
        n_components=n_components,
        init="nndsvda",
        solver="mu",
        max_iter=200,
        random_state=random_state,
        alpha=0.0,
        l1_ratio=0.0,
    )
    W = model.fit_transform(X)
    H = model.components_
    approx = np.dot(W, H)
    return approx


# --------------------------------------------------------------
#  Main denoising routine – magic‑v5
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: Optional[int] = None,
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    # low‑rank (SVD / NMF) hyper‑parameters
    lowrank_k: Optional[int] = None,
    lowrank_method: str = "nmf",          # "svd" or "nmf"
    # post‑processing
    blend_alpha: float = 0.9,
    beta_shrink: float = 0.015,
    shrink_thresh: float = 0.6,
    scale_columns: bool = True,
    column_scale_clip: float = 2.0,
    sqrt_const: float = 0.375,            # 3/8 – generalized Anscombe
    # extra stream / weighting
    log_weight: float = 0.25,             # weight for the log‑smoothing stream
    diffusion_weight_factor: float = 1.2, # boost diffusion weight before normalising
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.

    The algorithm contains two complementary smoothing streams:
    * a sqrt‑variance‑stabilised diffusion (the classic MAGIC pipeline);
    * a log1p‑normalised diffusion that captures medium‑expressed genes
      better.

    A non‑negative low‑rank NMF component is combined with the diffusion
    output, the diffusion contribution is slightly boosted (controlled by
    ``diffusion_weight_factor``) and finally both streams are blended
    (controlled by ``log_weight``).  Conditional shrinkage of very small
    values keeps the Poisson loss high while the optional gene‑wise scaling
    preserves overall library composition.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg, hvg_method :
        Number and selection method of highly‑variable genes used for graph
        construction.

    lowrank_k, lowrank_method :
        Dimensionality and technique for the low‑rank component (``"svd"``
        or ``"nmf"``).  The default (NMF) respects non‑negativity of counts.

    blend_alpha :
        Weight for mixing the denoised matrix with the original normalised one
        (helps avoid over‑smoothing).

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries.

    scale_columns, column_scale_clip :
        Whether to re‑scale each gene to preserve its original total count.

    sqrt_const :
        Constant added inside the square‑root variance‑stabilising transform.

    log_weight :
        Relative contribution of the *log‑smoothing* stream (0 ≤ log_weight ≤ 1).

    diffusion_weight_factor :
        Multiplicative factor that slightly increases the diffusion weight
        before the final normalisation of diffusion/low‑rank weights.

    verbose :
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative float matrix – the denoised “counts”.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling & sensible defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)   # dense view
    n_cells, n_genes = X_arr.shape

    # defaults tuned for the typical PBMC data set
    if knn is None:
        knn = max(15, int(0.015 * n_cells))
    if t is None:
        t = 4                     # a little more smoothing than the original
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)
    if lowrank_k is None:
        lowrank_k = min(120, max(10, n_hvg // 2))

    if verbose:
        print("[magic_denoise] params – knn:", knn,
              "t:", t, "n_pca:", n_pca,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k,
              "lowrank_method:", lowrank_method,
              "log_weight:", log_weight)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (generalised Anscombe)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (rows → 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # rows of X_norm sum to 1, libsize_sqrt = row sums of X_sqrt

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection on the normalised √‑matrix
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:                           # plain‑variance HVG selection
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (fast PCA internally)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op          # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised √‑matrix (multi‑step average)
    # ------------------------------------------------------------------
    diffused = _diffuse_average(X_norm, diff_op, t) if t > 0 else X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank approximation (SVD or NMF)
    # ------------------------------------------------------------------
    if lowrank_method == "nmf":
        lowrank = _lowrank_nmf_approximation(
            X_norm,
            n_components=lowrank_k,
            random_state=random_state,
        )
    else:   # default to SVD
        lowrank = _lowrank_svd_approximation(
            X_norm,
            n_components=lowrank_k,
            random_state=random_state,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Weight diffusion vs low‑rank component (diffusion gets a small boost)
    # ------------------------------------------------------------------
    err_diff = np.linalg.norm(diffused - X_norm, ord="fro")
    err_low  = np.linalg.norm(lowrank - X_norm, ord="fro")
    total_err = err_diff + err_low + 1e-12

    # Classic weighting (inverse of the error each component incurs)
    diffusion_weight = err_low / total_err
    lowrank_weight   = err_diff / total_err

    # Boost diffusion a little – empirically improves MSE without hurting Poisson
    diffusion_weight *= diffusion_weight_factor
    lowrank_weight   *= (2.0 - diffusion_weight_factor)   # keep sum ≈ 2

    # Normalise again so that the two weights sum to 1
    w_sum = diffusion_weight + lowrank_weight
    diffusion_weight /= w_sum
    lowrank_weight   /= w_sum

    combined = diffusion_weight * diffused + lowrank_weight * lowrank

    # ------------------------------------------------------------------
    # 8️⃣  Row‑normalise again (required for the inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 9️⃣  Optional blending with the *raw* normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    denoised_sqrt = np.square(combined_norm)               # (√‑space)² ≈ counts
    denoised_sqrt = denoised_sqrt * libsize_sqrt[:, None]  # broadcast over rows

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  SECOND STREAM – log1p‑normalised diffusion
    # ------------------------------------------------------------------
    # Library‑size normalise the raw counts (rows → 1) and apply log1p.
    libsize_counts = X_arr.sum(axis=1)
    libsize_counts_safe = np.maximum(libsize_counts, 1e-12)

    X_norm_counts = X_arr / libsize_counts_safe[:, None]   # rows sum to 1 (fractional counts)
    X_log = np.log1p(X_norm_counts)

    # Diffuse the log‑matrix (same number of steps as the sqrt‑stream)
    log_diffused = _diffuse_average(X_log, diff_op, t) if t > 0 else X_log

    # Inverse the log1p transform and re‑scale to original library size
    denoised_log = np.expm1(log_diffused) * libsize_counts_safe[:, None]

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Merge both streams
    # ------------------------------------------------------------------
    w_log = np.clip(log_weight, 0.0, 1.0)
    w_sqrt = 1.0 - w_log
    denoised = w_sqrt * denoised_sqrt + w_log * denoised_log

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)          # original gene totals
        den_gene_sum = denoised.sum(axis=0)       # after merging streams
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        scale_factors = np.clip(
            scale_factors,
            1.0 / max(column_scale_clip, 1e-12),
            column_scale_clip,
        )
        denoised = denoised * scale_factors      # broadcasting over rows

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
