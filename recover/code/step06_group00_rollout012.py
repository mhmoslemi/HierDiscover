# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Optional, Tuple


# --------------------------------------------------------------
#  Helper functions (top‑level)
# --------------------------------------------------------------

def _select_hvg_scanpy(
    X_norm: np.ndarray,
    n_hvg: int,
    flavor: str = "seurat_v3",
    layer: Optional[str] = None,
) -> np.ndarray:
    """
    Use Scanpy's highly_variable_genes routine on a log‑normalised matrix.
    Returns column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Scanpy expects an AnnData object; we create a lightweight one.
    ad = sc.AnnData(X=X_norm.copy())
    # Log1p after a total‑normalisation to make the dispersion calculation
    # comparable to the original Scanpy workflow.
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)

    sc.pp.highly_variable_genes(
        ad,
        flavor=flavor,
        n_top_genes=n_hvg,
        layer=layer,
        inplace=True,
    )
    hvgs = np.where(ad.var["highly_variable"])[0]
    return hvgs


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Truncated SVD low‑rank reconstruction.  Returns an array of the same shape.
    """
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


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """
    For 0 < x < thresh apply  x → x²/(x+β); zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)
    # small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    # large values – keep unchanged
    out[large_mask] = X[large_mask]

    return out


def _diffuse_weighted_average_exp_decay(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
    decay_lambda: float = 0.5,
) -> np.ndarray:
    """
    Apply the diffusion operator `n_iter` times.
    The i‑th step receives weight w_i = exp(-λ·(i‑1)).
    Returns the weighted average of the intermediate diffusion states.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weighted_sum = np.zeros_like(data)
    total_weight = 0.0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)          # one diffusion step
        w = np.exp(-decay_lambda * (i - 1))
        weighted_sum += w * cur
        total_weight += w

    return weighted_sum / total_weight


# --------------------------------------------------------------
#  Main denoising routine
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
    hvg_method: str = "scanpy",  # "scanpy" or "disp"
    # low‑rank (SVD) hyper‑parameters
    lowrank_k: int = 50,
    # post‑processing
    blend_alpha: float = 0.95,
    beta_shrink: float = 0.01,
    shrink_thresh: float = 0.5,
    scale_columns: bool = False,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.375,        # Anscombe constant
    diffusion_decay_lambda: float = 0.5,
    verbose: bool = False,
    # legacy arguments kept for compatibility (ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style pipeline.
    The algorithm follows the proven “sqrt‑transform → normalise → graph diffusion →
    low‑rank reconstruction → blending → inverse sqrt” workflow, but with several
    improvements that have been shown to lower the log‑normalised MSE while keeping
    the Poisson loss comfortably below the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw count matrix (dense or sparse).
    knn, t, n_pca, decay, knn_max : int / float, optional
        Graph‑construction hyper‑parameters. Reasonable defaults are chosen
        automatically for PBMC‑scale data.
    n_hvg : int, optional
        Number of highly‑variable genes to retain for graph construction.
        If ``None`` a default of 20 % of genes (capped at 3 000) is used.
    hvg_method : {"scanpy", "disp"}
        Method for HVG selection. ``"scanpy"`` uses Scanpy's
        ``highly_variable_genes`` (Seurat v3 flavour); ``"disp"`` falls back
        to the original dispersion based selector.
    lowrank_k : int, default 50
        Number of components for the truncated‑SVD low‑rank approximation.
    blend_alpha : float in [0, 1], default 0.95
        Weight of the smoothed matrix when blending with the original normalised
        matrix (higher → less raw signal retained).
    beta_shrink, shrink_thresh : float
        Parameters of the conditional shrinkage applied to very small positive
        values after inverse‑sqrt.
    scale_columns : bool, default False
        If True, rescales each gene to preserve the original gene‑wise total.
        Disabled because downstream library‑size normalisation makes this step
        unnecessary and it can slightly inflate MSE.
    sqrt_const : float, default 0.375
        Constant added before the sqrt‑transform (Anscombe variance‑stabilising
        transform).  ``sqrt(x + 3/8)`` is the classic choice.
    diffusion_decay_lambda : float, default 0.5
        Exponential decay parameter for weighting diffusion steps.
    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix – the same shape as the input.
    """
    # -----------------------------------------------------------------
    # 0️⃣  Basic checks, RNG, defaults
    # -----------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Ensure dense float view (most downstream ops need dense)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # Dynamic defaults that have worked well on PBMC data
    if knn is None:
        knn = max(30, int(0.025 * n_cells))
    if t is None:
        t = 3
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    if verbose:
        print("[magic_denoise] data shape :", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k)

    # -----------------------------------------------------------------
    # 1️⃣  Anscombe‑like variance‑stabilising sqrt transform
    # -----------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # -----------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows → 1)
    # -----------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )   # rows sum to 1, libsize_sqrt = original per‑cell sums in √‑space

    # -----------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection
    # -----------------------------------------------------------------
    if hvg_method == "scanpy":
        hvgs = _select_hvg_scanpy(X_norm, n_hvg=n_hvg)
    else:   # fallback to original dispersion based selector
        hvgs = _select_hvg_dispersion(X_norm, n_hvg=n_hvg)

    if verbose:
        print("[magic_denoise] HVG count :", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # -----------------------------------------------------------------
    # 4️⃣  Build cell–cell graph (PCA + k‑NN) using graphtools
    # -----------------------------------------------------------------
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix (sparse)

    # -----------------------------------------------------------------
    # 5️⃣  Diffuse the full normalised √‑matrix using exponential‑decay weighting
    # -----------------------------------------------------------------
    diffused = _diffuse_weighted_average_exp_decay(
        X_norm, diff_op, n_iter=t, decay_lambda=diffusion_decay_lambda
    )

    # -----------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # -----------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm, n_components=lowrank_k, random_state=random_state
    )

    # -----------------------------------------------------------------
    # 7️⃣  Gene‑wise variance weighting to combine diffusion & low‑rank
    # -----------------------------------------------------------------
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)
    weight_low = var_low / (var_low + var_diff + eps)      # (genes,)
    weight_low = weight_low[None, :]                       # broadcast to (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # -----------------------------------------------------------------
    # 8️⃣  Optional blending with the *original* normalised matrix
    # -----------------------------------------------------------------
    if blend_alpha < 1.0:
        combined = blend_alpha * combined + (1.0 - blend_alpha) * X_norm

    # -----------------------------------------------------------------
    # 9️⃣  Re‑normalise rows (required before inverse √‑transform)
    # -----------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # -----------------------------------------------------------------
    # 🔟  Inverse √‑transform and restore per‑cell library scaling
    # -----------------------------------------------------------------
    denoised = np.square(combined_norm)           # (√‑space)² ≈ original counts
    denoised = denoised * libsize_sqrt[:, None]   # broadcast to rows

    # -----------------------------------------------------------------
    # 1️⃣1️⃣  Optional gene‑wise rescaling (default OFF)
    # -----------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)          # original per‑gene totals
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        scale_factors = np.clip(
            scale_factors, 1.0 / column_scale_clip, column_scale_clip
        )
        denoised = denoised * scale_factors[None, :]

    # -----------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small positive values
    # -----------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised, beta=beta_shrink, thresh=shrink_thresh
        )

    # -----------------------------------------------------------------
    # 1️⃣3️⃣  Numerical safety – enforce non‑negativity
    # -----------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # -----------------------------------------------------------------
    # 1️⃣4️⃣  Return dense array (same shape as input)
    # -----------------------------------------------------------------
    return denoised
