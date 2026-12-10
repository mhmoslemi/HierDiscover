# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser for scRNA‑seq
# --------------------------------------------------------------
# Imports – only the libraries allowed in the competition
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Optional, Any

# --------------------------------------------------------------
#  Helper functions (all top‑level)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene (HVG) selector based on mean‑dispersion.
    Returns column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        # nothing to select – keep everything
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # raw dispersion
    disp = gene_vars / (gene_means + eps)

    # bin by log‑mean
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1   # 0‑based index

    # z‑score the dispersion within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # keep the top n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Truncated SVD low‑rank reconstruction.
    Uses a slightly larger number of power iterations (n_iter=10) for
    a more accurate approximation compared with the original implementation.
    """
    if n_components <= 0:
        return X.copy()
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
        n_iter=10,                 # more iterations → better quality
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
    For 0 < x < thresh apply x → x²/(x+β); zeros stay zero.
    This soft‑shrinkage reduces the contribution of tiny positive values,
    which is beneficial for the Poisson loss.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[large_mask] = X[large_mask]

    return out


def _diffuse_weighted_average(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
    weighting: str = "power",
    power: float = 2.0,
    decay: float = 0.5,
) -> np.ndarray:
    """
    Perform diffusion `n_iter` steps and return a weighted average of the
    intermediate states.
    
    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Matrix on which to diffuse (usually the library‑size‑normalised matrix).
    diff_op : sp.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix obtained from ``graphtools.Graph``.
    n_iter : int
        Number of diffusion steps.
    weighting : {'power', 'decay', 'uniform'}
        How to weight the intermediate states. ``power`` gives later steps
        increasingly larger weight (iⁿ); ``decay`` gives exponentially
        decreasing weight; ``uniform`` simply averages.
    power : float
        Exponent used when ``weighting='power'``.
    decay : float
        Decay factor used when ``weighting='decay'``.
    
    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Weighted diffusion result.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weighted_sum = np.zeros_like(data)
    total_weight = 0.0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)    # single diffusion step
        if weighting == "power":
            w = float(i ** power)
        elif weighting == "decay":
            w = float(decay ** (n_iter - i))
        else:                     # uniform
            w = 1.0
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
    diffusion_weighting: str = "power",   # {'power','decay','uniform'}
    power: float = 2.0,                   # used only with weighting='power'
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    # low‑rank (SVD) hyper‑parameters
    lowrank_k: Optional[int] = None,
    # post‑processing
    blend_alpha: float = 0.9,
    beta_shrink: float = 0.02,
    shrink_thresh: float = 0.5,
    scale_columns: bool = True,
    column_scale_clip: float = 10.0,
    sqrt_const: float = 0.5,
    verbose: bool = False,
    # catch‑all for forward compatibility
    **kwargs: Any,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style pipeline.
    The steps are:

    1.  Square‑root variance‑stabilising transform (adds ``sqrt_const``).
    2.  Row‑wise library‑size normalisation in sqrt‑space.
    3.  HVG selection (default – dispersion based).
    4.  Cell‑cell graph via ``graphtools.Graph`` (PCA → k‑NN → adaptive diffusion).
    5.  Weighted diffusion (parameterised by ``t`` and ``diffusion_weighting``).
    6.  Low‑rank reconstruction (truncated SVD).
    7.  Gene‑wise variance weighting to combine diffusion & low‑rank.
    8.  Row re‑normalisation and optional blending with the original matrix.
    9.  Inverse sqrt‑transform (subtracting the added constant).
    10. Optional column‑wise scaling to preserve original gene totals.
    11. Conditional shrinkage of tiny positive values.
    12. Non‑negativity enforcement.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max : int / float, optional
        Graph‑construction hyper‑parameters. Reasonable defaults are chosen
        for a typical PBMC data set.
    diffusion_weighting : {{'power','decay','uniform'}}, default 'power'
        Weighting scheme for the diffusion steps.
    power : float, default 2.0
        Exponent used when ``diffusion_weighting='power'``.
    n_hvg : int, optional
        Number of highly‑variable genes to keep (default ~20 % of genes,
        capped at 3000).
    lowrank_k : int, optional
        Number of SVD components (default 80 % of n_hvg, capped at 100).
    blend_alpha : float ∈ [0,1], default 0.9
        Proportion of the diffusion / low‑rank result retained; the rest is
        the original normalised matrix.
    beta_shrink, shrink_thresh : float, optional
        Parameters for the conditional shrinkage of very small positive values.
    scale_columns : bool, default True
        If true, rescale each gene to match its original total count (with
        optional clipping).
    column_scale_clip : float, default 10.0
        Upper / lower bound for the gene‑wise scaling factors.
    sqrt_const : float, default 0.5
        Constant added before the square‑root transform (Anscombe‑like).
    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix – same shape as input.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic preparation, RNG, and defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense NumPy array (float64) – scprep handles sparse inputs gracefully
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    eps = 1e-12

    # Heuristic defaults that have worked well on PBMCs
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    if t is None:
        t = 2                                 # a modest diffusion depth
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)
    if lowrank_k is None:
        lowrank_k = min(100, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k)

    # --------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows → 1)
    # --------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)                 # original per‑cell sqrt‑library size
    # protect against empty cells
    libsize_safe = np.where(libsize_sqrt == 0, 1.0, libsize_sqrt)
    X_norm = X_sqrt / libsize_safe[:, None]           # rows now sum to 1

    # --------------------------------------------------------------
    # 3️⃣  HVG selection (optional)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]                         # reduced feature matrix for graph construction

    # --------------------------------------------------------------
    # 4️⃣  Build cell–cell graph (fast PCA internally)
    # --------------------------------------------------------------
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix (CSR)

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised √‑matrix (weighted averaging)
    # --------------------------------------------------------------
    diffused = _diffuse_weighted_average(
        X_norm,
        diff_op,
        n_iter=t,
        weighting=diffusion_weighting,
        power=power,
        decay=decay,
    )

    # --------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # --------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # --------------------------------------------------------------
    # 7️⃣  Gene‑wise variance weighting when mixing diffusion & low‑rank
    # --------------------------------------------------------------
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)
    weight_low = var_low / (var_low + var_diff + eps)   # (genes,)
    weight_low = weight_low[None, :]                    # broadcast to (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # --------------------------------------------------------------
    # 8️⃣  Re‑normalise rows (required before blending)
    # --------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    row_sums_safe = np.where(row_sums == 0, 1.0, row_sums)
    combined_norm = combined / row_sums_safe

    # --------------------------------------------------------------
    # 9️⃣  Optional blending with the original normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 🔟  Inverse √‑transform and restoration of per‑cell library size
    # --------------------------------------------------------------
    # Undo the row‑normalisation performed in step 2  (multiply back by the
    # original √‑library size) and then square.  Finally subtract the added
    # constant to obtain an estimate of the raw counts.
    combined_abs_sqrt = combined_norm * libsize_sqrt[:, None]
    denoised = np.square(combined_abs_sqrt) - sqrt_const
    # Small numerical artefacts may lead to tiny negatives; clamp to zero.
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # --------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)                 # original per‑gene totals
        den_gene_sum = denoised.sum(axis=0)
        # Avoid division by zero for genes that happen to be completely zero after denoising
        den_gene_sum_safe = np.where(den_gene_sum == 0, eps, den_gene_sum)
        scale_factors = raw_gene_sum / den_gene_sum_safe
        # Clip extreme scalings – we never want a single gene to dominate the whole matrix
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Numerical safety – enforce non‑negativity once more
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape", denoised.shape)

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Return dense array (same shape as input)
    # --------------------------------------------------------------
    return denoised
