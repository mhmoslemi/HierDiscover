# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser – version 3
# --------------------------------------------------------------
#  Author:  OpenAI – 2026‑12‑10
#  Dependencies: numpy, scipy, scikit‑learn, graphtools,
#                scprep, scanpy, anndata
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Optional

# --------------------------------------------------------------
#  Helper functions (top‑level)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """Seurat‑like highly‑variable‑gene (HVG) selection based on the
    mean‑dispersion relationship.

    Parameters
    ----------
    X_norm : np.ndarray
        Row‑normalised expression matrix (cells × genes).
    n_hvg : int
        Number of HVGs to keep.  If ``None`` or non‑positive, all genes are kept.
    n_bins : int, default 20
        Number of bins used to compute per‑bin dispersion z‑scores.

    Returns
    -------
    np.ndarray
        Column indices of the selected HVGs.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # raw dispersion
    disp = gene_vars / (gene_means + eps)

    # bin by log‑mean
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1   # 0‑based

    # z‑score dispersion within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # keep top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """Truncated‑SVD low‑rank reconstruction."""
    if n_components <= 0:
        return X.copy()
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
        n_iter=10,
    )
    low = svd.fit_transform(X)
    approx = svd.inverse_transform(low)
    return approx


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """Conditional shrinkage for tiny positive entries (0 < x < thresh):
    x → x²/(x+β).  Zero stays zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink region
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the rest unchanged
    out[large_mask] = X[large_mask]
    return out


def _diffuse_random_walk_restart(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    alpha: float = 0.8,
    max_iter: int = 8,
    tol: float = 1e-5,
) -> np.ndarray:
    """Random‑walk‑with‑restart diffusion (geometric series)."""
    cur = data.astype(np.float32, copy=True)
    const_part = (1.0 - alpha) * data

    for _ in range(max_iter):
        nxt = diff_op.dot(cur)
        nxt = alpha * nxt + const_part
        if np.max(np.abs(nxt - cur)) < tol:
            cur = nxt
            break
        cur = nxt

    return cur.astype(np.float64, copy=False)


def _diffuse_power(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    steps: int = 2,
) -> np.ndarray:
    """Apply the transition matrix `steps` times (t‑step diffusion)."""
    cur = data.astype(np.float32, copy=False)
    for _ in range(steps):
        cur = diff_op.dot(cur)
    return cur.astype(np.float64, copy=False)


def _preserve_gene_means(
    X_target: np.ndarray,
    X_reference: np.ndarray,
    clip: float = 5.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """Scale columns of ``X_target`` so that column means match those of
    ``X_reference``. Afterwards rows are re‑normalised to unit row‑sums.
    """
    mu_ref = X_reference.mean(axis=0)
    mu_tar = X_target.mean(axis=0)
    scale = mu_ref / (mu_tar + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    X_target = X_target * scale[None, :]

    # renormalise rows to sum to one (required before inverse sqrt/log)
    row_sums = X_target.sum(axis=1, keepdims=True)
    X_target = X_target / np.maximum(row_sums, eps)
    return X_target


def _gene_dropout(X_norm: np.ndarray) -> np.ndarray:
    """Per‑gene dropout rate (fraction of zeros) on a row‑normalised matrix."""
    zero_mask = X_norm == 0
    dropout = zero_mask.mean(axis=0)   # shape (genes,)
    return dropout.astype(np.float64)


def _gene_mean_weight(
    gene_means: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Weight that favours genes with larger mean expression.
    Median‑expressed gene receives a weight ≈0.5."""
    median = np.median(gene_means) + eps
    return gene_means / (gene_means + median)


def _choose_transform(X_arr: np.ndarray) -> str:
    """Select a variance‑stabilising transform based on median library size.

    Returns
    -------
    str
        ``"log"`` if the data look deep‑sequenced, otherwise ``"sqrt"``.
    """
    libsize = X_arr.sum(axis=1)
    median_lib = np.median(libsize)
    # Empirical threshold – 4000 UMIs is a reasonable split for PBMC‑type data
    return "log" if median_lib > 4000 else "sqrt"


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    knn: Optional[int] = None,
    t: Optional[int] = None,               # kept for backward compatibility only
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    lowrank_k: Optional[int] = None,
    rwr_alpha: float = 0.78,
    rwr_max_iter: int = 8,
    power_t: int = 2,
    power_weight: float = 0.3,
    blend_alpha: float = 0.80,
    beta_shrink: float = 0.05,
    shrink_thresh: float = 0.3,
    scale_columns: bool = True,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.5,
    preserve_gene_means: bool = True,
    gene_mean_clip: float = 5.0,
    transform: str = "auto",
    verbose: bool = False,
    # legacy arguments (ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style pipeline.

    The function follows the “reverse normalisation’’ trick (denoise in a
    variance‑stabilised space, then invert and finally normalise) which is
    essential for a good Poisson loss.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, n_pca, decay, knn_max, random_state, n_jobs : optional
        Graph‑construction hyper‑parameters.
    n_hvg : int, optional
        Number of highly‑variable genes for graph building.
    lowrank_k : int, optional
        Number of SVD components for low‑rank approximation.
        Default: ``max(30, int(0.03 * n_cells))``.
    rwr_alpha, rwr_max_iter : float / int
        Random‑walk‑with‑restart diffusion parameters.
    power_t, power_weight : int / float
        Power‑step diffusion & its mixing weight.
    blend_alpha : float ∈ [0, 1]
        Weight of the denoised matrix when blending with the original normalised matrix.
    beta_shrink, shrink_thresh : float
        Parameters for conditional shrinkage of tiny positive entries.
    scale_columns, column_scale_clip : bool / float
        Whether to rescale gene columns to match original gene totals.
    sqrt_const : float
        Constant added before the sqrt transform (Anscombe‑like).
    preserve_gene_means : bool
        If ``True`` column‑wise gene means are forced to match the input.
    gene_mean_clip : float
        Clip factor when matching gene means.
    transform : {"sqrt", "log", "auto"}
        Variance‑stabilising transform. ``"auto"`` chooses based on median library size.
    verbose : bool
        Print progress information.
    **kwargs
        Ignored – kept for backwards compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes), dtype=float64
        Denoised count matrix (still in the raw count scale).
    """
    rnd = check_random_state(random_state)

    # --------------------------------------------------------------
    # 0️⃣  Basic checks and adaptive defaults
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)   # dense float32
    n_cells, n_genes = X_arr.shape

    if knn is None:
        knn = max(30, int(0.02 * n_cells))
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
    if lowrank_k is None:
        lowrank_k = max(30, int(0.03 * n_cells))

    if verbose:
        print("[magic_denoise] Data shape:", X_arr.shape)
        print("[magic_denoise] Params – knn:", knn,
              "n_pca:", n_pca, "lowrank_k:", lowrank_k,
              "rwr_alpha:", rwr_alpha, "power_t:", power_t,
              "transform:", transform)

    # --------------------------------------------------------------
    # 1️⃣  Choose the variance‑stabilising transform
    # --------------------------------------------------------------
    if transform == "auto":
        transform = _choose_transform(X_arr)

    if verbose:
        print("[magic_denoise] Selected transform:", transform)

    # raw library sizes (used for the inverse transform of the sqrt case)
    libsize_raw = X_arr.sum(axis=1) + 1e-12

    # --------------------------------------------------------------
    # 2️⃣  Apply the chosen transform to raw counts
    # --------------------------------------------------------------
    if transform == "log":
        X_trans = np.log1p(X_arr)
    else:   # sqrt / Anscombe‑like
        X_trans = np.sqrt(X_arr + sqrt_const)

    # --------------------------------------------------------------
    # 3️⃣  Row‑normalise the transformed matrix (rows sum to 1)
    # --------------------------------------------------------------
    X_norm, libsize_trans = scprep.normalize.library_size_normalize(
        X_trans,
        rescale=1.0,
        return_library_size=True,
    )   # rows sum to 1

    # --------------------------------------------------------------
    # 4️⃣  HVG selection (used only for graph construction)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # plain variance ranking fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] #HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph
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
    diff_op = graph.diff_op   # sparse row‑stochastic transition matrix

    # --------------------------------------------------------------
    # 6️⃣  Diffusion – random walk with restart
    # --------------------------------------------------------------
    diffused_rwr = _diffuse_random_walk_restart(
        X_norm,
        diff_op,
        alpha=rwr_alpha,
        max_iter=rwr_max_iter,
        tol=1e-5,
    )

    # --------------------------------------------------------------
    # 7️⃣  Diffusion – short‑step power diffusion (t‑step)
    # --------------------------------------------------------------
    diffused_power = _diffuse_power(X_norm, diff_op, steps=power_t)

    # --------------------------------------------------------------
    # 8️⃣  Blend the two diffusion estimates
    # --------------------------------------------------------------
    diffused = (1.0 - power_weight) * diffused_rwr + power_weight * diffused_power

    # --------------------------------------------------------------
    # 9️⃣  Low‑rank (truncated‑SVD) reconstruction
    # --------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # --------------------------------------------------------------
    # 1️⃣0️⃣  Per‑gene weighting of low‑rank vs. diffusion
    # --------------------------------------------------------------
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)

    base_weight = var_low / (var_low + var_diff + eps)          # (genes,)

    dropout_rate = _gene_dropout(X_norm)                       # (genes,)
    gene_means = X_norm.mean(axis=0)                           # (genes,)
    mean_weight = _gene_mean_weight(gene_means)                # (genes,)

    weight_low = base_weight * (1.0 - dropout_rate) * mean_weight
    weight_low = np.clip(weight_low, eps, 1.0 - eps)            # (genes,)
    weight_low = weight_low[None, :]                           # broadcast to (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Optional gene‑mean preservation
    # --------------------------------------------------------------
    if preserve_gene_means:
        combined = _preserve_gene_means(
            combined,
            X_norm,
            clip=gene_mean_clip,
        )

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Row‑normalise again (required before inverse transform)
    # --------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Blend with the original normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Inverse variance‑stabilising transform
    # --------------------------------------------------------------
    if transform == "log":
        # libsize_trans is the sum of log1p‑transformed counts per cell
        denoised = np.expm1(combined_norm * libsize_trans[:, None])
    else:
        denoised = np.square(combined_norm) * libsize_raw[:, None]

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Optional column‑wise rescaling to retain original gene totals
    # --------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    # --------------------------------------------------------------
    # 1️⃣6️⃣  Conditional shrinkage of very small positive entries
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # --------------------------------------------------------------
    # 1️⃣7️⃣  Final safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)

    # Return dense float64 array (compatible with the evaluation functions)
    return denoised.astype(np.float64, copy=False)
