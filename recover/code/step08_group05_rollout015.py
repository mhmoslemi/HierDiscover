# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (for PBMC benchmark)
# --------------------------------------------------------------
#  Author:  OpenAI – 2024‑12‑10 (enhanced for lower MSE)
#  Requirements: numpy, scipy, scprep, graphtools, scanpy,
#                scikit‑learn, anndata, sklearn
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import scprep.normalize
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Optional


# --------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on
    mean‑dispersion ranking.
    Parameters
    ----------
    X_norm : np.ndarray
        Row‑normalised data (cells × genes), typically already in
        variance‑stabilised space.
    n_hvg : int
        Number of genes to keep. If ``None`` or out of range all genes are
        returned.
    n_bins : int, optional
        Number of bins for the mean‑dispersion curve.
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

    # raw dispersion (variance / mean)
    disp = gene_vars / (gene_means + eps)

    # bin by log‑mean
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

    # Z‑score dispersion within each bin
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
    Truncated‑SVD low‑rank reconstruction.
    Parameters
    ----------
    X : np.ndarray
        Input matrix (cells × genes) – expected to be dense ``float32``.
    n_components : int
        Number of singular vectors to retain.
    random_state : int or RandomState, optional
        Reproducibility for the randomised SVD.
    Returns
    -------
    np.ndarray
        Approximation of ``X`` with the given rank.
    """
    if n_components <= 0:
        return X.copy()
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
        n_iter=10,                 # more power iterations → better reconstruction
    )
    low = svd.fit_transform(X)
    approx = svd.inverse_transform(low)
    return approx.astype(np.float32, copy=False)


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 0.2,
) -> np.ndarray:
    """
    Conditional shrinkage for very small positive entries:
        x → x² / (x + β)   for 0 < x < thresh
    Zeros remain zero.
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


def _diffuse_k_steps(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    steps: int = 3,
) -> np.ndarray:
    """
    Classic k‑step diffusion (matrix‑multiplication by the transition matrix
    ``diff_op`` ``steps`` times).  ``data`` is assumed to be dense ``float32``.
    """
    cur = data
    for _ in range(steps):
        cur = diff_op.dot(cur)                # sparse·dense → dense
    return cur.astype(np.float32, copy=False)


def _diffuse_random_walk_restart(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    alpha: float = 0.8,
    max_iter: int = 8,
    tol: float = 1e-5,
) -> np.ndarray:
    """
    Random‑walk‑with‑restart diffusion (geometric series):
        Y ← (1‑α)·X + α·P·Y   until convergence.
    Compatible with the original MAGIC implementation.
    """
    cur = data.astype(np.float32, copy=True)
    const_part = (1.0 - alpha) * data

    for _ in range(max_iter):
        nxt = diff_op.dot(cur)
        nxt = alpha * nxt + const_part
        if np.max(np.abs(nxt - cur)) < tol:
            cur = nxt
            break
        cur = nxt

    return cur.astype(np.float32, copy=False)


def _gene_dropout(X_norm: np.ndarray) -> np.ndarray:
    """
    Per‑gene dropout rate (fraction of zero entries) on a row‑normalised matrix.
    """
    zero_mask = X_norm == 0
    dropout = zero_mask.mean(axis=0)  # shape (genes,)
    return dropout.astype(np.float64)


def _preserve_gene_means(
    X_target: np.ndarray,
    X_reference: np.ndarray,
    clip: float = 5.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Scale columns of ``X_target`` so that column means match those of
    ``X_reference``.  Afterwards rows are re‑normalised to sum to one.
    """
    mu_ref = X_reference.mean(axis=0)
    mu_tar = X_target.mean(axis=0)
    scale = mu_ref / (mu_tar + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    X_target = X_target * scale[None, :]

    # re‑normalise rows (required before inverse sqrt)
    row_sums = X_target.sum(axis=1, keepdims=True)
    X_target = X_target / np.maximum(row_sums, eps)
    return X_target


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # Graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # Choice of diffusion operator
    use_rwr: bool = False,          # if False → classic k‑step diffusion
    rwr_alpha: float = 0.8,
    rwr_max_iter: int = 8,
    diffusion_t: int = 3,           # number of steps for classic diffusion
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    # Low‑rank (SVD) hyper‑parameters
    lowrank_k: int = 100,
    # Post‑processing
    blend_alpha: float = 0.95,
    beta_shrink: float = 0.02,
    shrink_thresh: float = 0.2,
    scale_columns: bool = True,
    column_scale_clip: float = 10.0,
    sqrt_const: float = 0.5,
    preserve_gene_means: bool = False,
    gene_mean_clip: float = 5.0,
    verbose: bool = False,
    # Legacy / unused arguments (kept for compatibility)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline.

    The algorithm follows the “reversed normalisation” recipe that is
    essential for a good Poisson loss:
        1️⃣  √‑transform (Anscombe‑like)  
        2️⃣  Library‑size normalisation in √‑space (rows → 1)  
        3️⃣  Graph construction on HVGs (PCA → k‑NN)  
        4️⃣  Diffusion (either classic k‑step or RWR)  
        5️⃣  Low‑rank (truncated‑SVD) approximation  
        6️⃣  Gene‑wise weighting of the two reconstructions (variance,
            dropout, mean)  
        7️⃣  Optional gene‑mean preservation & column scaling  
        8️⃣  Row‑normalisation, optional blending with the raw matrix  
        9️⃣  Inverse √‑transform and rescaling with the original library
            size  
        🔟  Small‑value shrinkage and non‑negativity enforcement

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw count matrix (dense or sparse).
    knn, n_pca, decay, knn_max : int / float, optional
        Graph construction hyper‑parameters.  Reasonable defaults are
        inferred from the data shape when omitted.
    use_rwr : bool, default ``False``
        If ``True`` a random‑walk‑with‑restart diffusion is used (the classic
        MAGIC infinite‑series).  If ``False`` a finite‑step diffusion
        ``diffusion_t`` is performed (default = 3).
    blend_alpha, beta_shrink, shrink_thresh, scale_columns, column_scale_clip,
    sqrt_const, preserve_gene_means, gene_mean_clip : float / bool
        Post‑processing options (see the description above).
    verbose : bool, optional
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised matrix in the original count space (float64).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks, defaults and random state
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense array, work in float32 to save RAM
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # Dynamic defaults tuned for typical PBMC data
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    if decay is None:
        decay = 0.4                      # tighter kernel → less oversmoothing
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(40, n_hvg)          # a slightly richer low‑dim space

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "decay:", decay, "n_pca:", n_pca,
              "lowrank_k:", lowrank_k, "use_rwr:", use_rwr,
              "diffusion_t:", diffusion_t)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)      # still float32

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows → 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # each row sums to 1

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (graph construction only)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # fallback: simple variance ranking
        if n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] #HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (fast PCA internally)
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion (choose method)
    # ------------------------------------------------------------------
    if use_rwr:
        diffused = _diffuse_random_walk_restart(
            X_norm,
            diff_op,
            alpha=rwr_alpha,
            max_iter=rwr_max_iter,
            tol=1e-5,
        )
    else:
        diffused = _diffuse_k_steps(
            X_norm,
            diff_op,
            steps=diffusion_t,
        )

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Gene‑wise weighting of diffusion vs. low‑rank (dropout‑aware)
    # ------------------------------------------------------------------
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)

    # Mean expression (helps up‑weight well‑expressed genes)
    mean_expr = np.mean(X_norm, axis=0)

    # Dropout rate per gene in the normalised sqrt‑space
    dropout_rate = _gene_dropout(X_norm)  # (genes,)

    # Build a numerator that favours low‑rank when variance is high,
    # the gene is well expressed and dropout is low.
    weight_low_num = var_low * (1.0 - dropout_rate) * mean_expr
    weight_low = weight_low_num / (weight_low_num + var_diff + eps)

    # Clip to avoid exact 0/1 which would remove a component completely
    weight_low = np.clip(weight_low, eps, 1.0 - eps)
    weight_low = weight_low[None, :]   # shape (1, genes)

    # Weighted combination
    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑mean preservation (keeps global gene totals)
    # ------------------------------------------------------------------
    if preserve_gene_means:
        combined = _preserve_gene_means(
            combined,
            X_norm,
            clip=gene_mean_clip,
        )

    # ------------------------------------------------------------------
    # 9️⃣  Row normalisation (required before inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # ------------------------------------------------------------------
    # 🔟  Optional blending with the original (less aggressive) matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    # combined_norm lives in √‑space (rows already sum to 1).
    denoised = np.square(combined_norm)          # ≈ raw counts + const
    denoised = denoised * libsize_sqrt[:, None]  # broadcast per‑cell factor

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)                     # original counts
        den_gene_sum = denoised.sum(axis=0)                  # current totals
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        # Allow a generous clipping range – we do not want to over‑correct
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # Return as float64 (the evaluation code expects a NumPy array)
    return denoised.astype(np.float64, copy=False)
