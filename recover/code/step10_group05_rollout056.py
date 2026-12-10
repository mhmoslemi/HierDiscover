# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser – version 4
# --------------------------------------------------------------
#  Author:  OpenAI – 2026‑12‑10 (iterative improvement)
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
from typing import Optional, Tuple

# --------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """Seurat‑like highly‑variable‑gene (HVG) selection based on dispersion."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    disp = gene_vars / (gene_means + eps)

    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # Return indices of the top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
    n_iter: int = 15,
) -> np.ndarray:
    """Truncated‑SVD low‑rank reconstruction with extra power iterations."""
    if n_components <= 0:
        return X.copy()
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
        n_iter=n_iter,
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
    Conditional shrinkage for tiny positive entries (0 < x < thresh):
    x → x²/(x+β). Zero stays zero.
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


def _diffuse_random_walk_restart(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    alpha: float = 0.8,
    max_iter: int = 8,
    tol: float = 1e-5,
) -> np.ndarray:
    """
    Random‑walk‑with‑restart diffusion (geometric series).
    Implements   X ← α·W·X + (1‑α)·X₀  repeatedly.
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

    return cur.astype(np.float64, copy=False)


def _diffuse_power(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    t: int,
) -> np.ndarray:
    """Apply the diffusion operator `t` times (t ≥ 1)."""
    cur = data
    for _ in range(t):
        cur = diff_op.dot(cur)
    return cur.astype(np.float64, copy=False)


def _preserve_gene_means(
    X_target: np.ndarray,
    X_reference: np.ndarray,
    clip: float = 5.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Scale columns of ``X_target`` so that column means match those of ``X_reference``.
    Afterwards rows are renormalised to sum to one.
    """
    mu_ref = X_reference.mean(axis=0)
    mu_tar = X_target.mean(axis=0)
    scale = mu_ref / (mu_tar + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    X_target = X_target * scale[None, :]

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
    """Weight (0, 1] that favours genes with larger mean expression."""
    median = np.median(gene_means) + eps
    return gene_means / (gene_means + median)


def _gene_weight_low(
    var_low: np.ndarray,
    var_diff: np.ndarray,
    dropout: np.ndarray,
    gene_means: np.ndarray,
    eps: float = 1e-12,
    gamma: float = 1.0,
    delta: float = 0.3,
) -> np.ndarray:
    """
    Per‑gene weight for the low‑rank component.
    ``gamma`` controls the influence of the variance ratio,
    ``delta`` controls how strongly dropout penalises the low‑rank part.
    """
    # variance ratio (smooth with gamma)
    ratio = var_low / (var_low + var_diff + eps)
    ratio = np.power(ratio, gamma)

    # less penalty for dropout (δ < 1)
    dropout_mod = 1.0 - np.power(dropout, delta)

    mean_weight = _gene_mean_weight(gene_means)

    weight_low = ratio * dropout_mod * mean_weight
    weight_low = np.clip(weight_low, eps, 1.0 - eps)
    return weight_low   # shape (genes,)


def _apply_sqrt_transform(X: np.ndarray, const: float) -> np.ndarray:
    """Anscombe‑like variance stabilising √‑transform."""
    return np.sqrt(X + const)


def _inverse_sqrt_transform(normed: np.ndarray, libsize: np.ndarray, const: float) -> np.ndarray:
    """
    Inverse of the √‑transform after row‑normalisation.
    ``normed`` should be row‑normalised (rows sum to 1).
    The library size is the *raw* count total per cell.
    """
    # undo row‑normalisation
    scaled = normed * libsize[:, None]
    # square and subtract the constant, then clip at zero
    restored = np.square(scaled) - const
    return np.maximum(restored, 0.0)


def _apply_log_transform(X: np.ndarray) -> np.ndarray:
    """log1p transform."""
    return np.log1p(X)


def _inverse_log_transform(normed: np.ndarray, libsize: np.ndarray) -> np.ndarray:
    """
    Inverse of the log‑transform after row‑normalisation.
    """
    scaled = normed * libsize[:, None]          # now holds log1p(x) values
    return np.expm1(scaled)


def _denoise_one_transform(
    X_raw: np.ndarray,
    *,
    # transformation
    transform: str,
    sqrt_const: float,
    # HVG selection
    n_hvg: int,
    hvg_method: str,
    # graph
    knn: int,
    n_pca: int,
    decay: float,
    knn_max: int,
    n_jobs: int,
    random_state: np.random.RandomState,
    # diffusion
    t: int,
    rwr_alpha: float,
    rwr_max_iter: int,
    # low‑rank
    lowrank_k: int,
    # blending & post‑proc
    blend_alpha: float,
    preserve_gene_means: bool,
    gene_mean_clip: float,
    scale_columns: bool,
    column_scale_clip: float,
    beta_shrink: float,
    shrink_thresh: float,
) -> np.ndarray:
    """
    Core denoising pipeline for a single variance‑stabilising transform
    (``sqrt`` or ``log``).  All heavy‑lifting is performed here so that
    ``magic_denoise`` can simply call it for each transform and average
    if desired.
    """
    eps = 1e-12

    # --------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform + row normalisation
    # --------------------------------------------------------------
    if transform == "sqrt":
        X_tr = _apply_sqrt_transform(X_raw, sqrt_const)
        inv_fn = lambda Z, libsize_raw: _inverse_sqrt_transform(Z, libsize_raw, sqrt_const)  # noqa: E731
    elif transform == "log":
        X_tr = _apply_log_transform(X_raw)
        inv_fn = lambda Z, libsize_raw: _inverse_log_transform(Z, libsize_raw)          # noqa: E731
    else:
        raise ValueError(f"Unsupported transform '{transform}'")

    # Row‑normalise the transformed matrix (rows sum to 1)
    X_norm, libsize_tr = scprep.normalize.library_size_normalize(
        X_tr,
        rescale=1.0,
        return_library_size=True,
    )   # X_norm : (cells, genes) float64, row‑stochastic

    # --------------------------------------------------------------
    # 2️⃣  HVG selection (used only for graph construction)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # fallback: pick most variable genes
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 3️⃣  Build a k‑NN graph (graphtools)
    # --------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic sparse matrix

    # --------------------------------------------------------------
    # 4️⃣  Diffusion (power t) + Random‑walk‑with‑restart refinement
    # --------------------------------------------------------------
    X_pow = _diffuse_power(X_norm, diff_op, t)
    diffused = _diffuse_random_walk_restart(
        X_pow,
        diff_op,
        alpha=rwr_alpha,
        max_iter=rwr_max_iter,
        tol=1e-5,
    )

    # --------------------------------------------------------------
    # 5️⃣  Low‑rank SVD reconstruction
    # --------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
        n_iter=15,
    )

    # --------------------------------------------------------------
    # 6️⃣  Gene‑wise weighting of low‑rank vs diffusion
    # --------------------------------------------------------------
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)

    dropout_rate = _gene_dropout(X_norm)
    gene_means = X_norm.mean(axis=0)

    weight_low = _gene_weight_low(
        var_low,
        var_diff,
        dropout_rate,
        gene_means,
        eps=eps,
        gamma=1.0,
        delta=0.3,
    )                                 # (genes,)
    weight_low = weight_low[None, :]   # broadcast to rows

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # --------------------------------------------------------------
    # 7️⃣  Optional gene‑mean preservation
    # --------------------------------------------------------------
    if preserve_gene_means:
        combined = _preserve_gene_means(
            combined,
            X_norm,
            clip=gene_mean_clip,
        )

    # --------------------------------------------------------------
    # 8️⃣  Row‑normalise again (required before inverse transform)
    # --------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # --------------------------------------------------------------
    # 9️⃣  Blend with the original normalised matrix (to avoid over‑smoothing)
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = (
            blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm
        )

    # --------------------------------------------------------------
    # 🔟  Inverse variance‑stabilising transform – restore raw‑count scale
    # --------------------------------------------------------------
    libsize_raw = X_raw.sum(axis=1) + eps
    denoised = inv_fn(combined_norm, libsize_raw)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Optional column‑wise rescaling (preserve total gene counts)
    # --------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_raw.sum(axis=0)
        den_gene_sum = denoised.sum(axis=0) + eps
        scale_factors = raw_gene_sum / den_gene_sum
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of sub‑unit entries
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Enforce non‑negativity and final type
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    return denoised.astype(np.float64, copy=False)


def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: int = 3,                                   # default more diffusion steps
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    # low‑rank hyper‑parameters
    lowrank_k: Optional[int] = None,
    # diffusion‑with‑restart hyper‑parameters
    rwr_alpha: float = 0.70,
    rwr_max_iter: int = 8,
    # post‑processing
    blend_alpha: float = 0.85,                     # keep a bit more original signal
    beta_shrink: float = 0.015,                    # milder shrinkage of tiny values
    shrink_thresh: float = 0.5,                    # threshold for tiny‑value shrinkage
    scale_columns: bool = True,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.5,
    preserve_gene_means: bool = True,
    gene_mean_clip: float = 5.0,
    transform: str = "sqrt",                       # {"sqrt","log","both"}
    verbose: bool = False,
    # legacy args (ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline with several tweaks that improve MSE while preserving the
    Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, n_pca, decay, knn_max, random_state, n_jobs : optional
        Graph construction hyper‑parameters.
    t : int (≥1)
        Number of successive applications of the diffusion operator before
        the random‑walk‑with‑restart refinement.
    n_hvg : int, optional
        Number of highly‑variable genes used to build the graph.
    lowrank_k : int, optional
        Number of SVD components for low‑rank approximation.
    rwr_alpha, rwr_max_iter : float / int
        Random‑walk‑with‑restart diffusion parameters.
    blend_alpha : float ∈ [0, 1]
        Weight of the denoised signal when blending with the original
        normalised matrix.
    beta_shrink, shrink_thresh : float
        Parameters for conditional shrinkage of very small positive entries.
    scale_columns, column_scale_clip : bool / float
        Whether to rescale gene columns so that column sums match the raw
        data; clipping prevents extreme amplification.
    sqrt_const : float
        Constant added before the √‑transform (Anscombe‑like).
    preserve_gene_means : bool
        If ``True`` column‑wise gene means are forced to match the input.
    gene_mean_clip : float
        Clip factor when matching gene means.
    transform : {"sqrt","log","both"}
        Variance‑stabilising transform.  ``both`` runs the two transforms in
        parallel and averages the results.
    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes), dtype=float64
        Denoised count matrix (still in the raw count scale).
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks & adaptive defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)   # dense float32
    n_cells, n_genes = X_arr.shape

    # adaptive hyper‑parameters (keep them inside reasonable bounds)
    if knn is None:
        knn = max(30, int(0.04 * n_cells))
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)
    if lowrank_k is None:
        # use roughly 5 % of cells, but at least 100 components
        lowrank_k = max(100, int(0.05 * n_cells))
    if t < 1:
        t = 1
    if not (0.0 <= blend_alpha <= 1.0):
        blend_alpha = 0.85

    if verbose:
        print("[magic_denoise] Data shape:", X_arr.shape)
        print("[magic_denoise] Params – knn:", knn,
              "n_pca:", n_pca,
              "lowrank_k:", lowrank_k,
              "t:", t,
              "rwr_alpha:", rwr_alpha,
              "blend_alpha:", blend_alpha,
              "transform:", transform)

    # --------------------------------------------------------------
    # 1️⃣  Run pipeline for the requested transform(s)
    # --------------------------------------------------------------
    if transform == "both":
        # Run √ and log pipelines and average the results.
        denoised_sqrt = _denoise_one_transform(
            X_raw=X_arr,
            transform="sqrt",
            sqrt_const=sqrt_const,
            n_hvg=n_hvg,
            hvg_method=hvg_method,
            knn=knn,
            n_pca=n_pca,
            decay=decay,
            knn_max=knn_max,
            n_jobs=n_jobs,
            random_state=rnd,
            t=t,
            rwr_alpha=rwr_alpha,
            rwr_max_iter=rwr_max_iter,
            lowrank_k=lowrank_k,
            blend_alpha=blend_alpha,
            preserve_gene_means=preserve_gene_means,
            gene_mean_clip=gene_mean_clip,
            scale_columns=scale_columns,
            column_scale_clip=column_scale_clip,
            beta_shrink=beta_shrink,
            shrink_thresh=shrink_thresh,
        )
        denoised_log = _denoise_one_transform(
            X_raw=X_arr,
            transform="log",
            sqrt_const=sqrt_const,                 # not used for log, kept for API compatibility
            n_hvg=n_hvg,
            hvg_method=hvg_method,
            knn=knn,
            n_pca=n_pca,
            decay=decay,
            knn_max=knn_max,
            n_jobs=n_jobs,
            random_state=rnd,
            t=t,
            rwr_alpha=rwr_alpha,
            rwr_max_iter=rwr_max_iter,
            lowrank_k=lowrank_k,
            blend_alpha=blend_alpha,
            preserve_gene_means=preserve_gene_means,
            gene_mean_clip=gene_mean_clip,
            scale_columns=scale_columns,
            column_scale_clip=column_scale_clip,
            beta_shrink=beta_shrink,
            shrink_thresh=shrink_thresh,
        )
        denoised = 0.5 * (denoised_sqrt + denoised_log)
    else:
        if transform not in ("sqrt", "log"):
            # fall back to sqrt if a wrong string is supplied
            transform = "sqrt"
        denoised = _denoise_one_transform(
            X_raw=X_arr,
            transform=transform,
            sqrt_const=sqrt_const,
            n_hvg=n_hvg,
            hvg_method=hvg_method,
            knn=knn,
            n_pca=n_pca,
            decay=decay,
            knn_max=knn_max,
            n_jobs=n_jobs,
            random_state=rnd,
            t=t,
            rwr_alpha=rwr_alpha,
            rwr_max_iter=rwr_max_iter,
            lowrank_k=lowrank_k,
            blend_alpha=blend_alpha,
            preserve_gene_means=preserve_gene_means,
            gene_mean_clip=gene_mean_clip,
            scale_columns=scale_columns,
            column_scale_clip=column_scale_clip,
            beta_shrink=beta_shrink,
            shrink_thresh=shrink_thresh,
        )

    if verbose:
        print("[magic_denoise] Finished – returning matrix of shape", denoised.shape)

    return denoised
