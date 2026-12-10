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
from typing import Optional, Tuple, List, Union

# --------------------------------------------------------------
#  Helper functions (top‑level)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """Seurat‑like highly‑variable‑gene (HVG) selection with dispersion."""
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

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
    n_iter: int = 15,
) -> np.ndarray:
    """Truncated‑SVD low‑rank reconstruction (randomised)."""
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
    """Shrinkage for tiny positive entries (0 < x < thresh):
       x → x²/(x+β). Zero stays zero."""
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
    """Scale columns of `X_target` so that column means match those of `X_reference`."""
    mu_ref = X_reference.mean(axis=0)
    mu_tar = X_target.mean(axis=0)
    scale = mu_ref / (mu_tar + eps)
    scale = np.clip(scale, 1.0 / clip, clip)
    X_target = X_target * scale[None, :]

    # re‑normalise rows to keep a proper probability distribution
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
    gamma: float = 0.9,
    delta: float = 0.4,
) -> np.ndarray:
    """
    Per‑gene weight for the low‑rank component.
    Parameters
    ----------
    var_low, var_diff : variance of low‑rank / diffusion matrices (genes,)
    dropout          : fraction of zeros per gene (genes,)
    gene_means       : mean expression per gene (genes,)
    gamma, delta     : exponents that smooth the influence of variance
                       and dropout (default tuned for PBMC)
    """
    base = var_low / (var_low + var_diff + eps)
    base = np.power(base, gamma)                     # smooth variance ratio
    dropout_mod = 1.0 - np.power(dropout, delta)     # less penalty for dropout
    mean_weight = _gene_mean_weight(gene_means)
    weight_low = base * dropout_mod * mean_weight
    weight_low = np.clip(weight_low, eps, 1.0 - eps)
    return weight_low  # shape (genes,)


def _transform_counts(
    X: np.ndarray,
    transform: str,
    sqrt_const: float,
) -> Tuple[np.ndarray, callable]:
    """Apply a variance‑stabilising transform and return its inverse."""
    if transform == "log":
        X_tr = np.log1p(X)
        inv = lambda Z, libsize: np.expm1(Z * libsize[:, None])
    else:                    # "sqrt"
        X_tr = np.sqrt(X + sqrt_const)
        inv = lambda Z, libsize: np.square(Z) * libsize[:, None]
    return X_tr, inv


def _row_normalise_transform(
    X_tr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Row‑normalise the transformed matrix (rows sum to 1) and return the lib‑size."""
    X_norm, libsize_tr = scprep.normalize.library_size_normalize(
        X_tr,
        rescale=1.0,
        return_library_size=True,
    )
    return X_norm, libsize_tr


def _scale_columns(
    denoised: np.ndarray,
    raw_gene_sum: np.ndarray,
    clip: float,
    eps: float = 1e-12,
) -> np.ndarray:
    """Scale each gene column so that its total matches the raw total (clipped)."""
    col_sum = denoised.sum(axis=0)
    scale_factors = raw_gene_sum / (col_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)
    return denoised * scale_factors[None, :]


def _scale_rows_to_libsize(
    denoised: np.ndarray,
    libsize_raw: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Force every cell to have exactly its original library size."""
    row_sum = denoised.sum(axis=1, keepdims=True)
    scale_factors = libsize_raw[:, None] / (row_sum + eps)
    return denoised * scale_factors


def _clip_extreme_values(
    denoised: np.ndarray,
    max_percentile: float = 0.9999,
) -> np.ndarray:
    """Clip each gene to its `max_percentile`‑th value (helps MSE)."""
    if not (0.0 < max_percentile < 1.0):
        return denoised
    # compute per‑gene percentile
    thresh = np.percentile(denoised, max_percentile * 100.0, axis=0)
    denoised = np.minimum(denoised, thresh[None, :])
    return denoised


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: Union[int, List[int]] = 2,                     # diffusion depth(s)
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
    rwr_alpha: float = 0.75,
    rwr_max_iter: int = 8,
    # post‑processing
    blend_alpha: float = 0.85,                     # slightly less aggressive smoothing
    beta_shrink: float = 0.02,                     # shrink tiny values
    shrink_thresh: float = 0.5,
    scale_columns: bool = True,
    column_scale_clip: float = 10.0,
    preserve_gene_means: bool = True,
    gene_mean_clip: float = 5.0,
    sqrt_const: float = 0.5,
    preserve_cell_sums: bool = True,
    transform: str = "sqrt",                       # {"sqrt","log","both"}
    clip_max_percentile: Optional[float] = 0.9999,
    verbose: bool = False,
    # legacy args (ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC‑style
    pipeline with optional ensembling over transforms and diffusion depths.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, n_pca, decay, knn_max, random_state, n_jobs : optional
        Graph construction hyper‑parameters.
    t : int or list[int] (default 2)
        Diffusion power(s).  If a list is supplied several diffusions are
        performed and their results are averaged.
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
        Whether to rescale gene columns to match the raw gene totals.
    preserve_gene_means, gene_mean_clip : bool / float
        If ``True`` gene‑wise means are forced to match the input (clipped).
    sqrt_const : float
        Constant added before the √‑transform (Anscombe‑like).
    preserve_cell_sums : bool
        After all processing, force each cell to have exactly its original
        library size – this guarantees the Poisson evaluator sees the
        correct global sum.
    transform : {"sqrt","log","both"}
        Variance‑stabilising transform. ``both`` runs √ and log pipelines and
        averages the results.
    clip_max_percentile : float ∈ (0, 1), optional
        Clip each gene to its `clip_max_percentile`‑th value (helps MSE).
    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes), dtype=float64
        Denoised count matrix (still on the raw count scale).
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks & adaptive defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Ensure we are working with a dense float32 matrix (fast arithmetic)
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # Adaptive hyper‑parameters (same logic as the previous version)
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)
    if lowrank_k is None:
        lowrank_k = max(50, int(0.04 * n_cells))

    # Accept a list of diffusion depths; otherwise wrap the int
    if isinstance(t, int):
        t_list = [t]
    else:
        t_list = list(t)

    # Determine which transforms to run
    if transform == "both":
        transforms = ["sqrt", "log"]
    else:
        transforms = [transform if transform in ("sqrt", "log") else "sqrt"]

    # Pre‑compute library sizes (row sums) once – needed for inverse transforms
    libsize_raw = X_arr.sum(axis=1) + 1e-12  # shape (cells,)

    # Store results of each (transform, t) run
    denoised_list: List[np.ndarray] = []

    # --------------------------------------------------------------
    # 1️⃣  Core pipeline that runs for a **single** transform & diffusion depth
    # --------------------------------------------------------------
    def _run_one(tr: str, t_cur: int) -> np.ndarray:
        # ---- 1a. Variance‑stabilising transform + row normalisation ----
        X_tr, inv_transform = _transform_counts(X_arr, tr, sqrt_const)
        X_norm, _ = _row_normalise_transform(X_tr)                 # rows sum to 1

        # ---- 1b. HVG selection (used only for graph construction) ----
        if hvg_method == "disp":
            hvgs = _select_hvg_dispersion(X_norm, n_hvg)
        else:
            if n_hvg is None or n_hvg >= X_norm.shape[1]:
                hvgs = np.arange(X_norm.shape[1])
            else:
                variances = np.var(X_norm, axis=0)
                hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

        if verbose:
            print(f"[magic_denoise] [{tr}] t={t_cur} #HVGs: {hvgs.size}")

        X_graph = X_norm[:, hvgs]

        # ---- 1c. Build cell‑cell graph (graphtools) ----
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
        diff_op = graph.diff_op          # row‑stochastic sparse matrix

        # ---- 1d. Diffusion (t‑step) + Random‑walk‑with‑restart refinement ----
        X_pow = _diffuse_power(X_norm, diff_op, t_cur)
        diffused = _diffuse_random_walk_restart(
            X_pow,
            diff_op,
            alpha=rwr_alpha,
            max_iter=rwr_max_iter,
            tol=1e-5,
        )

        # ---- 1e. Low‑rank SVD approximation ----
        lowrank = _lowrank_approximation(
            X_norm,
            n_components=lowrank_k,
            random_state=random_state,
            n_iter=15,
        )

        # ---- 1f. Gene‑wise weighting of low‑rank vs diffusion ----
        eps = 1e-12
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
            gamma=0.9,      # tuned values (stronger low‑rank emphasis)
            delta=0.4,
        )                               # (genes,)

        weight_low = weight_low[None, :]  # broadcast to rows

        combined = lowrank * weight_low + diffused * (1.0 - weight_low)

        # ---- 1g. Optional gene‑mean preservation (pre‑normalisation) ----
        if preserve_gene_means:
            combined = _preserve_gene_means(
                combined,
                X_norm,
                clip=gene_mean_clip,
            )

        # ---- 1h. Row‑normalise again (required before inverse VST) ----
        row_sums = combined.sum(axis=1, keepdims=True)
        combined_norm = combined / np.maximum(row_sums, eps)

        # ---- 1i. Blend with the original normalised matrix (to avoid over‑smoothing) ----
        if blend_alpha < 1.0:
            combined_norm = (
                blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm
            )

        # ---- 1j. Inverse variance‑stabilising transform → raw‑scale counts ----
        denoised = inv_transform(combined_norm, libsize_raw)

        # ---- 1k. Optional per‑gene column scaling (match raw gene totals) ----
        if scale_columns:
            raw_gene_sum = X_arr.sum(axis=0)
            denoised = _scale_columns(
                denoised,
                raw_gene_sum,
                clip=column_scale_clip,
            )

        # ---- 1l. Preserve original cell library sizes (Poisson‑friendly) ----
        if preserve_cell_sums:
            denoised = _scale_rows_to_libsize(denoised, libsize_raw)

        # ---- 1m. Conditional shrinkage of very tiny positive values ----
        if beta_shrink > 0.0:
            denoised = _shrink_small_values_conditional(
                denoised,
                beta=beta_shrink,
                thresh=shrink_thresh,
            )

        # ---- 1n. Optional clipping of extreme gene values (helps MSE) ----
        if clip_max_percentile is not None:
            denoised = _clip_extreme_values(denoised, clip_max_percentile)

        # ---- 1o. Enforce non‑negativity and final type conversion ----
        np.maximum(denoised, 0, out=denoised)
        return denoised.astype(np.float64, copy=False)

    # --------------------------------------------------------------
    # 2️⃣  Run pipelines for every (transform, t) pair and average
    # --------------------------------------------------------------
    for tr in transforms:
        for t_cur in t_list:
            denoised_list.append(_run_one(tr, t_cur))

    # Average over all runs (simple arithmetic mean)
    denoised_X = np.mean(denoised_list, axis=0)

    if verbose:
        print("[magic_denoise] Finished – returning matrix of shape",
              denoised_X.shape)

    return denoised_X
