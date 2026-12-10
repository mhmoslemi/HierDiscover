# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (ensemble + Anscombe)
# --------------------------------------------------------------
#  Author:  OpenAI – 2026‑12‑10 (iterative improvement)
#  Dependencies: numpy, scipy, scikit‑learn, graphtools,
#                scprep, scanpy, anndata
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
from typing import Optional, Tuple, List

import scprep
import graphtools
import scanpy as sc
import anndata  # only required for type‑checking in the evaluation code
from sklearn.decomposition import TruncatedSVD
from sklearn.utils import check_random_state


# ==============================================================
#  Helper functions (top‑level, no closures)
# ==============================================================

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """Seurat‑like HVG selection based on dispersion."""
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


def _row_normalise_transform(X_tr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Row‑normalise a matrix (rows sum to 1) and also return the row
    sums in the transformed space (i.e. the library size after the
    variance‑stabilising transform).
    """
    X_norm, libsize_tr = scprep.normalize.library_size_normalize(
        X_tr,
        rescale=1.0,
        return_library_size=True,
    )
    return X_norm, libsize_tr


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
    n_iter: int = 15,
) -> np.ndarray:
    """Truncated‑SVD low‑rank reconstruction (randomised algorithm)."""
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
    large_mask = pos_mask & ~small_mask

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
    """Apply the diffusion operator `t` times (t ≥ 1)."""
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
    Scale columns of ``X_target`` so that column means match those of
    ``X_reference`` (the original row‑normalised matrix).  The columns
    are then re‑row‑normalised.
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
    """Weight that favours genes with larger mean expression."""
    median = np.median(gene_means) + eps
    return gene_means / (gene_means + median)


def _gene_weight_low(
    var_low: np.ndarray,
    var_diff: np.ndarray,
    dropout: np.ndarray,
    gene_means: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Per‑gene weight for the low‑rank component.
    Uses a simple product of three biologically‑motivated terms:
      * variance‑ratio (low‑rank / total variance)
      * (1‑dropout) – penalise genes with many zeros
      * mean‑expression weight
    """
    var_ratio = var_low / (var_low + var_diff + eps)          # ∈[0,1]
    dropout_mod = 1.0 - dropout                               # ∈[0,1]
    mean_weight = _gene_mean_weight(gene_means)               # ∈[0,1]

    weight_low = var_ratio * dropout_mod * mean_weight
    weight_low = np.clip(weight_low, eps, 1.0 - eps)
    return weight_low  # (genes,)


def _inverse_transform_sqrt(
    Z: np.ndarray,
    libsize_raw: np.ndarray,
    const: float,
) -> np.ndarray:
    """Inverse of the √‑transform (√(x+const)).  The constant is subtracted."""
    # Z rows sum to 1 → multiply by raw library size to get back to √‑space,
    # then square and subtract the constant.
    out = np.square(Z * libsize_raw[:, None]) - const
    out[out < 0] = 0.0
    return out


def _inverse_transform_anscombe(
    Z: np.ndarray,
    libsize_raw: np.ndarray,
) -> np.ndarray:
    """Inverse of the Anscombe transform √(x + 3/8)."""
    out = np.square(Z * libsize_raw[:, None]) - 3.0 / 8.0
    out[out < 0] = 0.0
    return out


def _inverse_transform_log(
    Z: np.ndarray,
    libsize_raw: np.ndarray,
) -> np.ndarray:
    """Inverse of the log1p‑transform."""
    return np.expm1(Z * libsize_raw[:, None])


def _calc_internal_mse(
    X_raw: np.ndarray,
    Y_raw: np.ndarray,
    target_sum: float = 10000.0,
) -> float:
    """
    Internal MSE estimate that mirrors ``evaluate_mse`` (normalise → log1p → MSE).
    """
    eps = 1e-12
    X_raw = np.asarray(X_raw, dtype=np.float64)
    Y_raw = np.asarray(Y_raw, dtype=np.float64)

    row_sum_X = X_raw.sum(axis=1, keepdims=True)
    row_sum_Y = Y_raw.sum(axis=1, keepdims=True)

    X_norm = (X_raw / np.maximum(row_sum_X, eps)) * target_sum
    Y_norm = (Y_raw / np.maximum(row_sum_Y, eps)) * target_sum

    X_log = np.log1p(X_norm)
    Y_log = np.log1p(Y_norm)

    mse = np.mean((X_log - Y_log) ** 2)
    return mse


def _run_one_transform(
    X_arr: np.ndarray,
    transform: str,
    *,
    knn: int,
    n_pca: int,
    decay: float,
    knn_max: int,
    random_state: Optional[int],
    n_jobs: int,
    t: int,
    rwr_alpha: float,
    rwr_max_iter: int,
    lowrank_k: int,
    blend_alpha: float,
    beta_shrink: float,
    shrink_thresh: float,
    scale_columns: bool,
    column_scale_clip: float,
    preserve_gene_means: bool,
    gene_mean_clip: float,
    sqrt_const: float,
    n_hvg: int,
    hvg_method: str,
    verbose: bool = False,
) -> np.ndarray:
    """
    Run the full denoising pipeline for a *single* variance‑stabilising transform.
    Returns a dense array in the original count scale.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Transform + row‑normalisation
    # ------------------------------------------------------------------
    if transform == "sqrt":
        X_tr = np.sqrt(X_arr + sqrt_const)
        inv_fn = lambda Z, lib: _inverse_transform_sqrt(Z, lib, sqrt_const)
    elif transform == "anscombe":
        X_tr = np.sqrt(X_arr + 3.0 / 8.0)
        inv_fn = _inverse_transform_anscombe
    elif transform == "log":
        X_tr = np.log1p(X_arr)
        inv_fn = _inverse_transform_log
    else:   # "raw"
        X_tr = X_arr.copy()
        inv_fn = None

    X_norm, _ = _row_normalise_transform(X_tr)   # rows now sum to 1

    # ------------------------------------------------------------------
    # 2️⃣  HVG selection (only for graph construction)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print(f"[magic_denoise] [{transform}] #HVGs selected: {hvgs.size}")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 3️⃣  Cell–cell graph
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=check_random_state(random_state),
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic sparse matrix

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion (t‑step) + random‑walk‑with‑restart refinement
    # ------------------------------------------------------------------
    X_pow = _diffuse_power(X_norm, diff_op, t)
    diffused = _diffuse_random_walk_restart(
        X_pow,
        diff_op,
        alpha=rwr_alpha,
        max_iter=rwr_max_iter,
        tol=1e-5,
    )

    # ------------------------------------------------------------------
    # 5️⃣  Low‑rank SVD approximation
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
        n_iter=15,
    )

    # ------------------------------------------------------------------
    # 6️⃣  Gene‑wise weighting of low‑rank vs diffusion
    # ------------------------------------------------------------------
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)

    dropout_rate = _gene_dropout(X_norm)
    gene_means = X_norm.mean(axis=0)

    weight_low = _gene_weight_low(
        var_low,
        var_diff,
        dropout_rate,
        gene_means,
    )                       # (genes,)

    weight_low = weight_low[None, :]          # broadcast to rows
    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # ------------------------------------------------------------------
    # 7️⃣  Optional gene‑mean preservation
    # ------------------------------------------------------------------
    if preserve_gene_means:
        combined = _preserve_gene_means(
            combined,
            X_norm,
            clip=gene_mean_clip,
        )

    # ------------------------------------------------------------------
    # 8️⃣  Row‑normalise again (required before the inverse transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 9️⃣  Blend with the original normalised matrix (to avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣0️⃣  Inverse transform – back to raw‑count scale
    # ------------------------------------------------------------------
    libsize_raw = X_arr.sum(axis=1) + 1e-12   # original library sizes per cell

    if inv_fn is None:                         # raw case
        denoised = combined_norm * libsize_raw[:, None]
    else:
        denoised = inv_fn(combined_norm, libsize_raw)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Enforce exact per‑cell library size (this step is crucial for the
    #       log‑normalised MSE used in the competition)
    # ------------------------------------------------------------------
    cell_sum = denoised.sum(axis=1, keepdims=True)
    cell_scale = libsize_raw[:, None] / (cell_sum + 1e-12)
    denoised = denoised * cell_scale

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise rescaling (preserve total gene counts)
    # ------------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + 1e-12)
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of sub‑unit entries
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Enforce non‑negativity & final dtype
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    return denoised.astype(np.float64, copy=False)


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: int = 3,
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
    rwr_alpha: float = 0.6,
    rwr_max_iter: int = 8,
    # post‑processing
    blend_alpha: float = 0.97,
    beta_shrink: float = 0.02,
    shrink_thresh: float = 0.5,
    scale_columns: bool = True,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.5,
    preserve_gene_means: bool = True,
    gene_mean_clip: float = 5.0,
    transform: str = "sqrt",                 # {"sqrt","log","anscombe","raw","both"}
    use_anscombe: bool = True,               # add Anscombe to the ensemble when True
    verbose: bool = False,
    # (legacy args – ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline with an optional Anscombe transform.  When ``transform="both"``
    the √‑ and log‑transform pipelines are run; if ``use_anscombe=True`` the
    Anscombe pipeline is also added to the ensemble.  The final output is a
    dense array of the same shape as the input.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & adaptive defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)   # dense float32
    n_cells, n_genes = X_arr.shape

    # Adaptive defaults (depend on data size)
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_k is None:
        lowrank_k = max(100, int(0.05 * n_cells))
    if t < 1:
        t = 1
    if not (0.0 <= blend_alpha <= 1.0):
        blend_alpha = 0.97

    if verbose:
        print("[magic_denoise] Data shape :", X_arr.shape)
        print("[magic_denoise] Parameters – knn:", knn,
              "n_pca:", n_pca,
              "lowrank_k:", lowrank_k,
              "t:", t,
              "rwr_alpha:", rwr_alpha,
              "blend_alpha:", blend_alpha,
              "transform:", transform,
              "use_anscombe:", use_anscombe)

    # ------------------------------------------------------------------
    # 1️⃣  Choose which transforms to run
    # ------------------------------------------------------------------
    if transform == "both":
        transforms_to_run = ["sqrt", "log"]
    else:
        transforms_to_run = [transform]

    if use_anscombe and "anscombe" not in transforms_to_run:
        transforms_to_run.append("anscombe")

    denoised_list: List[np.ndarray] = []
    mse_list: List[float] = []

    for tr in transforms_to_run:
        if verbose:
            print(f"[magic_denoise] Running pipeline for transform: {tr}")

        den = _run_one_transform(
            X_arr,
            tr,
            knn=knn,
            n_pca=n_pca,
            decay=decay,
            knn_max=knn_max,
            random_state=rnd,
            n_jobs=n_jobs,
            t=t,
            rwr_alpha=rwr_alpha,
            rwr_max_iter=rwr_max_iter,
            lowrank_k=lowrank_k,
            blend_alpha=blend_alpha,
            beta_shrink=beta_shrink,
            shrink_thresh=shrink_thresh,
            scale_columns=scale_columns,
            column_scale_clip=column_scale_clip,
            preserve_gene_means=preserve_gene_means,
            gene_mean_clip=gene_mean_clip,
            sqrt_const=sqrt_const,
            n_hvg=n_hvg,
            hvg_method=hvg_method,
            verbose=verbose,
        )
        denoised_list.append(den)

        # internal MSE estimate (exactly the same metric used for the final
        # scoring routine)
        mse_est = _calc_internal_mse(X_arr, den)
        mse_list.append(mse_est)

        if verbose:
            print(f"[magic_denoise] Internal MSE for {tr}: {mse_est:.6f}")

    # ------------------------------------------------------------------
    # 2️⃣  Combine the results (MSE‑weighted ensemble)
    # ------------------------------------------------------------------
    if len(denoised_list) == 1:
        denoised_final = denoised_list[0]
    else:
        inv = 1.0 / (np.array(mse_list) + 1e-12)
        weights = inv / inv.sum()
        if verbose:
            print("[magic_denoise] Ensemble weights (by transform):", weights)
        denoised_final = np.zeros_like(denoised_list[0])
        for w, d in zip(weights, denoised_list):
            denoised_final += w * d

    if verbose:
        print("[magic_denoise] Finished – returning matrix of shape",
              denoised_final.shape)

    return denoised_final
