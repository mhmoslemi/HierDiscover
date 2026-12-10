# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser for scRNA‑seq
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Any, Optional


# --------------------------------------------------------------
#  Helper functions (must stay at top level)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on dispersion.
    Returns the column indices of the selected genes.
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

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Truncated SVD low‑rank reconstruction of ``X``.
    """
    if n_components <= 0:
        return X.copy()
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
        n_iter=15,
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
    Conditional shrinkage for 0 < x < thresh:
        x → x² / (x + β)
    Zeros stay zero.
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
    power: int = 0,
    weight_decay: Optional[float] = None,
) -> np.ndarray:
    """
    Apply the diffusion operator ``n_iter`` times and return a weighted
    average of all intermediate states.

    * ``power``  – if ``weight_decay`` is ``None`` the i‑th step receives
      weight ``i**power`` (original MAGIC uses ``power=1``).  We set
      ``power=0`` for uniform weighting.
    * ``weight_decay`` – geometric weights ``decay**(i‑1)`` when given.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weighted_sum = np.zeros_like(data)
    total_weight = 0.0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)  # one diffusion step

        if weight_decay is not None:
            w = float(weight_decay ** (i - 1))
        else:
            w = float(i ** power)   # default uniform if power==0

        weighted_sum += w * cur
        total_weight += w

    return weighted_sum / total_weight


def _invert_sqrt_transform(X_norm: np.ndarray, libsize: np.ndarray) -> np.ndarray:
    """Undo the √‑VST and the per‑cell library‑size normalisation."""
    return np.square(X_norm) * libsize[:, None]


def _invert_log_transform(X_norm: np.ndarray, libsize: np.ndarray) -> np.ndarray:
    """Undo the log₁₊ transform and the per‑cell library‑size normalisation."""
    return np.expm1(X_norm * libsize[:, None])


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X: Any,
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
    # low‑rank (SVD) hyper‑parameters
    lowrank_k: Optional[int] = None,
    # post‑processing
    blend_alpha: float = 0.9,          # 0 = all original, 1 = all denoised
    beta_shrink: float = 0.05,
    shrink_thresh: float = 0.8,
    scale_columns: bool = True,
    column_scale_clip: float = 3.0,
    sqrt_const: float = 0.5,
    # transformation choices
    transform: str = "sqrt",           # "sqrt" or "log"
    log_alpha: float = 0.2,           # blend weight for the log‑based path
    diff_weight_decay: Optional[float] = None,
    # misc
    verbose: bool = False,
    # legacy / unused keywords (kept for API compatibility)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline with *reversed* normalisation.

    The function returns a dense ``np.ndarray`` of the same shape as ``X``.
    All hyper‑parameters are optional – reasonable defaults are chosen
    for typical PBMC data.
    """
    ###########################################################################
    # 0️⃣  Basic setup
    ###########################################################################
    rnd = check_random_state(random_state)

    # Convert to a dense float matrix (scprep works with both sparse & dense)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    ###########################################################################
    # 1️⃣  Choose sensible defaults (PBMC‑friendly)
    ###########################################################################
    if knn is None:
        knn = max(30, int(np.sqrt(n_cells)))            # a modest neighbourhood
    if knn_max is None:
        knn_max = knn * 3

    # diffusion time: roughly half of log₂(cells) → avoids over‑smoothing
    if t is None:
        t = int(np.clip(np.log2(max(2, n_cells)) / 2, 3, 8))

    if decay is None:
        decay = 0.5

    # HVG count – about 25 % of genes but never more than 4000
    if n_hvg is None:
        n_hvg = min(4000, max(500, int(0.25 * n_genes)))

    if n_pca is None:
        n_pca = min(50, n_hvg)

    if lowrank_k is None:
        lowrank_k = max(30, int(0.02 * n_hvg))

    # Geometric decay for longer diffusion chains (helps MSE)
    if diff_weight_decay is None and t >= 6:
        diff_weight_decay = 0.9

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k,
              "blend_alpha:", blend_alpha, "log_alpha:", log_alpha)

    ###########################################################################
    # 2️⃣  Primary variance‑stabilising transform + row‑normalisation
    ###########################################################################
    if transform == "sqrt":
        X_trans = np.sqrt(X_arr + sqrt_const)
        libsize = X_trans.sum(axis=1)                      # per‑cell sqrt‑scaled library size
        X_norm = X_trans / libsize[:, None]                # rows sum to 1
        inv_transform = _invert_sqrt_transform
    elif transform == "log":
        X_trans = np.log1p(X_arr)
        libsize = X_trans.sum(axis=1)
        X_norm = X_trans / libsize[:, None]
        inv_transform = _invert_log_transform
    else:
        raise ValueError("`transform` must be either 'sqrt' or 'log'")

    ###########################################################################
    # 3️⃣  HVG selection (used for graph construction only)
    ###########################################################################
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # fallback: highest variance
        if n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] selected HVGs:", hvgs.size)

    X_graph = X_norm[:, hvgs]                     # matrix fed to the graph builder

    ###########################################################################
    # 4️⃣  Build the cell‑cell graph (PCA + k‑NN, fast)
    ###########################################################################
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
    diff_op = graph.diff_op                     # row‑stochastic diffusion operator (sparse)

    ###########################################################################
    # 5️⃣  Diffuse the *full* normalised matrix (uniform weighting)
    ###########################################################################
    diffused = _diffuse_weighted_average(
        X_norm,
        diff_op,
        n_iter=t,
        power=0,                     # uniform weighting of all diffusion steps
        weight_decay=diff_weight_decay,
    )

    ###########################################################################
    # 6️⃣  Low‑rank SVD approximation (captures global structure)
    ###########################################################################
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    ###########################################################################
    # 7️⃣  Gene‑wise variance weighting when mixing diffusion & low‑rank
    ###########################################################################
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)
    weight_low = var_low / (var_low + var_diff + eps)   # (genes,)
    weight_low = weight_low[None, :]                    # broadcast to (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    ###########################################################################
    # 8️⃣  Row‑normalise again (required before inverse transform)
    ###########################################################################
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    ###########################################################################
    # 9️⃣  Optional blending with the original normalised matrix
    ###########################################################################
    if blend_alpha < 1.0:
        combined_norm = (
            blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm
        )

    ###########################################################################
    # 🔟  Inverse transform → back‑to‑counts (still in the “primary” space)
    ###########################################################################
    denoised_primary = inv_transform(combined_norm, libsize)

    ###########################################################################
    # 1️⃣1️⃣  OPTIONAL SECOND (log‑based) diffusion path and blending
    ###########################################################################
    if log_alpha > 0.0:
        # ---- log‑space normalisation (reuse the same graph) ----
        X_log = np.log1p(X_arr)
        libsize_log = X_log.sum(axis=1)
        X_norm_log = X_log / libsize_log[:, None]

        # diffusion (same weighting scheme)
        diffused_log = _diffuse_weighted_average(
            X_norm_log,
            diff_op,
            n_iter=t,
            power=0,
            weight_decay=diff_weight_decay,
        )

        # low‑rank in log space
        lowrank_log = _lowrank_approximation(
            X_norm_log,
            n_components=lowrank_k,
            random_state=random_state,
        )

        # variance‑based mixing (independent of sqrt path)
        var_low_log = np.var(lowrank_log, axis=0)
        var_diff_log = np.var(diffused_log, axis=0)
        weight_low_log = var_low_log / (var_low_log + var_diff_log + eps)
        weight_low_log = weight_low_log[None, :]

        combined_log = lowrank_log * weight_low_log + diffused_log * (1.0 - weight_low_log)

        # row‑normalise
        row_sums_log = combined_log.sum(axis=1, keepdims=True)
        combined_norm_log = combined_log / np.maximum(row_sums_log, eps)

        # (optional) blending with original log‑normalised matrix
        if blend_alpha < 1.0:
            combined_norm_log = (
                blend_alpha * combined_norm_log
                + (1.0 - blend_alpha) * X_norm_log
            )

        # inverse log transform
        denoised_log = _invert_log_transform(combined_norm_log, libsize_log)

        # final linear blend of the two count‑space matrices
        denoised = (1.0 - log_alpha) * denoised_primary + log_alpha * denoised_log
    else:
        denoised = denoised_primary

    ###########################################################################
    # 1️⃣2️⃣  Optional gene‑wise scaling to preserve original column totals
    ###########################################################################
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)          # original per‑gene totals
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        # Clip extreme factors to avoid magnifying noise
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors[None, :]

    ###########################################################################
    # 1️⃣3️⃣  Conditional shrinkage of very small positive values
    ###########################################################################
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    ###########################################################################
    # 1️⃣4️⃣  Numerical safety – enforce non‑negativity
    ###########################################################################
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # --------------------------------------------------------------
    #  Return dense array (same shape as input)
    # --------------------------------------------------------------
    return denoised
