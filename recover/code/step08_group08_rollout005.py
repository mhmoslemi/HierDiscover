# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser for scRNA‑seq (PBMC‑optimised)
# --------------------------------------------------------------
import time
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD, NMF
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
    Seurat‑like highly‑variable‑gene selection based on mean‑dispersion.
    Returns column indices of the selected genes.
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
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

    # z‑score within each bin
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
    method: str = "svd",
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Low‑rank reconstruction either by truncated SVD (default) or
    non‑negative matrix factorisation (NMF). Both return a dense matrix.
    """
    if n_components <= 0:
        return X.copy()

    if method == "nmf":
        # NMF expects non‑negative data; X is already normalised ≥0.
        model = NMF(
            n_components=n_components,
            init="nndsvda",
            solver="cd",
            max_iter=200,
            random_state=random_state,
            tol=1e-4,
        )
        W = model.fit_transform(X)
        H = model.components_
        approx = np.dot(W, H)
    else:  # svd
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
    For 0 < x < thresh apply x → x²/(x + β); zeros stay zero.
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
    power: int = 1,
    weight_decay: Optional[float] = None,
) -> np.ndarray:
    """
    Apply the diffusion operator `n_iter` times.
    If ``weight_decay`` is given, use geometric weights
        w_i = weight_decay**(i‑1)   (i=1…n_iter).
    Otherwise use polynomial weights w_i = i**power (the original MAGIC
    behaviour). The result is the weighted average of the intermediate
    diffusion states.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weighted_sum = np.zeros_like(data)
    total_weight = 0.0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)          # one diffusion step

        if weight_decay is not None:
            w = float(weight_decay ** (i - 1))
        else:
            w = float(i ** power)

        weighted_sum += w * cur
        total_weight += w

    return weighted_sum / total_weight


def _invert_sqrt_transform(X_norm: np.ndarray, libsize: np.ndarray) -> np.ndarray:
    """Undo the √‑VST (Anscombe) and the per‑cell library‑size normalisation."""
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
    # low‑rank (SVD/NMF) hyper‑parameters
    lowrank_k: Optional[int] = None,
    lowrank_method: str = "svd",   # "svd" or "nmf"
    # post‑processing
    blend_alpha: float = 1.0,
    beta_shrink: float = 0.02,
    shrink_thresh: float = 0.5,
    scale_columns: bool = True,
    column_scale_clip: float = 10.0,
    sqrt_const: float = 0.375,        # Anscombe constant 3/8
    # transformation choices
    transform: str = "sqrt",          # "sqrt" or "log"
    log_alpha: float = 0.15,          # weight of auxiliary log‑diffusion path
    diff_weight_decay: Optional[float] = None,
    # detection‑rate weighting
    detection_weight: float = 0.5,    # how much detection‑rate influences low‑rank weight
    # misc
    verbose: bool = False,
    # legacy arguments (kept for API compatibility, ignored)
    lowrank_weight: float = 0.0,
    diffusion_weight: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline that respects the *reversed‑normalisation* trick.

    The default configuration is tuned for the PBMC benchmark but the
    parameters can be overridden for other datasets.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, decay, knn_max : int / float, optional
        Graph‑construction and diffusion hyper‑parameters.
        Reasonable defaults are supplied when omitted.

    n_hvg, hvg_method : int / str, optional
        Number of highly‑variable genes and the selection method
        (currently only ``"disp"`` is implemented).

    lowrank_k : int, optional
        Rank of the low‑rank approximation.

    lowrank_method : {"svd", "nmf"}
        Low‑rank engine – ``"svd"`` (default) is fast; ``"nmf"`` respects
        non‑negativity and can improve very sparse data.

    blend_alpha : float in [0, 1]
        Linear blend between the denoised and the original normalised matrix.

    beta_shrink, shrink_thresh : float
        Conditional shrinkage of tiny positive values (helps the Poisson loss).

    scale_columns : bool
        Whether to re‑scale genes to match the original column sums.

    column_scale_clip : float
        Upper‑ and lower‑bounds for the gene‑wise scaling factors.

    sqrt_const : float
        Constant added inside the square‑root VST (Anscombe constant ≈ 3/8).

    transform : {"sqrt", "log"}
        Primary variance‑stabilising transform.

    log_alpha : float in [0, 1]
        Weight of a secondary log‑space diffusion path. Small non‑zero
        values (≈ 0.1‑0.2) usually improve MSE without hurting Poisson.

    diff_weight_decay : float, optional
        Geometric weight decay for diffusion‑step averaging.

    detection_weight : float in [0, 1]
        Relative importance of the per‑gene detection‑rate when mixing the
        low‑rank and diffusion estimates (0 → ignore detection rate,
        1 → only detection rate).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) counts, same shape as ``X``.
    """
    start_time = time.time()

    # --------------------------------------------------------------
    # 0️⃣  Basic checks, defaults, RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (scprep can handle sparse input)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------- default hyper‑parameters -------------------
    if knn is None:
        knn = max(30, int(np.sqrt(n_cells)))            # a modest neighbour set
    if t is None:
        t = min(12, max(5, int(np.log2(max(2, n_cells)))))  # diffusion time
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)
    if lowrank_k is None:
        lowrank_k = max(30, int(0.02 * n_hvg))

    # long diffusion – damp late steps to avoid oversmoothing
    if diff_weight_decay is None and t > 8:
        diff_weight_decay = 0.85

    if verbose:
        print("[magic_denoise] data shape :", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k,
              "transform:", transform, "log_alpha:", log_alpha,
              "lowrank_method:", lowrank_method)

    # --------------------------------------------------------------
    # 1️⃣  Primary transform (√‑VST or log) + per‑cell normalisation
    # --------------------------------------------------------------
    if transform == "sqrt":
        # Anscombe VST: sqrt(x + 3/8)
        X_trans = np.sqrt(X_arr + sqrt_const)
        libsize = X_trans.sum(axis=1)                 # per‑cell “library” after VST
        X_norm = X_trans / libsize[:, None]           # rows sum to 1
        inv_transform = _invert_sqrt_transform
    elif transform == "log":
        X_trans = np.log1p(X_arr)
        libsize = X_trans.sum(axis=1)
        X_norm = X_trans / libsize[:, None]
        inv_transform = _invert_log_transform
    else:
        raise ValueError("`transform` must be either 'sqrt' or 'log'")

    # --------------------------------------------------------------
    # 2️⃣  HVG selection (same gene set used for all diffusion paths)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # fallback: highest variance
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG count :", hvgs.size)

    X_graph = X_norm[:, hvgs]   # matrix on which we build the graph

    # --------------------------------------------------------------
    # 3️⃣  Build the cell–cell graph (fast PCA internally)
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix (sparse)

    # --------------------------------------------------------------
    # 4️⃣  Diffuse the *full* normalised matrix (weighted averaging)
    # --------------------------------------------------------------
    diffused = _diffuse_weighted_average(
        X_norm,
        diff_op,
        n_iter=t,
        power=1,
        weight_decay=diff_weight_decay,
    )

    # --------------------------------------------------------------
    # 5️⃣  Low‑rank reconstruction (SV D or NMF)
    # --------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        method=lowrank_method,
        random_state=random_state,
    )

    # --------------------------------------------------------------
    # 6️⃣  Gene‑wise weighting of low‑rank vs diffusion components
    # --------------------------------------------------------------
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)

    # pure variance‐based weight (0 → pure diffusion, 1 → pure low‑rank)
    var_weight = var_low / (var_low + var_diff + eps)

    # detection‑rate weighting: genes that are rarely observed should rely more on low‑rank
    detection_rate = (X_arr > 0).mean(axis=0)  # (genes,)
    # Combine: final weight = (1‑w_det) * var_weight + w_det * (1‑detect)
    # so for high detection_rate the detection term pulls weight toward 0 (diffusion)
    # and for low detection_rate it pushes toward 1 (low‑rank)
    weight_low = ((1.0 - detection_weight) * var_weight +
                  detection_weight * (1.0 - detection_rate))

    # make broadcastable (1, genes)
    weight_low = weight_low[None, :]

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # --------------------------------------------------------------
    # 7️⃣  Row‑normalise before inverse transformation
    # --------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # --------------------------------------------------------------
    # 8️⃣  Optional blending with the original normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 9️⃣  Inverse VST → back‑to count space (primary path)
    # --------------------------------------------------------------
    denoised_primary = inv_transform(combined_norm, libsize)

    # --------------------------------------------------------------
    # 🔟  OPTIONAL SECOND (log‑space) diffusion path and blend
    # --------------------------------------------------------------
    if log_alpha > 0.0:
        # -- log‑space normalisation (same HVGs, same graph) --
        X_log = np.log1p(X_arr)
        libsize_log = X_log.sum(axis=1)
        X_norm_log = X_log / libsize_log[:, None]

        # diffusion in log‑space
        diffused_log = _diffuse_weighted_average(
            X_norm_log,
            diff_op,
            n_iter=t,
            power=1,
            weight_decay=diff_weight_decay,
        )

        # low‑rank in log‑space
        lowrank_log = _lowrank_approximation(
            X_norm_log,
            n_components=lowrank_k,
            method=lowrank_method,
            random_state=random_state,
        )

        # weighting (same detection‑rate logic)
        var_low_log = np.var(lowrank_log, axis=0)
        var_diff_log = np.var(diffused_log, axis=0)
        var_weight_log = var_low_log / (var_low_log + var_diff_log + eps)

        weight_low_log = ((1.0 - detection_weight) * var_weight_log +
                          detection_weight * (1.0 - detection_rate))

        weight_low_log = weight_low_log[None, :]

        combined_log = lowrank_log * weight_low_log + diffused_log * (1.0 - weight_low_log)

        # row normalise
        row_sums_log = combined_log.sum(axis=1, keepdims=True)
        combined_norm_log = combined_log / np.maximum(row_sums_log, eps)

        # optional blending with original log‑normalised matrix
        if blend_alpha < 1.0:
            combined_norm_log = (
                blend_alpha * combined_norm_log
                + (1.0 - blend_alpha) * X_norm_log
            )

        # inverse log transform
        denoised_log = _invert_log_transform(combined_norm_log, libsize_log)

        # linear blend of the two count‑space reconstructions
        denoised = (1.0 - log_alpha) * denoised_primary + log_alpha * denoised_log
    else:
        denoised = denoised_primary

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # --------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)          # original per‑gene totals
        den_gene_sum = denoised.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        # Clip extreme factors (avoid inflating noise)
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
    # 1️⃣3️⃣  Enforce non‑negativity (numerical safety)
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Timing guard – stay within the 400 s budget
    # --------------------------------------------------------------
    elapsed = time.time() - start_time
    if elapsed > 400:
        raise RuntimeError(
            f"magic_denoise exceeded the 400 s budget (took {elapsed:.1f}s)."
        )
    if verbose:
        print(f"[magic_denoise] finished in {elapsed:.2f}s – returning matrix of shape {denoised.shape}")

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Return dense array (same shape as input)
    # --------------------------------------------------------------
    return denoised
