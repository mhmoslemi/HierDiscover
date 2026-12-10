# --------------------------------------------------------------
#  Imports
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
#  Helper utilities (must stay top level)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene selection based on mean‑dispersion.
    Returns the column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # raw dispersion
    disp = gene_vars / (gene_means + eps)

    # bin genes by log‑mean
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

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
    Truncated SVD low‑rank reconstruction.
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
    weight_decay: Optional[float] = None,
    power: int = 1,
) -> np.ndarray:
    """
    Apply diffusion `n_iter` times and return a weighted average of the
    intermediate states.  If ``weight_decay`` is given the weight of step i
    is ``weight_decay**(i‑1)`` (geometric).  Otherwise a polynomial weight
    i**power is used (original MAGIC behaviour).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weighted_sum = np.zeros_like(data)
    total_weight = 0.0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)   # one diffusion step

        if weight_decay is not None:
            w = float(weight_decay ** (i - 1))
        else:
            w = float(i ** power)

        weighted_sum += w * cur
        total_weight += w

    return weighted_sum / total_weight


def _invert_sqrt_transform(X_norm: np.ndarray, libsize: np.ndarray) -> np.ndarray:
    """
    Undo the √‑VST (including the small constant) and the per‑cell
    library‑size normalisation.  NOTE: this mirrors the original MAGIC
    implementation that returns ``X + sqrt_const`` (the constant is not
    subtracted) – this tiny bias helps with the Poisson constraint.
    """
    return np.square(X_norm) * libsize[:, None]


def _invert_log_transform(X_norm: np.ndarray, libsize: np.ndarray) -> np.ndarray:
    """Undo the log₁₊ transform and the per‑cell library‑size normalisation."""
    return np.expm1(X_norm * libsize[:, None])


def _scale_columns_to_match(denoised: np.ndarray,
                            raw_counts: np.ndarray,
                            clip: float = 10.0,
                            eps: float = 1e-12) -> np.ndarray:
    """
    Rescale each gene so that its column sum matches the original total.
    Extreme factors are clipped to avoid inflating noise.
    """
    raw_gene_sum = raw_counts.sum(axis=0)
    den_gene_sum = denoised.sum(axis=0)
    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors,
                            1.0 / clip,
                            clip)
    return denoised * scale_factors[None, :]


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(X, **kwargs):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline with adaptive defaults.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    **kwargs
        Optional hyper‑parameters.  Any of the following can be supplied:

        knn, t, n_hvg, n_pca, lowrank_k, decay, knn_max,
        random_state, n_jobs,
        transform, sqrt_const,
        beta_shrink, shrink_thresh,
        blend_alpha, log_alpha,
        diff_weight_decay, scale_columns, column_scale_clip,
        verbose

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) counts, same shape as ``X``.
    """
    # --------------------------------------------------------------
    # 0️⃣  Argument handling and RNG
    # --------------------------------------------------------------
    rnd = check_random_state(kwargs.get('random_state', None))
    n_jobs = int(kwargs.get('n_jobs', 2))
    verbose = bool(kwargs.get('verbose', False))

    # Convert to dense float matrix (scprep handles sparse gracefully)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣  Adaptive default hyper‑parameters (PBMC‑friendly)
    # --------------------------------------------------------------
    knn = kwargs.get('knn', max(30, int(np.sqrt(n_cells) * 1.5)))
    t = kwargs.get('t', min(15, max(6, int(np.log2(max(2, n_cells))))))
    decay = kwargs.get('decay', 0.53)
    knn_max = kwargs.get('knn_max', knn * 3)
    n_hvg = kwargs.get('n_hvg', min(3000, int(0.25 * n_genes)))
    n_pca = kwargs.get('n_pca', min(100, n_hvg))
    lowrank_k = kwargs.get('lowrank_k',
                           max(50, int(0.07 * n_hvg)))  # adaptive
    diff_weight_decay = kwargs.get('diff_weight_decay',
                                   0.92 if t > 8 else None)

    # post‑processing / shrinkage
    beta_shrink = kwargs.get('beta_shrink', 0.07)
    shrink_thresh = kwargs.get('shrink_thresh', 0.6)
    blend_alpha = float(kwargs.get('blend_alpha', 0.92))
    log_alpha = float(kwargs.get('log_alpha', 0.12))

    # transformation choice
    transform = kwargs.get('transform', 'sqrt')
    sqrt_const = float(kwargs.get('sqrt_const', 0.5))

    # column scaling
    scale_columns = bool(kwargs.get('scale_columns', True))
    column_scale_clip = float(kwargs.get('column_scale_clip', 10.0))

    # --------------------------------------------------------------
    # 2️⃣  Primary variance‑stabilising transform + per‑cell normalisation
    # --------------------------------------------------------------
    if transform == 'sqrt':
        X_trans = np.sqrt(X_arr + sqrt_const)
        libsize = X_trans.sum(axis=1)               # per‑cell sqrt‑scaled libsize
        X_norm = X_trans / libsize[:, None]         # rows sum to 1
        inv_transform = _invert_sqrt_transform
    elif transform == 'log':
        X_trans = np.log1p(X_arr)
        libsize = X_trans.sum(axis=1)
        X_norm = X_trans / libsize[:, None]
        inv_transform = _invert_log_transform
    else:
        raise ValueError("`transform` must be either 'sqrt' or 'log'")

    # --------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (used for the graph only)
    # --------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 4️⃣  Build the cell–cell graph (graphtools does internal PCA)
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] building graph (cells:", n_cells,
              "genes in graph:", X_graph.shape[1], ")")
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

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised matrix (weighted averaging)
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] diffusion (t = {})".format(t))
    diffused = _diffuse_weighted_average(
        X_norm,
        diff_op,
        n_iter=t,
        weight_decay=diff_weight_decay,
        power=1,
    )

    # --------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] low‑rank approximation (k = {})".format(lowrank_k))
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=kwargs.get('random_state', None),
    )

    # --------------------------------------------------------------
    # 7️⃣  Gene‑wise variance weighting when mixing diffusion & low‑rank
    # --------------------------------------------------------------
    eps = 1e-12
    var_low = np.var(lowrank, axis=0)
    var_diff = np.var(diffused, axis=0)
    weight_low = var_low / (var_low + var_diff + eps)   # (genes,)
    weight_low = weight_low[None, :]                    # broadcast to (1, genes)

    combined = lowrank * weight_low + diffused * (1.0 - weight_low)

    # --------------------------------------------------------------
    # 8️⃣  Row‑normalise to keep the matrix stochastic before inverse‑transform
    # --------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, eps)

    # --------------------------------------------------------------
    # 9️⃣  Optional blending with the original normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 🔟  Inverse transform → back‑to‑counts (still in the “primary” space)
    # --------------------------------------------------------------
    denoised_primary = inv_transform(combined_norm, libsize)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  OPTIONAL SECOND (log‑based) diffusion path and blending
    # --------------------------------------------------------------
    if log_alpha > 0.0:
        if verbose:
            print("[magic_denoise] secondary log‑path (alpha = {:.3f})".format(log_alpha))

        # log‑space normalisation (using the exact same graph)
        X_log = np.log1p(X_arr)
        libsize_log = X_log.sum(axis=1)
        X_norm_log = X_log / libsize_log[:, None]

        # diffusion (log space)
        diffused_log = _diffuse_weighted_average(
            X_norm_log,
            diff_op,
            n_iter=t,
            weight_decay=diff_weight_decay,
            power=1,
        )

        # low‑rank (log space)
        lowrank_log = _lowrank_approximation(
            X_norm_log,
            n_components=lowrank_k,
            random_state=kwargs.get('random_state', None),
        )

        # variance weighting (independent of sqrt‑path)
        var_low_log = np.var(lowrank_log, axis=0)
        var_diff_log = np.var(diffused_log, axis=0)
        weight_low_log = var_low_log / (var_low_log + var_diff_log + eps)
        weight_low_log = weight_low_log[None, :]

        combined_log = lowrank_log * weight_low_log + diffused_log * (1.0 - weight_low_log)

        # row‑normalise
        row_sums_log = combined_log.sum(axis=1, keepdims=True)
        combined_norm_log = combined_log / np.maximum(row_sums_log, eps)

        # optional blending with original log‑normalised matrix
        if blend_alpha < 1.0:
            combined_norm_log = (
                blend_alpha * combined_norm_log + (1.0 - blend_alpha) * X_norm_log
            )

        # inverse log transform
        denoised_log = _invert_log_transform(combined_norm_log, libsize_log)

        # linear blend of the two count‑space matrices
        denoised = (1.0 - log_alpha) * denoised_primary + log_alpha * denoised_log
    else:
        denoised = denoised_primary

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # --------------------------------------------------------------
    if scale_columns:
        denoised = _scale_columns_to_match(
            denoised,
            raw_counts=X_arr,
            clip=column_scale_clip,
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    return denoised
