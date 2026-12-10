# --------------------------------------------------------------
#  magic‑v5 – improved MAGIC‑style denoiser for PBMC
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
#  Helper functions (unchanged apart from doc‑strings)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion.
    Returns the column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    disp = gene_vars / (gene_means + eps)

    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1   # 0‑based

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
) -> np.ndarray:
    """
    Classical MAGIC diffusion: apply the diffusion operator `diff_op`
    `n_iter` times and return the *average* of the intermediate states.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = np.zeros_like(data)

    for _ in range(n_iter):
        cur = diff_op.dot(cur)          # one diffusion step
        acc += cur

    return acc / n_iter                # uniform average


def _weighted_diffuse_average(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
    weight_decay: float = 1.0,
) -> np.ndarray:
    """
    Weighted version of ``_diffuse_average``.
    ``weight_decay`` controls the shape of the weighting scheme:
        * 1.0 → uniform weights (identical to ``_diffuse_average``)
        * <1.0 → exponential decay – early diffusion steps receive more weight.
    """
    if n_iter <= 0:
        return data

    # Build the weight vector.
    if weight_decay == 1.0:
        weights = np.full(n_iter, 1.0 / n_iter, dtype=np.float64)
    else:
        raw = np.array([weight_decay ** i for i in range(n_iter)], dtype=np.float64)
        weights = raw / raw.sum()

    cur = data.copy()
    acc = np.zeros_like(data)

    for i in range(n_iter):
        cur = diff_op.dot(cur)
        acc += weights[i] * cur

    return acc


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """
    For 0 < x < thresh apply x → x²/(x+β); zeros stay zero.
    This encourages very small values to shrink toward zero – a
    transformation that is beneficial for the Poisson loss.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[large_mask] = X[large_mask]

    return out


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Return a low‑rank reconstruction of X using TruncatedSVD.
    Works on dense matrices; the output has the same shape as X.
    """
    if n_components <= 0:
        return X.copy()
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
        n_iter=7,
    )
    low = svd.fit_transform(X)
    approx = svd.inverse_transform(low)
    return approx


def _inverse_sqrt_transform(
    X_norm: np.ndarray,
    libsize_sqrt: np.ndarray,
    const: float,
) -> np.ndarray:
    """
    Inverse of the sqrt‑Anscombe variance‑stabilising transform.
    ``X_norm`` holds the normalised √‑values (rows sum to 1).
    The function returns an estimate of the original raw counts
    (non‑negative float matrix).
    """
    # Re‑scale to √‑space
    sqrt_est = X_norm * libsize_sqrt[:, None]          # (n_cells, n_genes)
    # Undo the sqrt (and remove the added constant)
    counts_est = np.square(sqrt_est) - const
    np.maximum(counts_est, 0, out=counts_est)          # enforce non‑negativity
    return counts_est


# --------------------------------------------------------------
#  Main denoising routine – magic‑v5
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
    hvg_method: str = "disp",
    # low‑rank (SVD) hyper‑parameters
    lowrank_k: Optional[int] = None,
    # diffusion weighting (optional)
    diffuse_weight_decay: float = 1.0,
    # post‑processing
    blend_alpha: float = 0.93,
    beta_shrink: float = 0.012,
    shrink_thresh: float = 0.8,
    scale_columns: bool = True,
    column_scale_clip: float = 1.5,
    sqrt_const: float = 0.375,           # 3/8 – generalized Anscombe
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    diffusion pipeline.  The implementation corrects the inverse
    sqrt‑transform, adds an optional weighted diffusion, and tightens
    post‑processing to improve both the Poisson‑likelihood and the MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph construction / diffusion parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used to build the graph.
        ``None`` → ``min(4000, 0.3·n_genes)``.

    hvg_method : {"disp", "var"}
        HVG selection strategy – mean‑dispersion (default) or plain variance.

    lowrank_k : int or None
        Number of SVD components for the low‑rank reconstruction.
        ``None`` → ``min(120, n_hvg // 2)``.

    diffuse_weight_decay : float ≥ 0
        Exponential decay applied to the diffusion‑step weights.
        ``1.0`` → uniform averaging (original MAGIC).  Smaller values give
        more weight to early diffusion steps.

    blend_alpha : float ∈ [0, 1]
        Weight used when blending the denoised matrix with the original
        (row‑normalised) matrix – helps avoid over‑smoothing.
        ``1.0`` → no blending, ``0`` → pure raw data.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small positive
        values (improves Poisson loss).

    scale_columns : bool
        If True, each gene is rescaled to match its original raw library‑size
        total (clipped by ``column_scale_clip``).

    column_scale_clip : float
        Maximum absolute multiplicative factor applied during column scaling.

    sqrt_const : float
        Constant added inside the square‑root variance‑stabilising transform.
        ``0.375`` (3/8) is the classical Anscombe constant.

    verbose : bool
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative float matrix – the denoised “counts”.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float – scprep will handle sparse inputs efficiently.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # --- sensible defaults for a typical PBMC set --------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))
    if t is None:
        t = 4                     # a little more diffusion than v4
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)
    if lowrank_k is None:
        lowrank_k = min(120, max(10, n_hvg // 2))

    if verbose:
        print("[magic_denoise] params – knn:", knn,
              "t:", t, "n_pca:", n_pca,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k,
              "diffuse_weight_decay:", diffuse_weight_decay)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (generalised Anscombe)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (rows → 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # rows sum to 1, libsize_sqrt = row sums of X_sqrt

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection on the normalised √‑matrix
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # plain variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (fast PCA internally)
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
    diff_op = graph.diff_op          # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised √‑matrix (multi‑step average)
    # ------------------------------------------------------------------
    if diffuse_weight_decay == 1.0:
        diffused = _diffuse_average(X_norm, diff_op, t) if t > 0 else X_norm.copy()
    else:
        diffused = _weighted_diffuse_average(
            X_norm,
            diff_op,
            t,
            weight_decay=diffuse_weight_decay,
        ) if t > 0 else X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Data‑driven weighting of diffusion vs low‑rank component
    # ------------------------------------------------------------------
    err_diff = np.linalg.norm(diffused - X_norm, ord="fro")
    err_low = np.linalg.norm(lowrank - X_norm, ord="fro")
    total_err = err_diff + err_low + 1e-12
    diffusion_weight = err_low / total_err
    lowrank_weight = err_diff / total_err

    combined = diffusion_weight * diffused + lowrank_weight * lowrank

    # ------------------------------------------------------------------
    # 8️⃣  Row‑normalise again (required for the inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 9️⃣  Optional blending with the *raw* normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    denoised = _inverse_sqrt_transform(combined_norm, libsize_sqrt, sqrt_const)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)          # original totals per gene
        den_gene_sum = denoised.sum(axis=0)       # totals after denoising
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        # Clip extreme amplification / attenuation
        max_factor = max(column_scale_clip, 1e-12)
        scale_factors = np.clip(
            scale_factors,
            1.0 / max_factor,
            max_factor,
        )
        denoised = denoised * scale_factors      # broadcasting over rows

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
