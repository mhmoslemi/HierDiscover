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
#  Helper functions (unchanged except where noted)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on
    mean‑dispersion. Returns the column indices of the selected genes.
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


def _compute_norm_dispersion(
    X_norm: np.ndarray,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Compute the normalised dispersion (same algorithm as in
    `_select_hvg_dispersion`) for *all* genes.  Returned array has shape
    (n_genes,) and can be turned into a gene‑wise weight.
    """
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
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    return norm_disp


def _diffuse_average(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
) -> np.ndarray:
    """
    Apply the diffusion operator `diff_op` `n_iter` times and return
    the *average* of the intermediate diffused states (excluding the
    initial matrix).  Averaging reduces over‑smoothing compared with a
    single high‑power diffusion.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = np.zeros_like(data)

    for _ in range(n_iter):
        cur = diff_op.dot(cur)          # one diffusion step
        acc += cur

    return acc / n_iter                # average of the t states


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
        algorithm='randomized',
        n_iter=5,
    )
    low = svd.fit_transform(X)
    approx = svd.inverse_transform(low)
    return approx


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
    graph_metric: str = "cosine",          # NEW: use cosine distances
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    # low‑rank (SVD) hyper‑parameters
    lowrank_k: Optional[int] = None,
    # post‑processing
    blend_alpha: float = 0.95,             # NEW: give a bit more raw signal
    beta_shrink: float = 0.015,
    shrink_thresh: float = 0.6,
    scale_columns: bool = True,
    column_scale_clip: float = 1.5,        # NEW: tighter clipping
    gene_weight_clip: float = 3.0,         # NEW: cap gene‑wise weights
    sqrt_const: float = 0.375,             # 3/8 – generalized Anscombe
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.  The default parameters are tuned for the PBMC
    benchmark: they preserve the Poisson normalisation (≥ 0.97) while
    typically achieving a lower MSE than magic‑v4.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs, graph_metric :
        Parameters that control the cell‑cell graph (see ``graphtools.Graph``).

    n_hvg, hvg_method :
        HVG selection – number of genes and method (only ``"disp"`` is
        currently supported).

    lowrank_k :
        Number of SVD components for the low‑rank reconstruction.

    blend_alpha :
        Weight used when blending the denoised matrix with the original
        (row‑normalised) matrix – helps avoid over‑smoothing.
        ``1.0`` → no blending, ``0.0`` → pure raw data.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of very small positive
        values (improves Poisson loss).

    scale_columns, column_scale_clip :
        Rescale each gene to preserve its original total count.  The
        scaling factor is clipped to ``[1/clip, clip]`` to avoid extreme
        amplification.

    gene_weight_clip :
        Upper/lower bound for the dispersion‑based gene weights used when
        constructing the graph.

    sqrt_const :
        Constant added inside the square‑root variance‑stabilising
        transform (classical Anscombe constant = 3/8).

    verbose :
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

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)   # dense view
    n_cells, n_genes = X_arr.shape

    # sensible defaults that work for a few‑thousand‑cell PBMC set
    if knn is None:
        knn = max(15, int(0.015 * n_cells))          # a bit more neighbours
    if t is None:
        t = 3                                         # diffusion time (average over 3 steps)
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
              "metric:", graph_metric)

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
    )   # rows sum to 1, libsize_sqrt = original row sums in sqrt‑space

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (still on the normalised √‑matrix)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # fallback – plain variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    # ------------------------------------------------------------------
    # 4️⃣  Gene‑wise dispersion weighting for the graph construction
    # ------------------------------------------------------------------
    # Compute normalised dispersion for *all* genes once.
    norm_disp_all = _compute_norm_dispersion(X_norm)

    # Turn dispersion into a positive weight.  Exponential puts high‑dispersion
    # genes > 1, low‑dispersion genes < 1, but we clip to avoid extremes.
    gene_weights = np.exp(norm_disp_all)
    gene_weights = np.clip(gene_weights, 0.5, gene_weight_clip)

    # Apply the weight only to the HVG subset that will be used to build the graph.
    X_graph = X_norm[:, hvgs] * gene_weights[hvgs][None, :]

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (fast PCA internally)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        metric=graph_metric,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op          # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised √‑matrix (multi‑step average)
    # ------------------------------------------------------------------
    diffused = _diffuse_average(X_norm, diff_op, t) if t > 0 else X_norm.copy()

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 8️⃣  Analytic optimal blending of diffusion & low‑rank components
    # ------------------------------------------------------------------
    # Solve   min_w || w*diffused + (1‑w)*lowrank – X_norm ||_F²
    diff = diffused - lowrank
    resid = X_norm - lowrank
    num = np.sum(diff * resid)               # <diff, resid>
    den = np.sum(diff * diff) + 1e-12        # ||diff||_F²
    w_opt = np.clip(num / den, 0.0, 1.0)

    combined = w_opt * diffused + (1.0 - w_opt) * lowrank

    # ------------------------------------------------------------------
    # 9️⃣  Row‑normalise again (required for the inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 🔟  Optional blending with the *raw* normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        # blending after row normalisation, mirroring the original MAGIC
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    denoised = np.square(combined_norm)               # (√‑space)² ≈ counts
    denoised = denoised * libsize_sqrt[:, None]       # restore original library size in √‑space

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)          # original totals per gene
        den_gene_sum = denoised.sum(axis=0)       # totals after denoising
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        # Clip extreme amplification / attenuation
        low_clip = 1.0 / max(column_scale_clip, 1e-12)
        high_clip = column_scale_clip
        scale_factors = np.clip(scale_factors, low_clip, high_clip)
        denoised = denoised * scale_factors      # broadcasting over rows

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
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

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
