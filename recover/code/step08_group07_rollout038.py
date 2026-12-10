# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark – v6)
# --------------------------------------------------------------
#  The implementation follows the reference pipeline but
#  incorporates the modifications described in the table above.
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
#  Helper functions (top‑level, no closures)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like HVG selection on a matrix that has already been
    library‑size normalised (rows sum to 1) in √‑space.
    Returns the column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # raw dispersion = variance / mean
    disp = gene_vars / (gene_means + eps)

    # Bin by log10(mean) and z‑score within each bin
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1     # 0‑based

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    # keep the top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    max_iter: int,
    weight_scheme: str = "exp",
    decay: float = 0.7,
) -> np.ndarray:
    """
    Perform weighted graph diffusion.
    Supported weighting schemes:
        * uniform – every step weight = 1
        * linear  – weight ∝ step index
        * exp     – weight = decay**(max_iter – step)
    """
    if max_iter <= 0:
        return data.copy()

    cur = data.copy()
    acc = np.zeros_like(data, dtype=np.float64)
    total_w = 0.0

    for i in range(1, max_iter + 1):
        cur = diff_op.dot(cur)       # one diffusion step
        if weight_scheme == "uniform":
            w = 1.0
        elif weight_scheme == "linear":
            w = float(i)
        elif weight_scheme == "exp":
            w = decay ** (max_iter - i)   # later steps higher weight
        else:
            w = 1.0
        acc += w * cur
        total_w += w

    return acc / max(total_w, 1e-12)


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
):
    """
    Truncated‑SVD low‑rank reconstruction of ``X``.
    Returns the approximation and the summed explained‑variance‑ratio.
    """
    if n_components <= 0:
        return X.copy(), 0.0

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
        n_iter=5,
    )
    low = svd.fit_transform(X)
    approx = svd.inverse_transform(low)

    # explained variance ratio (sum of retained components)
    var_ratio = float(np.sum(svd.explained_variance_ratio_)) if hasattr(svd, "explained_variance_ratio_") else 0.0

    # enforce non‑negativity (diffusion is non‑negative)
    approx = np.maximum(approx, 0.0)
    return approx, var_ratio


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 0.8,
) -> np.ndarray:
    """
    Shrink very small positive entries (0 < x < thresh) with
    x → x²/(x+β). Zeros stay zero. This drives spurious tiny values
    toward zero and improves the Poisson loss.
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


def _add_self_loop(diff_op: sp.spmatrix, self_weight: float = 0.1) -> sp.spmatrix:
    """
    Insert a lazy‑random‑walk self‑loop:   P' = (1‑w)·P + w·I .
    The rows of P already sum to 1, therefore P' is also row‑stochastic.
    """
    if self_weight <= 0.0:
        return diff_op
    n = diff_op.shape[0]
    I = sp.eye(n, dtype=diff_op.dtype, format="csr")
    return (1.0 - self_weight) * diff_op + self_weight * I


# --------------------------------------------------------------
#  Main denoising routine – v6
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: Optional[int] = None,
    n_pca: Optional[int] = None,
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    lowrank_k: Optional[int] = None,
    lowrank_weight: Optional[float] = None,
    diffusion_weight: Optional[float] = None,
    # diffusion weighting
    t_weight: str = "exp",
    diffusion_decay_weight: float = 0.8,
    # self‑loop (lazy random walk)
    self_loop: float = 0.1,
    # post‑processing
    blend_alpha: float = 0.95,
    beta_shrink: float = 0.01,
    shrink_thresh: float = 0.5,
    scale_columns: bool = True,
    column_scale_clip: float = 3.0,
    sqrt_const: float = 0.5,
    # graph construction
    knn_max: Optional[int] = None,
    decay: Optional[float] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline.  All arguments are optional; defaults are tuned for a
    PBMC‑scale dataset and respect the Poisson hard‑constraint
    (``poisson_norm`` ≥ 0.97) while aiming for a lower MSE than the
    reference implementation.
    """

    # ------------------------------------------------------------------
    # 0️⃣  Basic checks and defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    # sensible defaults (adjusted compared to v5)
    if knn is None:
        knn = max(10, int(0.02 * n_cells))          # slightly larger neighbourhood
    if t is None:
        t = 4                                         # one more diffusion step
    if decay is None:
        decay = 0.5                                   # graph kernel decay
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(2000, int(0.15 * n_genes))       # 2000 or 15 % of genes
    if n_pca is None:
        n_pca = min(50, n_hvg)                       # richer PCA for the graph
    if lowrank_k is None:
        lowrank_k = min(80, n_hvg)                   # more components than v5

    if verbose:
        print("[magic_denoise] params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, n_hvg={n_hvg}, lowrank_k={lowrank_k}")

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)   # shape (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # rows now sum to 1, libsize_sqrt = original row‑wise sum in √‑space

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection on the normalised √‑matrix
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # fallback – simple variance ranking
        if n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]   # data used to construct the cell‑cell graph

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (PCA is performed internally)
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
    diff_op = graph.diff_op                     # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Add a lazy self‑loop (helps preserve rare signals)
    # ------------------------------------------------------------------
    diff_op = _add_self_loop(diff_op, self_loop=self_loop)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised √‑matrix with weighting
    # ------------------------------------------------------------------
    diffused = _diffuse_weighted(
        X_norm,
        diff_op,
        max_iter=t,
        weight_scheme=t_weight,
        decay=diffusion_decay_weight,
    ) if t > 0 else X_norm.copy()

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank (Truncated‑SVD) approximation and variance ratio
    # ------------------------------------------------------------------
    lowrank, var_ratio = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 8️⃣  Determine component weights (diffusion dominates)
    # ------------------------------------------------------------------
    if lowrank_weight is None:
        # use the explained‑variance ratio but cap it to 0.30
        lowrank_weight = np.clip(var_ratio, 0.0, 0.30)
    else:
        lowrank_weight = float(lowrank_weight)

    if diffusion_weight is None:
        diffusion_weight = 1.0 - lowrank_weight
    else:
        diffusion_weight = float(diffusion_weight)

    # normalise to sum = 1 (guard against pathological values)
    total_w = lowrank_weight + diffusion_weight
    if total_w == 0.0:
        lowrank_weight = diffusion_weight = 0.0
    else:
        lowrank_weight /= total_w
        diffusion_weight /= total_w

    if verbose:
        print("[magic_denoise] component weights – lowrank:",
              f"{lowrank_weight:.3f}, diffusion: {diffusion_weight:.3f}")

    # ------------------------------------------------------------------
    # 9️⃣  Combine diffusion and low‑rank components
    # ------------------------------------------------------------------
    combined = diffusion_weight * diffused + lowrank_weight * lowrank

    # ------------------------------------------------------------------
    # 🔟  Row‑normalise again (required before inverse √‑transform)
    # ------------------------------------------------------------------
    combined_row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(combined_row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Inverse √‑transform and restore original √‑library size
    # ------------------------------------------------------------------
    denoised = np.square(combined_norm)                 # back to count‑like space (still √‑scaled)
    denoised = denoised * libsize_sqrt[:, None]        # broadcast row‑wise

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)               # original library per gene
        den_gene_sum = denoised.sum(axis=0)            # after denoising
        scale_factors = raw_gene_sum / (den_gene_sum + eps)

        # Clip extreme amplification / attenuation (default 0.5 … 3×)
        clip_val = max(column_scale_clip, 1e-12)
        scale_factors = np.clip(scale_factors,
                                1.0 / clip_val,
                                clip_val)
        denoised = denoised * scale_factors            # broadcasting over rows

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Re‑scale each cell to its original total count (helps MSE)
    # ------------------------------------------------------------------
    raw_libsize = X_arr.sum(axis=1)                     # original total counts per cell
    den_libsize = denoised.sum(axis=1) + 1e-12
    row_scale = raw_libsize / den_libsize
    # Clip extreme row scaling (0.5 … 2×) to keep stability
    row_scale = np.clip(row_scale, 0.5, 2.0)
    denoised = denoised * row_scale[:, None]

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # ------------------------------------------------------------------
    # 1️⃣7️⃣  Return dense array (same shape as the input)
    # ------------------------------------------------------------------
    return denoised
