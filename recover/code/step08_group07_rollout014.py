import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Optional


# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
    min_mean: float = 0.01,
) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene (HVG) selection on a
    library‑size‑normalised √‑matrix.
    Genes with mean < ``min_mean`` are ignored because they are
    essentially unexpressed.
    Returns the column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    valid = gene_means >= min_mean
    if np.count_nonzero(valid) <= n_hvg:
        # Not enough “expressed” genes → keep all
        return np.arange(X_norm.shape[1])

    gene_vars = np.var(X_norm, axis=0)

    # raw dispersion (variance / mean)
    disp = gene_vars / (gene_means + eps)

    # bin genes by log10(mean) to obtain a robust z‑score
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = (bin_idx == i) & valid
        if not np.any(mask):
            continue
        cur = disp[mask]
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    # keep top n_hvg genes (ignore those that were filtered out)
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    max_iter: int,
    weight_scheme: str = "exp",
    decay: float = 0.6,
) -> np.ndarray:
    """
    Graph diffusion with a weighted average of the intermediate states.
    Supported schemes:
        - 'uniform' : equal weight for each step
        - 'linear'  : weight ∝ step index
        - 'exp'     : w_i = decay**(max_iter‑i) (later steps larger)
    """
    if max_iter <= 0:
        return data.copy()

    cur = data.copy()
    acc = np.zeros_like(data, dtype=np.float64)
    total_w = 0.0

    for i in range(1, max_iter + 1):
        cur = diff_op.dot(cur)  # one diffusion step
        if weight_scheme == "uniform":
            w = 1.0
        elif weight_scheme == "linear":
            w = float(i)
        elif weight_scheme == "exp":
            w = decay ** (max_iter - i)
        else:
            w = 1.0
        acc += w * cur
        total_w += w

    return acc / max(total_w, 1e-12)


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> tuple[np.ndarray, float]:
    """
    Truncated‑SVD low‑rank reconstruction.
    Returns the approximation and the fraction of variance explained
    (sum of explained‑variance‑ratio of retained components).
    """
    if n_components <= 0:
        return X.copy(), 0.0

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
        n_iter=7,
    )
    low = svd.fit_transform(X)
    approx = svd.inverse_transform(low)

    var_ratio = float(np.sum(svd.explained_variance_ratio_)) if hasattr(svd, "explained_variance_ratio_") else 0.0
    approx = np.maximum(approx, 0.0)

    return approx, var_ratio


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 0.8,
) -> np.ndarray:
    """
    Shrink very small positive entries (0 < x < ``thresh``) with
    x → x²/(x+β).  Zeros stay zero.  This drives tiny spurious values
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


# ----------------------------------------------------------------------
# Main denoising routine – improved version (v6)
# ----------------------------------------------------------------------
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
    lowrank_k: int = 100,
    lowrank_weight_cap: float = 0.35,   # max weight contributed by low‑rank term
    # diffusion weighting
    t_weight: str = "exp",
    diffusion_decay_weight: float = 0.6,
    # post‑processing
    blend_alpha: float = 0.85,          # how much of the diffused signal to keep
    beta_shrink: float = 0.03,
    shrink_thresh: float = 0.8,
    scale_columns: bool = True,
    column_scale_clip: float = 1.8,
    sqrt_const: float = 0.5,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    pipeline.  The defaults target the PBMC benchmark, strive for a
    lower MSE than the reference implementation and respect the Poisson
    hard‑constraint (``poisson_norm`` ≥ 0.97).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks, defaults, RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    # sensible defaults -------------------------------------------------
    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 3
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(2000, int(0.15 * n_genes))
    if n_pca is None:
        n_pca = min(60, n_hvg)

    if verbose:
        print("[magic_denoise] parameters:",
              f"knn={knn}, t={t}, n_pca={n_pca}, n_hvg={n_hvg}, lowrank_k={lowrank_k}")

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)  # (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1, keepdims=True)          # row sums in √‑space
    X_norm = X_sqrt / np.maximum(libsize_sqrt, 1e-12)         # rows sum to 1

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection on the normalised √‑matrix
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg, min_mean=0.01)
    else:  # simple variance ranking fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]   # matrix used for graph construction

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (internally computes a PCA if needed)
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
    # 5️⃣  Diffuse the *full* normalised √‑matrix with weighting
    # ------------------------------------------------------------------
    diffused = (
        _diffuse_weighted(
            X_norm,
            diff_op,
            max_iter=t,
            weight_scheme=t_weight,
            decay=diffusion_decay_weight,
        )
        if t > 0
        else X_norm.copy()
    )

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank (Truncated‑SVD) approximation **of the diffused matrix**
    # ------------------------------------------------------------------
    lowrank, var_ratio = _lowrank_approximation(
        diffused,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Determine component weights (diffusion vs low‑rank)
    # ------------------------------------------------------------------
    # Low‑rank weight is the explained variance ratio, capped by
    # ``lowrank_weight_cap`` so diffusion always dominates.
    lowrank_weight = np.clip(var_ratio, 0.0, lowrank_weight_cap)
    diffusion_weight = 1.0 - lowrank_weight

    # Normalise to sum = 1 (guard against numerical issues)
    total_w = lowrank_weight + diffusion_weight
    if total_w > 0:
        lowrank_weight /= total_w
        diffusion_weight /= total_w
    else:
        lowrank_weight = diffusion_weight = 0.0

    if verbose:
        print("[magic_denoise] component weights – lowrank:",
              f"{lowrank_weight:.3f}, diffusion: {diffusion_weight:.3f}")

    # ------------------------------------------------------------------
    # 8️⃣  Combine diffusion and low‑rank components
    # ------------------------------------------------------------------
    combined = diffusion_weight * diffused + lowrank_weight * lowrank

    # ------------------------------------------------------------------
    # 9️⃣  Row‑normalise again (required before inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 🔟   Optional blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse √‑transform and restore original library sizes
    # ------------------------------------------------------------------
    denoised = np.square(combined_norm)                     # back to count‑like space
    denoised = denoised * libsize_sqrt                     # broadcast row‑wise

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Gene‑wise rescaling to preserve original gene totals (optional)
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)                    # original library per gene
        den_gene_sum = denoised.sum(axis=0)                 # after denoising
        scale_factors = raw_gene_sum / (den_gene_sum + eps)

        # Clip extreme amplification / attenuation (default 0.5 … 2× → 1/clip … clip)
        clip_val = max(column_scale_clip, 1e-12)
        scale_factors = np.clip(scale_factors, 1.0 / clip_val, clip_val)

        denoised = denoised * scale_factors                 # broadcasting over rows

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
