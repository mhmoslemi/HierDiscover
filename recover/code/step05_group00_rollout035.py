# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC benchmark – v3)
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
#  Helper functions (top‑level, no closures)
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion.
    Returns column indices of the selected genes.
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
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_power(data: np.ndarray, diff_op: sp.spmatrix, t: int) -> np.ndarray:
    """
    Apply the diffusion operator `t` times (i.e. compute diff_op^t · data).
    This is the classic MAGIC diffusion (no averaging over intermediate states).
    """
    if t <= 0:
        return data.copy()
    cur = data
    for _ in range(t):
        cur = diff_op.dot(cur)
    return cur


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Low‑rank reconstruction using TruncatedSVD.
    The reconstruction is forced to be non‑negative (negative values are set to 0)
    because downstream steps assume non‑negative data.
    """
    if n_components <= 0:
        return X.copy()
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
        n_iter=5,
    )
    low = svd.fit_transform(X)
    approx = svd.inverse_transform(low)
    # Clip negatives – they are artefacts of the linear reconstruction
    np.maximum(approx, 0, out=approx)
    return approx


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """
    For 0 < x < thresh apply the shrinkage  x → x²/(x+β) .  Zeros stay zero.
    This pushes tiny positive values toward zero (helps Poisson loss).
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    if np.any(small_mask):
        x_small = X[small_mask]
        out[small_mask] = (x_small * x_small) / (x_small + beta)

    if np.any(large_mask):
        out[large_mask] = X[large_mask]

    return out


def _hard_zero_threshold(
    X: np.ndarray,
    zero_thresh: float,
) -> np.ndarray:
    """
    Set all entries < zero_thresh to exactly 0.  Useful after the inverse
    Anscombe transform where many true zeros become tiny positive numbers.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    X[X < zero_thresh] = 0.0
    return X


# --------------------------------------------------------------
#  Main denoising routine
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
    lowrank_k: int = 80,
    lowrank_weight: float = 0.2,
    diffusion_weight: float = 0.8,
    # post‑processing
    blend_alpha: float = 0.9,
    beta_shrink: float = 0.08,
    shrink_thresh: float = 0.5,
    zero_thresh: float = 0.5,
    scale_columns: bool = True,
    column_scale_clip: float = 5.0,
    sqrt_const: float = 0.375,               # Anscombe constant (3/8)
    min_cells_expressed: int = 3,            # filter out extremely rare genes
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style diffusion
    pipeline that incorporates a variance‑stabilising Anscombe transform,
    direct diffusion, a non‑negative low‑rank reconstruction and aggressive
    small‑value shrinkage / hard‑thresholding.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Control graph construction and diffusion (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used to build the graph.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        HVG selection strategy – mean‑dispersion (default) or plain variance.

    lowrank_k : int
        Number of SVD components for the low‑rank reconstruction.

    lowrank_weight, diffusion_weight : float
        Relative contributions of the low‑rank and diffusion components.
        They are internally normalised to sum to 1.

    blend_alpha : float ∈ [0, 1]
        Blending weight with the original normalised matrix (helps avoid
        over‑smoothing).  ``1.0`` → no blending.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small positive values.

    zero_thresh : float
        Hard‑threshold below which values are set to exactly zero after the
        inverse‑Anscombe step.

    scale_columns : bool
        If True, each gene is rescaled to match its original raw library‑size
        total (clipped by ``column_scale_clip``).  This often improves MSE.

    column_scale_clip : float
        Maximum absolute multiplicative factor applied during column scaling.

    sqrt_const : float
        Constant added inside the variance‑stabilising square‑root
        (Anscombe transform).  ``3/8 ≈ 0.375`` works well for Poisson data.

    min_cells_expressed : int
        Genes expressed in fewer than this many cells are forced to zero after
        denoising – they are virtually pure noise.

    verbose : bool
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative float matrix – the denoised “counts”.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks, defaults, RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    # sensible defaults based on data size
    if knn is None:
        knn = max(10, int(0.01 * n_cells))
    if t is None:
        t = 2                       # direct diffusion (2 steps works well)
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)

    # Normalise weight sum
    total_w = lowrank_weight + diffusion_weight
    if total_w == 0:
        lowrank_weight = diffusion_weight = 0.0
    else:
        lowrank_weight /= total_w
        diffusion_weight /= total_w

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print(
            "[magic_denoise] hyper‑params → knn:", knn,
            "t:", t, "n_pca:", n_pca, "decay:", decay,
            "n_hvg:", n_hvg, "lowrank_k:", lowrank_k,
            "lowrank_w:", lowrank_weight, "diff_w:", diffusion_weight,
        )

    # ------------------------------------------------------------------
    # 1️⃣  Anscombe‑style variance‑stabilising transform ( √(x + 3/8) )
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation **in the √‑space** (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )   # X_norm rows sum to 1, libsize_sqrt = row sums of X_sqrt

    # ------------------------------------------------------------------
    # 3️⃣  Gene filtering – drop extremely rare genes (optional)
    # ------------------------------------------------------------------
    if min_cells_expressed > 0:
        expr_counts = (X_arr > 0).sum(axis=0)
        rare_genes_mask = expr_counts < min_cells_expressed
    else:
        rare_genes_mask = np.zeros(n_genes, dtype=bool)

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection on the normalised √‑matrix (ignoring rare genes)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    # Remove any rare genes that may have slipped into the HVG list
    hvgs = hvgs[~rare_genes_mask[hvgs]]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes (after rare‑gene filter)")

    X_graph = X_norm[:, hvgs]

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
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised √‑matrix (direct power diffusion)
    # ------------------------------------------------------------------
    if t > 0:
        diffused = _diffuse_power(X_norm, diff_op, t)
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 8️⃣  Combine diffusion and low‑rank components
    # ------------------------------------------------------------------
    combined = diffusion_weight * diffused + lowrank_weight * lowrank

    # ------------------------------------------------------------------
    # 9️⃣  Row‑normalise again (required for the inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 🔟  Optional blending with the *original* normalised √‑matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse Anscombe transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    # At this point rows sum to 1 in √‑space.
    denoised = np.square(combined_norm)               # (√‑space)² ≈ counts
    denoised = denoised * libsize_sqrt[:, None]      # broadcast to rows

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)               # original totals per gene
        den_gene_sum = denoised.sum(axis=0)            # totals after denoising
        scale_factors = np.ones(n_genes, dtype=np.float64)

        nonzero_mask = den_gene_sum > eps
        scale_factors[nonzero_mask] = (
            raw_gene_sum[nonzero_mask] /
            (den_gene_sum[nonzero_mask] + eps)
        )
        # Clip extreme amplification / attenuation
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors   # broadcasting over rows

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
    # 1️⃣4️⃣  Hard zero‑threshold (remove spurious tiny positives)
    # ------------------------------------------------------------------
    if zero_thresh > 0:
        denoised = _hard_zero_threshold(denoised, zero_thresh)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Force rare genes to exactly zero (they were filtered earlier)
    # ------------------------------------------------------------------
    if np.any(rare_genes_mask):
        denoised[:, rare_genes_mask] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape", denoised.shape)

    # ------------------------------------------------------------------
    # 1️⃣7️⃣  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
