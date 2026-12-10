# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark – v3)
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
#  Helper functions
# --------------------------------------------------------------

def _select_hvg_dispersion(
    X_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑like highly variable gene selection based on mean‑dispersion.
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

    # z‑score within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # keep top n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
) -> np.ndarray:
    """
    Apply the diffusion operator `n_iter` times and return the *average* of the
    intermediate diffused states (excluding the initial matrix).  This reduces
    over‑smoothing compared with a single high‑power diffusion.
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
    This encourages very small values to shrink toward zero (helps Poisson loss).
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

    # cap components to the feasible maximum
    max_k = min(X.shape[0], X.shape[1]) - 1
    n_components = min(n_components, max_k)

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
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: int = 3,
    n_pca: Optional[int] = None,
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    # low‑rank (SVD) hyper‑parameters
    lowrank_k: int = 50,
    lowrank_weight: float = 0.3,
    diffusion_weight: float = 0.7,
    # post‑processing
    blend_alpha: float = 1.0,
    beta_shrink: float = 0.02,
    shrink_thresh: float = 0.8,
    scale_columns: bool = True,
    column_scale_clip: float = 10.0,
    sqrt_const: float = 0.5,
    transform: str = "sqrt",   # "sqrt" or "log"
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    diffusion pipeline with an exact inverse variance‑stabilising transform.
    The implementation respects the Poisson‑loss constraint while aiming to
    minimise the MSE (log1p‑normalised space).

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
        Relative contribution of the low‑rank and diffusion components.
        They are normalised internally so that their sum equals 1.

    blend_alpha : float ∈ [0, 1]
        Weight for blending the denoised matrix with the original
        (row‑normalised) matrix – helps avoid over‑smoothing.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values.

    scale_columns : bool
        If True, each gene is rescaled to match its original raw library‑size
        total (clipped by ``column_scale_clip``).  This often improves MSE.

    column_scale_clip : float
        Maximum absolute multiplicative factor applied during column scaling.

    sqrt_const : float
        Constant added inside the square‑root variance stabilisation
        (Anscombe‑like).  Ignored when ``transform="log"``.

    transform : {"sqrt", "log"}
        Choose the variance‑stabilising transform applied *before* graph construction.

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

    # Convert to dense float array (scprep works with both dense & sparse)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # sensible defaults – tuned for PBMC‑scale data
    if knn is None:
        knn = max(5, int(np.sqrt(n_cells)))
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)

    # ------------------------------------------------------------------
    # 1️⃣  Transform (sqrt or log) and library‑size normalisation
    # ------------------------------------------------------------------
    if transform == "sqrt":
        X_tr = np.sqrt(X_arr + sqrt_const)
        offset = sqrt_const          # needed for exact inverse
    elif transform == "log":
        X_tr = np.log1p(X_arr)
        offset = 0.0
    else:
        raise ValueError(f'Unsupported transform "{transform}". Use "sqrt" or "log".')

    # Row‑normalise in the transformed space (rows sum to 1)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_tr, rescale=1.0, return_library_size=True
    )   # libsize = sum of transformed values per cell

    # ------------------------------------------------------------------
    # 2️⃣  HVG selection (performed on the normalised transformed matrix)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]   # sub‑matrix used for graph construction

    # ------------------------------------------------------------------
    # 3️⃣  Build the cell‑cell graph (fast PCA internally)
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
    # 4️⃣  Diffuse the *full* normalised transformed matrix
    # ------------------------------------------------------------------
    if t > 0:
        diffused = _diffuse_average(X_norm, diff_op, t)
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 5️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm,
        n_components=lowrank_k,
        random_state=random_state,
    )

    # ------------------------------------------------------------------
    # 6️⃣  Combine diffusion and low‑rank components
    # ------------------------------------------------------------------
    total_w = lowrank_weight + diffusion_weight
    if total_w == 0:
        lw, dw = 0.0, 0.0
    else:
        lw = lowrank_weight / total_w
        dw = diffusion_weight / total_w

    combined = dw * diffused + lw * lowrank

    # ------------------------------------------------------------------
    # 7️⃣  Optional blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined = blend_alpha * combined + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Enforce row‑sum = 1 (numerical safety only)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 9️⃣  Inverse transform & restore per‑cell scaling
    # ------------------------------------------------------------------
    # Undo the library‑size normalisation (still in transformed space)
    X_back = combined_norm * libsize[:, None]   # shape (cells, genes)

    if transform == "sqrt":
        # exact inverse of sqrt(x + offset)  →  (X_back)² – offset
        denoised = np.square(X_back) - offset
    else:   # "log"
        denoised = np.expm1(X_back)

    # Clip any negative entries that may appear because of numerical noise
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🔟  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)            # original totals per gene
        den_gene_sum = denoised.sum(axis=0) + eps   # avoid division by zero
        scale_factors = raw_gene_sum / den_gene_sum
        # Clip extreme amplification / attenuation
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors   # broadcasting over rows

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Final safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
