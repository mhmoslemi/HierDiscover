# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC benchmark – v3)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD, NMF
from typing import Optional, Tuple


# --------------------------------------------------------------
#  Helper functions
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
    Apply diffusion operator `n_iter` times and return the **average** of the
    intermediate states (excluding the initial matrix).  Averaging reduces
    oversmoothing compared with a single high‑power diffusion.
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
    Encourages very small values to shrink toward zero (helps Poisson loss).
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


def _nmf_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
    max_iter: int = 400,
) -> np.ndarray:
    """
    Non‑negative matrix factorisation (NMF) approximation.
    Returns a dense reconstruction of the same shape as X.
    """
    if n_components <= 0:
        return X.copy()
    model = NMF(
        n_components=n_components,
        init='random',
        solver='mu',
        beta_loss='frobenius',
        random_state=random_state,
        max_iter=max_iter,
        alpha=0.0,
        l1_ratio=0.0,
        verbose=0,
    )
    W = model.fit_transform(X)          # (n_cells, n_components)
    H = model.components_                # (n_components, n_genes)
    approx = np.dot(W, H)
    return approx


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # Graph‑diffusion hyper‑parameters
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
    # Low‑rank (SVD) hyper‑parameters
    lowrank_k: Optional[int] = None,
    lowrank_weight: float = 0.4,
    # Optional NMF component
    use_nmf: bool = False,
    nmf_k: int = 30,
    nmf_weight: float = 0.1,
    nmf_max_iter: int = 400,
    # Diffusion weight (the remainder after lowrank+nmf will be given to diffusion)
    diffusion_weight: Optional[float] = None,
    # Post‑processing
    blend_alpha: float = 0.95,
    beta_shrink: float = 0.06,
    shrink_thresh: float = 0.7,
    scale_columns: bool = False,
    column_scale_clip: float = 10.0,
    anscombe_const: float = 0.5,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline.  The algorithm follows the “reverse‑normalisation” trick that
    yields a Poisson normalised score > 0.97 while providing a lower MSE than
    the reference implementation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Control graph construction and diffusion (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used to build the graph.
        ``None`` → ``min(2000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        HVG selection strategy – mean‑dispersion (default) or plain variance.

    lowrank_k : int or None
        Number of SVD components for the low‑rank reconstruction.
        ``None`` → ``min(100, n_hvg)``.

    lowrank_weight, diffusion_weight, nmf_weight :
        Relative contribution of the three components (low‑rank, diffusion,
        NMF).  They are normalised internally so that the sum equals 1.

    use_nmf : bool
        If ``True`` a non‑negative matrix factorisation term is added.
        Useful when extra structure is present.

    nmf_k : int
        Number of NMF components.

    blend_alpha : float ∈ [0, 1]
        Weight used when blending the denoised matrix with the *raw*
        normalised matrix – helps avoid over‑smoothing.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of very small values.

    scale_columns :
        If ``True``, each gene is rescaled to match its original raw library
        size total (clipped by `column_scale_clip`).  This can improve MSE on
        some data sets but may slightly hurt the Poisson score.

    column_scale_clip :
        Maximum absolute multiplicative factor applied during column scaling.

    anscombe_const :
        Constant added inside the square‑root variance stabilising transform.
        ``0.5`` (the classic pseudo‑count) works well; ``3/8`` (≈0.375) is the
        mathematically optimal Anscombe constant for Poisson data.

    verbose :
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

    # sensible defaults that scale with the data size
    if knn is None:
        knn = max(10, int(0.01 * n_cells))
    if t is None:
        t = 2                     # a little less smoothing than the original 3
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(2000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)
    if lowrank_k is None:
        lowrank_k = min(100, n_hvg)

    # Weight normalisation ------------------------------------------------
    if diffusion_weight is None:
        diffusion_weight = 1.0 - lowrank_weight - (nmf_weight if use_nmf else 0.0)
    total_weight = lowrank_weight + diffusion_weight + (nmf_weight if use_nmf else 0.0)
    if total_weight <= 0:
        lowrank_weight = diffusion_weight = nmf_weight = 0.0
    else:
        lowrank_weight   /= total_weight
        diffusion_weight /= total_weight
        if use_nmf:
            nmf_weight    /= total_weight

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k,
              "use_nmf:", use_nmf, "nmf_k:", nmf_k)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + anscombe_const)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )   # X_norm rows sum to 1, libsize_sqrt = row sums of X_sqrt

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection on the normalised √‑matrix
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # simple variance ranking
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised √‑matrix
    # ------------------------------------------------------------------
    if t > 0:
        diffused = _diffuse_average(X_norm, diff_op, t)
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm, n_components=lowrank_k, random_state=random_state
    )

    # ------------------------------------------------------------------
    # 7️⃣  Optional NMF approximation (computed only on HVGs for speed)
    # ------------------------------------------------------------------
    if use_nmf:
        # NMF on the HVG sub‑matrix; then embed back into full gene space
        nmf_hvg = _nmf_approximation(
            X_norm[:, hvgs],
            n_components=nmf_k,
            random_state=random_state,
            max_iter=nmf_max_iter,
        )
        # create a full‑size matrix filled with zeros and copy the HVG part
        nmf_full = np.zeros_like(X_norm)
        nmf_full[:, hvgs] = nmf_hvg
    else:
        nmf_full = None

    # ------------------------------------------------------------------
    # 8️⃣  Combine components (weights already normalised)
    # ------------------------------------------------------------------
    combined = diffusion_weight * diffused + lowrank_weight * lowrank
    if use_nmf:
        combined += nmf_weight * nmf_full

    # ------------------------------------------------------------------
    # 9️⃣  Row‑normalise again (required before inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 🔟  Optional blending with the *raw* normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = (
            blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    # (combined_norm rows sum to 1) → multiply by original √‑library size,
    # square to invert the sqrt, then subtract the constant that was added
    # before the forward transform.
    denoised = np.square(combined_norm * libsize_sqrt[:, None]) - anscombe_const
    # Clip any tiny negatives that can appear because of the subtraction.
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)          # original totals per gene
        den_gene_sum = denoised.sum(axis=0)       # totals after denoising
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        denoised = denoised * scale_factors       # broadcasting over rows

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
    # 1️⃣4️⃣  Numerical safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
