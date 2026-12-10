# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC benchmark – v3)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Optional, Tuple


# --------------------------------------------------------------
#  Helper functions (unchanged from v2, except docstrings)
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

    # keep top n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
) -> np.ndarray:
    """
    Apply diffusion operator `n_iter` times and return the *average* of the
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


# --------------------------------------------------------------
#  Main denoising routine – v3
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: Optional[int] = None,          # if None → auto‑estimated
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    # low‑rank (SVD) hyper‑parameters
    lowrank_k: int = 100,             # more components than v2
    lowrank_weight: float = 0.5,
    diffusion_weight: float = 0.5,
    # post‑processing
    blend_alpha: float = 0.95,        # stronger blending towards smoothed matrix
    beta_shrink: float = 0.04,
    shrink_thresh: float = 0.8,
    scale_columns: bool = True,
    column_scale_clip: float = 10.0,
    sqrt_const: float = 3.0 / 8.0,    # Anscombe constant (≈0.375)
    auto_t: bool = True,              # estimate diffusion time from eigen‑spectrum
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    diffusion pipeline that also incorporates a low‑rank (truncated‑SVD)
    reconstruction.  The algorithm operates in a variance‑stabilising
    square‑root space, builds a nearest‑neighbour graph on Z‑scored
    highly‑variable genes, performs diffusion, blends with a low‑rank
    approximation, and finally transforms back to the original count scale.

    The additional innovations over the previous v2 implementation are:
      * Ansatz constant `3/8` for the √‑VST,
      * Z‑score standardisation of the features before graph construction,
      * Automatic estimation of the diffusion time `t`,
      * Larger low‑rank basis (`lowrank_k`),
      * Slightly stronger blending (`blend_alpha`).

    The function returns a dense ``np.ndarray`` of the same shape as ``X``
    containing non‑negative float “denoised counts”.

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
        They are normalised internally so that the sum equals 1.

    blend_alpha : float ∈ [0, 1]
        Weight used when blending the denoised matrix with the original
        (row‑normalised) matrix – helps avoid over‑smoothing.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small positive values.

    scale_columns : bool
        If True, each gene is rescaled to match its original raw library‑size
        total (clipped by ``column_scale_clip``).  This often improves MSE.

    column_scale_clip : float
        Maximum absolute multiplicative factor applied during column scaling.

    sqrt_const : float
        Constant added inside the square‑root variance stabilisation
        (Anscombe‑like).  ``3/8`` works well; ``0.5`` was used previously.

    auto_t : bool
        If True and ``t`` is not supplied, estimate an optimal diffusion
        time from the second eigenvalue of the diffusion operator.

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

    # Convert to dense float64 – scprep handles sparse inputs gracefully
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if knn is None:
        knn = max(10, int(0.01 * n_cells))
    if t is None and not auto_t:
        t = 3
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)

    # Normalise blend weights
    total_w = lowrank_weight + diffusion_weight
    if total_w == 0:
        lowrank_weight = diffusion_weight = 0.0
    else:
        lowrank_weight /= total_w
        diffusion_weight /= total_w

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "lowrank_k:", lowrank_k,
              "lowrank_w:", lowrank_weight, "diffusion_w:", diffusion_weight)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )  # rows of X_norm sum to 1

    # ------------------------------------------------------------------
    # 3️⃣  Gene‑wise Z‑scoring (optional – always performed for graph)
    # ------------------------------------------------------------------
    eps = 1e-12
    gene_means = X_norm.mean(axis=0, keepdims=True)
    gene_stds = X_norm.std(axis=0, keepdims=True) + eps
    X_std = (X_norm - gene_means) / gene_stds   # shape (cells, genes)

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection on the original √‑normalised matrix
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # variance‑based selection
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    # Subset the Z‑scored matrix to the HVGs for graph construction
    X_graph = X_std[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (fast internal PCA)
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
    diff_op = graph.diff_op  # row‑stochastic (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  (Optional) Automatic diffusion time estimation
    # ------------------------------------------------------------------
    if t is None and auto_t:
        # Estimate the second eigenvalue of the transition matrix.
        # We only need the two largest magnitude eigenvalues.
        try:
            # Use the transpose because eigs works on columns (right eigenvectors)
            evals, _ = spla.eigs(diff_op.T, k=2, which='LR', maxiter=2000,
                                 tol=1e-3, return_eigenvectors=True)
            # eigenvalues may be complex – take absolute value of the real part
            evals = np.real(evals)
            # Sort descending
            evals = np.sort(evals)[::-1]
            lam1, lam2 = evals[0], evals[1]
            # lam1 should be ~1.0; guard against numerical issues
            if lam1 < 0.99 or lam1 > 1.01:
                if verbose:
                    print("[magic_denoise] warning: dominant eigenvalue =", lam1)
            # Choose t so that lam2**t ≈ target (0.2).  Solve t = log(target)/log(lam2)
            target = 0.2
            if lam2 <= 0:
                # pathological case – fall back to default
                t_est = 3
            else:
                t_est = int(np.round(np.log(target) / np.log(lam2)))
                t_est = int(np.clip(t_est, 2, 10))
            t = t_est
            if verbose:
                print("[magic_denoise] auto‑t estimation – λ₂ =", lam2,
                      "→ t =", t)
        except Exception as exc:
            # If eigen decomposition fails, revert to default
            if verbose:
                print("[magic_denoise] eigenvalue estimation failed:", exc)
            t = 3
    elif t is None:
        t = 3

    # ------------------------------------------------------------------
    # 7️⃣  Diffuse the *full* normalised √‑matrix
    # ------------------------------------------------------------------
    diffused = _diffuse_average(X_norm, diff_op, t) if t > 0 else X_norm.copy()

    # ------------------------------------------------------------------
    # 8️⃣  Low‑rank (truncated‑SVD) approximation of the full matrix
    # ------------------------------------------------------------------
    lowrank = _lowrank_approximation(
        X_norm, n_components=lowrank_k, random_state=random_state
    )

    # ------------------------------------------------------------------
    # 9️⃣  Combine diffusion and low‑rank components
    # ------------------------------------------------------------------
    combined = diffusion_weight * diffused + lowrank_weight * lowrank

    # ------------------------------------------------------------------
    # 🔟  Row‑normalise again (required for the inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional blending with the *raw* normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = (
            blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    denoised = np.square(combined_norm)                # (√‑space)² ≈ counts
    denoised = denoised * libsize_sqrt[:, None]       # broadcast to rows

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)
        den_gene_sum = denoised.sum(axis=0)
        eps2 = 1e-12
        scale_factors = raw_gene_sum / (den_gene_sum + eps2)
        scale_factors = np.clip(
            scale_factors, 1.0 / column_scale_clip, column_scale_clip
        )
        denoised = denoised * scale_factors

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
