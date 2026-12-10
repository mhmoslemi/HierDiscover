# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Optional, Tuple


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x > 0 the transformation  x ↦ x²/(x+β)  is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller, which is essential for a
    low Poisson NLL.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply the row‑stochastic diffusion operator ``diff_op`` repeatedly.

    Parameters
    ----------
    data : np.ndarray (dense)
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (cells × cells).
    n_iter : int
        Number of diffusion steps (t‑power of the operator).

    Returns
    -------
    np.ndarray
        Diffused matrix (dense, same shape as ``data``).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _select_hvg_dispersion(
    X: np.ndarray,
    n_top: int = 2000,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Choose highly‑variable genes based on dispersion (= variance / mean)
    measured on log‑CPM normalised data.

    Parameters
    ----------
    X : np.ndarray
        Raw integer counts, shape (cells, genes).
    n_top : int
        Number of genes to retain. If larger than total genes, all genes are used.
    eps : float
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray
        1‑D array with the column indices of the selected genes.
    """
    # CPM‑like library normalisation (10 000) and log1p
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1
    norm = X / libsize * 1e4
    log_norm = np.log1p(norm)

    # Gene‑wise moments
    gene_mean = np.mean(log_norm, axis=0)
    gene_var = np.var(log_norm, axis=0, ddof=1)

    dispersion = gene_var / (gene_mean + eps)

    if n_top >= X.shape[1]:
        return np.arange(X.shape[1])

    # ``np.argpartition`` is O(gene) and fast
    top_idx = np.argpartition(dispersion, -n_top)[-n_top:]
    return top_idx


def _estimate_alpha(
    raw_sqrt: np.ndarray,
    diffused_sqrt: np.ndarray,
    random_state: Optional[int] = None,
    max_samples: int = 200_000,
    base_alpha: float = 0.20,
) -> float:
    """
    Estimate a sensible blending weight α from the Pearson correlation of the
    raw and diffused √‑transformed data.

    When the correlation is high we keep more of the raw signal, when it is low
    we rely more on the diffused signal.

    The mapping is:
        α = base_alpha + 0.5·(1 – corr)

    Parameters
    ----------
    raw_sqrt, diffused_sqrt : np.ndarray
        Same shape, dense sqrt‑transformed matrices.
    random_state : int or None
        Seed for the subsampling step.
    max_samples : int
        Maximum number of elements used to estimate the correlation.
    base_alpha : float
        Minimal amount of diffusion (default 0.2).

    Returns
    -------
    float
        α ∈ [0, 1].
    """
    rng = np.random.RandomState(random_state)

    total = raw_sqrt.size
    if total > max_samples:
        idx = rng.choice(total, size=max_samples, replace=False)
        raw = raw_sqrt.ravel()[idx]
        diff = diffused_sqrt.ravel()[idx]
    else:
        raw = raw_sqrt.ravel()
        diff = diffused_sqrt.ravel()

    # Guard against degenerate vectors (all equal)
    if np.allclose(raw, raw.mean()) or np.allclose(diff, diff.mean()):
        corr = 0.0
    else:
        corr = np.corrcoef(raw, diff)[0, 1]

    if np.isnan(corr):
        corr = 0.0

    alpha = base_alpha + 0.5 * (1.0 - corr)
    return float(np.clip(alpha, 0.0, 1.0))


def magic_denoise(
    X,
    knn: Optional[int] = None,
    t: Optional[int] = None,
    n_pca: Optional[int] = None,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    beta_shrink: Optional[float] = None,
    alpha: Optional[float] = None,
    n_hvg: int = 2000,
    solver: str = "exact",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    (i)   uses a √‑VST on the raw counts,
    (ii)  builds the neighbour graph on *log‑normalised* highly‑variable genes
           (the “reverse‑normalisation” trick),
    (iii) blends raw and diffused signals with a data‑driven weight α,
    (iv) rescales the result exactly to the original library sizes,
    (v)   applies an adaptive shrinkage of tiny predictions to keep the Poisson
           loss low.

    The implementation stays within the 400 s budget for a typical PBMC‑size
    matrix, uses only the allowed packages and can be tuned via the function
    arguments.  Unrecognised ``kwargs`` are ignored for backward compatibility.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph construction / diffusion hyper‑parameters (see :mod:`graphtools`).

    beta_shrink : float or None (default None)
        Strength of the final shrinkage applied to tiny positive entries.
        If ``None`` an adaptive value based on the median non‑zero count is used.

    alpha : float or None (default None)
        Linear blending weight for the diffused signal.
        If ``None`` it is estimated from the data (see :func:`_estimate_alpha`).

    n_hvg : int, default 2000
        Number of highly‑variable genes used to construct the neighbour graph.
        If larger than the total number of genes, all genes are used.

    solver : {{'exact', 'approximate'}}, default ``'exact'``
        ``'exact'`` – use the full diffusion operator (fast enough for PBMC);
        ``'approximate'`` – use the low‑rank Nystrom representation.

    verbose : bool, default False
        If True, print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert to dense float array (counts)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Simple heuristics for missing hyper‑parameters
    # --------------------------------------------------------------
    # knn – at least 10, increase slowly with the number of cells
    if knn is None:
        knn = max(10, int(np.sqrt(n_cells)))
    if knn_max is None:
        knn_max = knn * 3
    if t is None:
        # a modest diffusion depth – larger datasets need slightly less
        t = 3 if n_cells < 5000 else 2
    if n_pca is None:
        # keep a small latent space for speed, but retain enough variance
        n_pca = min(30, n_genes, max(5, knn))

    # --------------------------------------------------------------
    # 2️⃣  √‑VST on the raw counts (Anscombe‑like stabilisation)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)                     # shape (cells, genes)

    # --------------------------------------------------------------
    # 3️⃣  HVG selection on log‑normalised data (used only for the graph)
    # --------------------------------------------------------------
    n_hvg = int(min(n_hvg, n_genes))
    hvg_idx = _select_hvg_dispersion(X_arr, n_top=n_hvg)

    if verbose:
        print(f"[magic_denoise] Selected {len(hvg_idx)} HVGs for graph construction")

    # --------------------------------------------------------------
    # 4️⃣  Build the neighbour graph on the selected HVGs (log‑scaled)
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1
    norm = X_arr / libsize * 1e4               # CPM‑like scaling
    log_norm = np.log1p(norm)
    graph_data = log_norm[:, hvg_idx]          # (cells, n_hvg)

    graph = graphtools.Graph(
        graph_data,
        n_pca=n_pca if graph_data.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                    # row‑stochastic sparse matrix

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the √‑transformed counts
    # --------------------------------------------------------------
    if solver == "approximate":
        # low‑rank diffusion – data_nu lives in the reduced PCA space
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_sqrt = graph.inverse_transform(data_to_diffuse, columns=None)
    else:
        diffused_sqrt = _diffuse_data(X_sqrt, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣  Determine blending weight α (unless user supplied one)
    # --------------------------------------------------------------
    if alpha is None:
        alpha = _estimate_alpha(
            raw_sqrt=X_sqrt,
            diffused_sqrt=diffused_sqrt,
            random_state=random_state,
        )
        if verbose:
            print(f"[magic_denoise] Auto‑estimated α = {alpha:.3f}")
    else:
        alpha = float(alpha)
        if verbose:
            print(f"[magic_denoise] Using user‑provided α = {alpha:.3f}")

    alpha = np.clip(alpha, 0.0, 1.0)

    # --------------------------------------------------------------
    # 7️⃣  Linear blend of raw and diffused √‑counts
    # --------------------------------------------------------------
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # --------------------------------------------------------------
    # 8️⃣  Undo the √‑transform while preserving each cell’s library size
    # --------------------------------------------------------------
    # Square – this approximates the original count scale
    squared = blended_sqrt ** 2                         # still (cells, genes)

    # Scale each cell back to its original total count
    cell_sum = squared.sum(axis=1, keepdims=True)
    # Guard against rows that became all zeros (extremely rare)
    cell_sum[cell_sum == 0] = 1.0
    scaling = X_arr.sum(axis=1)[:, None] / cell_sum   # shape (cells,1)
    denoised = squared * scaling                       # exact library size per cell

    # Numerical safety – enforce non‑negativity.
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 9️⃣  Adaptive shrinkage of tiny positive values (critical for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink is None:
        # median of the non‑zero counts gives a data‑driven scale
        nz = X_arr[X_arr > 0]
        if nz.size == 0:
            beta_shrink = 0.08
        else:
            median_nz = np.median(nz)
            beta_shrink = float(np.clip(0.05 * median_nz, 0.01, 0.20))
        if verbose:
            print(f"[magic_denoise] Auto‑estimated beta_shrink = {beta_shrink:.3f}")
    else:
        beta_shrink = float(beta_shrink)

    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink:.3f})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 🔟  Final re‑normalisation to original library sizes (again)
    # --------------------------------------------------------------
    cell_sum = denoised.sum(axis=1, keepdims=True)
    cell_sum[cell_sum == 0] = 1.0
    scaling = X_arr.sum(axis=1)[:, None] / cell_sum
    denoised *= scaling

    # --------------------------------------------------------------
    # 🔚  Return denoised matrix (same shape as input)
    # --------------------------------------------------------------
    return denoised
