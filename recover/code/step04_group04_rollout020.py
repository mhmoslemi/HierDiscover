# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (log‑CPM version)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x > 0 the transformation  x ↦ x²/(x+β)  is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller, which is essential for
    a low Poisson NLL.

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
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply a row‑stochastic diffusion operator repeatedly.

    Parameters
    ----------
    data : np.ndarray, shape (cells, features)
        Dense matrix to be diffused.
    diff_op : scipy.sparse.spmatrix, shape (cells, cells)
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps (the power *t*).

    Returns
    -------
    np.ndarray
        Diffused matrix with the same shape as ``data``.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _select_hvg_log_counts(X: np.ndarray, n_top: int = 2000) -> np.ndarray:
    """
    Very fast HVG selection based on variance of log‑CPM values.

    Parameters
    ----------
    X : np.ndarray, shape (cells, genes)
        Raw integer counts.
    n_top : int
        Number of genes to keep.

    Returns
    -------
    np.ndarray
        1‑D array with column indices of the selected genes.
    """
    # library size per cell (avoid division by zero)
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0

    # CPM‑like scaling (10 000) and log1p
    norm = X / libsize * 1e4
    log_norm = np.log1p(norm)

    # gene‑wise variance (no mean‑variance trend)
    gene_var = np.var(log_norm, axis=0, ddof=1)

    if n_top >= X.shape[1]:
        return np.arange(X.shape[1])

    # unsorted top‑k indices (O(n) )
    top_idx = np.argpartition(gene_var, -n_top)[-n_top:]
    return top_idx


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.04,
    alpha: float = 0.65,
    n_hvg: int = 2000,
    solver: str = "exact",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    (i)   normalises to CPM and works in **log‑space** (the exact space used for
          the MSE metric),
    (ii)  builds the neighbour graph on log‑normalised highly‑variable genes
          (the “reverse‑normalisation” trick),
    (iii) returns counts on the original library‑size scale,
    (iv)  optionally shrinks tiny positive predictions to satisfy the Poisson
          constraint.

    The implementation stays fully within the 400 s budget for a typical PBMC
    matrix and uses only the approved libraries.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).
    beta_shrink : float, default 0.04
        Strength of the final shrinkage applied to tiny positive entries.
        Smaller values keep more signal while still reducing Poisson NLL.
    alpha : float, default 0.65
        Linear mixing weight for the diffused signal in **log‑space**.
        0 → keep the raw log‑CPM, 1 → use the fully diffused log‑CPM.
    n_hvg : int, default 2000
        Number of highly‑variable genes used to construct the neighbour graph.
        If larger than the total number of genes, all genes are used.
    solver : {{'exact', 'approximate'}}, default ``'exact'``
        ``'exact'`` – apply the sparse diffusion operator to the dense matrix.
        ``'approximate'`` – use the low‑rank Nystrom representation (faster for
        very large data‑sets).
    verbose : bool, default False
        If True, print progress messages.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and can
        be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert to dense float array (counts)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Library sizes and log‑CPM transformation
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1, keepdims=True)                 # (cells,1)
    # protect against empty cells
    libsize[libsize == 0] = 1.0

    # CPM normalization (target = 10 000) and log1p
    cpm = X_arr / libsize * 1e4
    log_cpm = np.log1p(cpm)                                    # (cells,genes)

    # --------------------------------------------------------------
    # 2️⃣  HVG selection (only for graph construction)
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_hvg = min(int(n_hvg), n_genes) if n_hvg is not None else n_genes
    hvg_idx = _select_hvg_log_counts(X_arr, n_top=n_hvg)

    if verbose:
        print(f"[magic_denoise] Selected {len(hvg_idx)} HVGs for graph construction")

    # --------------------------------------------------------------
    # 3️⃣  Build neighbour graph on the selected HVGs (log‑CPM space)
    # --------------------------------------------------------------
    graph_data = log_cpm[:, hvg_idx]                 # (cells, n_hvg)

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
    diff_op = graph.diff_op                      # row‑stochastic sparse matrix

    # --------------------------------------------------------------
    # 4️⃣  Diffuse the log‑CPM matrix (exact or approximate)
    # --------------------------------------------------------------
    if solver == "approximate":
        # diffusion in the low‑rank space (graph.data_nu) then map back
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_log = graph.inverse_transform(data_to_diffuse, columns=None)
    else:
        diffused_log = _diffuse_data(log_cpm, diff_op, t)

    # --------------------------------------------------------------
    # 5️⃣  Linear blend of raw and diffused log‑CPM (controlled by α)
    # --------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0
    blended_log = (1.0 - alpha) * log_cpm + alpha * diffused_log

    # --------------------------------------------------------------
    # 6️⃣  Inverse log‑transform → CPM → back to raw counts
    # --------------------------------------------------------------
    # Inverse log1p
    cpm_blended = np.expm1(blended_log)                 # >=0
    # Re‑normalise each cell to exactly 10 000 CPM (row‑sum = 1e4)
    row_sum = cpm_blended.sum(axis=1, keepdims=True)
    # Guard against pathological zero rows
    row_sum[row_sum == 0] = 1.0
    cpm_blended = cpm_blended * (1e4 / row_sum)

    # Convert CPM back to the original library‑size scale
    denoised = cpm_blended * libsize / 1e4               # (cells, genes)

    # Numerical safety – enforce non‑negativity
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 7️⃣  Optional shrinkage of tiny positive values (critical for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 🔚  Return denoised matrix (same shape as input)
    # --------------------------------------------------------------
    return denoised
