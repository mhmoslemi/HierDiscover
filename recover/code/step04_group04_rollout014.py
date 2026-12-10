# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (√‑CPM variant)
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


def _select_hvg_log_counts(X: np.ndarray, n_top: int = 2000) -> np.ndarray:
    """
    Choose highly‑variable genes based on log1p‑normalised CPM counts.

    The metric is simply the variance of log1p‑CPM across cells; it is fast
    and works well for a quick HVG subset used for graph construction.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    n_top : int
        Number of genes to return.  If larger than the total number of genes,
        all genes are returned.

    Returns
    -------
    np.ndarray
        1‑D array with the column indices of the selected genes.
    """
    # library size per cell (avoid division by zero)
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0

    # CPM‑like scaling (target_sum) and log1p
    norm = X / libsize * 1e4          # target_sum = 10 000
    log_norm = np.log1p(norm)

    # gene‑wise variance (ddof=1 gives unbiased estimator)
    gene_var = np.var(log_norm, axis=0, ddof=1)

    if n_top >= X.shape[1]:
        return np.arange(X.shape[1])

    # ``np.argpartition`` is O(n) and returns the top‑k indices unsorted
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
    beta_shrink: float = 0.05,
    alpha: float = 0.50,
    n_hvg: int = 2000,
    solver: str = "exact",
    target_sum: float = 1e4,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that

    (i)   uses a √‑VST on **CPM‑normalised** counts (variance stabilisation),
    (ii)  builds the neighbour graph on log‑normalised highly‑variable genes
           (the “reverse‑normalisation” trick),
    (iii) restores the original count scale while optionally shrinking tiny
           predictions (critical for the Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).
    beta_shrink : float, default 0.05
        Strength of the final shrinkage applied to tiny positive entries.
        Smaller → more aggressive compression of small values.
    alpha : float, default 0.50
        Linear mixing weight for the diffused signal.
        0 → keep the raw √‑CPM, 1 → use the fully diffused √‑CPM.
    n_hvg : int, default 2000
        Number of highly‑variable genes used to construct the neighbour graph.
        If greater than the total number of genes, all genes are used.
    solver : {{'exact', 'approximate'}}, default ``'exact'``
        ``'exact'`` – use the full diffusion operator (fast enough for PBMC);
        ``'approximate'`` – use the low‑rank Nystrom representation.
    target_sum : float, default 1e4
        Library‑size to which counts are normalised when building the graph and
        when applying the √‑VST.  This is the standard “CPM” target.
    verbose : bool, default False
        If True, print a few progress messages.
    **kwargs
        Ignored – kept for backward‑compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Load data as a dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Library size per cell and CPM normalisation
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1, keepdims=True)          # (cells, 1)
    # Protect against empty cells – they are extremely rare
    libsize[libsize == 0] = 1.0

    # CPM (counts per target_sum)
    cpm = X_arr / libsize * target_sum                # (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  √‑VST on CPM (variance‑stabilising transform)
    # ------------------------------------------------------------------
    sqrt_cpm = np.sqrt(cpm)                           # (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (only for building the graph)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_hvg = min(int(n_hvg), n_genes) if n_hvg is not None else n_genes
    hvg_idx = _select_hvg_log_counts(X_arr, n_top=n_hvg)

    if verbose:
        print(f"[magic_denoise] HVG selection: {len(hvg_idx)} genes → graph")

    # ------------------------------------------------------------------
    # 4️⃣  Build the neighbour graph on log‑normalised CPM of the HVGs
    # ------------------------------------------------------------------
    log_cpm = np.log1p(cpm)                               # (cells, genes)
    graph_data = log_cpm[:, hvg_idx]                      # (cells, n_hvg)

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
    diff_op = graph.diff_op                               # (cells, cells) row‑stochastic

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the √‑CPM matrix
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Low‑rank Nystrom representation – diffusion in the reduced space
        data_to_diffuse = graph.data_nu                     # (cells, n_components)
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        # Map back to the original √‑CPM space
        diffused_sqrt = graph.inverse_transform(data_to_diffuse, columns=None)
    else:
        # Exact diffusion – repeated multiplication by the sparse operator
        diffused_sqrt = _diffuse_data(sqrt_cpm, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Linear blend of raw and diffused √‑CPM (controlled by α)
    # ------------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0

    blended_sqrt = (1.0 - alpha) * sqrt_cpm + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 7️⃣  Undo the √‑transform while preserving the *reverse‑normalisation* idea
    # ------------------------------------------------------------------
    # Row‑wise normalisation in the √‑space
    row_sums = blended_sqrt.sum(axis=1, keepdims=True)            # (cells, 1)
    # Guard against pathological zero rows
    row_sums[row_sums == 0] = 1.0

    blended_norm = blended_sqrt / row_sums                        # rows now sum to 1

    # Square to obtain CPM‑scale, then restore raw counts
    #   CPM'  = (blended_norm)²
    #   raw'  = CPM' * libsize / target_sum
    denoised = (blended_norm ** 2) * libsize / target_sum        # (cells, genes)

    # Numerical safety – enforce non‑negativity
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 8️⃣  Optional shrinkage of very small positive values (critical for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🔚  Return the denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return denoised
