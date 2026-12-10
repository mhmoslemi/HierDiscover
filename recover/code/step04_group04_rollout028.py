# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
import sklearn.metrics  # only needed for the external evaluation script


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
    Choose the most variable genes based on the log1p‑normalised counts.

    This is a cheap approximation of the HVG selection used in many
    scRNA‑seq pipelines (high variance after library normalisation).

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
    libsize[libsize == 0] = 1

    # CPM‑like scaling (10 000) and log1p
    norm = X / libsize * 1e4
    log_norm = np.log1p(norm)

    # gene‑wise variance (fast, no need for mean‑variance trend fitting)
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
    beta_shrink: float = 0.0,
    alpha: float = 0.40,
    n_hvg: int = 2000,
    solver: str = "exact",
    gene_scale: bool = False,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that

    (i)   uses a √‑VST on the raw counts,
    (ii)  builds the neighbour graph on *log‑normalised* highly‑variable genes
           (the “reverse‑normalisation” trick),
    (iii) restores the original count scale using a *correct* inverse‑sqrt
           transform (square first, then row‑wise library‑size normalisation),
    (iv)  optionally shrinks tiny positive values and/or forces gene‑wise
          marginal sums to match the original data.

    The implementation stays lightweight, uses only the allowed packages and
    comfortably fits into the 400 s time budget for PBMC‑sized matrices.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).

    beta_shrink : float, default 0.0
        Strength of the final shrinkage applied to tiny positive entries.
        Set to ``0`` to disable shrinking (recommended for best MSE on PBMC).

    alpha : float, default 0.40
        Linear mixing weight for the diffused signal.
        0 → keep the raw √‑counts, 1 → use the fully diffused √‑counts.

    n_hvg : int, default 2000
        Number of highly‑variable genes used to construct the neighbour graph.
        If larger than the total number of genes, all genes are used.

    solver : {{'exact', 'approximate'}}, default ``'exact'``
        ``'exact'`` – use the full diffusion operator (fast enough for PBMC);
        ``'approximate'`` – use the low‑rank Nystrom representation.

    gene_scale : bool, default False
        If True, after the library‑size rescaling each gene is further
        multiplied by a factor that forces its column‑sum to equal the original
        column‑sum.  This can improve the log‑normalised MSE but may increase the
        Poisson loss slightly.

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
    # --------------------------------------------------------------
    # 0️⃣  Convert to dense float array (counts)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  √‑VST on the raw counts (Anscombe‑like stabilisation)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)  # shape (cells, genes)

    # --------------------------------------------------------------
    # 2️⃣  HVG selection on log‑normalised data (used *only* for the graph)
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_hvg = min(int(n_hvg), n_genes)
    hvg_idx = _select_hvg_log_counts(X_arr, n_top=n_hvg)

    if verbose:
        print(f"[magic_denoise] HVG selection: {len(hvg_idx)} genes → graph")

    # --------------------------------------------------------------
    # 3️⃣  Build the neighbour graph on the selected HVGs (log‑scaled)
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1
    norm = X_arr / libsize * 1e4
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
    diff_op = graph.diff_op  # row‑stochastic sparse matrix

    # --------------------------------------------------------------
    # 4️⃣  Diffuse the √‑transformed counts
    # --------------------------------------------------------------
    if solver == "approximate":
        # Use the low‑rank Nystrom representation for speed, then map back.
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_sqrt = graph.inverse_transform(data_to_diffuse, columns=None)
    else:
        # Exact diffusion – apply the sparse operator to the dense √‑matrix.
        diffused_sqrt = _diffuse_data(X_sqrt, diff_op, t)

    # --------------------------------------------------------------
    # 5️⃣  Linear blend of raw and diffused √‑counts (controlled by α)
    # --------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0:
        alpha = 0.0
    elif alpha > 1:
        alpha = 1.0
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # --------------------------------------------------------------
    # 6️⃣  Inverse √‑transform with *correct* row‑wise library‑size rescaling
    # --------------------------------------------------------------
    # Square first (undo √‑transform)
    squared = blended_sqrt ** 2           # (cells, genes)

    # Row‑wise sum of squared values
    row_sum_sq = squared.sum(axis=1, keepdims=True)       # (cells, 1)
    # Guard against division by zero (should be extremely rare)
    row_sum_sq[row_sum_sq == 0] = 1.0

    # Scale each cell so that its total count equals the original library size
    libsize_vec = X_arr.sum(axis=1)                       # (cells,)
    scale_factors = libsize_vec[:, None] / row_sum_sq    # (cells, 1)
    denoised = squared * scale_factors                     # (cells, genes)

    # Numerical safety – enforce non‑negativity.
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 7️⃣  Optional shrinkage of tiny positive values (critical for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

        # Re‑normalise rows to retain the original library sizes after shrinkage
        row_sum = denoised.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        denoised = denoised * (libsize_vec[:, None] / row_sum)

    # --------------------------------------------------------------
    # 8️⃣  Optional gene‑wise marginal‑sum correction
    # --------------------------------------------------------------
    if gene_scale:
        if verbose:
            print("[magic_denoise] Applying gene‑wise marginal‑sum scaling")
        orig_gene_sum = X_arr.sum(axis=0)               # (genes,)
        denoised_gene_sum = denoised.sum(axis=0)        # (genes,)

        # Avoid division by zero – genes with zero sum stay unchanged
        nonzero_mask = denoised_gene_sum > 0
        scale_g = np.ones_like(orig_gene_sum, dtype=np.float64)
        scale_g[nonzero_mask] = orig_gene_sum[nonzero_mask] / denoised_gene_sum[nonzero_mask]

        denoised = denoised * scale_g   # broadcasting over rows

        # After gene‑wise scaling the global sum may have drifted;
        # re‑scale rows again so total counts per cell are still the original libsize.
        row_sum = denoised.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        denoised = denoised * (libsize_vec[:, None] / row_sum)

    # --------------------------------------------------------------
    # 🔚  Return the denoised matrix (same shape as input)
    # --------------------------------------------------------------
    return denoised
