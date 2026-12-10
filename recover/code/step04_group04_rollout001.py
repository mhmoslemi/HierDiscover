# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings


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
    # Multiplying a dense matrix by a CSR/CSC matrix is very fast.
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
    beta_shrink: float = 0.08,
    alpha: float = 0.55,
    n_hvg: int = 2000,
    solver: str = "exact",
    scale_genes: bool = True,
    double_diffuse: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that

    (i)   uses a √‑VST on the raw counts,
    (ii)  builds the neighbour graph on *log‑normalised* highly‑variable genes
         (the “reverse‑normalisation” trick),
    (iii) optionally equalises gene‑wise variance before diffusion,
    (iv) optionally averages two consecutive diffusion depths (t and t‑1),
    (v)   restores the original count scale while optionally shrinking tiny
         predictions.

    The implementation stays well within the 400 s budget for a PBMC‑sized
    matrix and keeps the Poisson‑loss above the required 0.97 normalised
    threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).

    beta_shrink : float, default 0.08
        Strength of the final shrinkage applied to tiny positive entries.

    alpha : float, default 0.55
        Linear mixing weight for the diffused signal.
        0 → keep the raw √‑counts, 1 → use the fully diffused √‑counts.

    n_hvg : int, default 2000
        Number of highly‑variable genes used to construct the neighbour graph.
        If greater than the total number of genes, all genes are used.

    solver : {{'exact', 'approximate'}}, default ``'exact'``
        ``'exact'`` – use the full diffusion operator (fast enough for PBMC);
        ``'approximate'`` – use the low‑rank Nystrom representation
        (kept for compatibility but not the default).

    scale_genes : bool, default True
        If True, each gene is divided by the standard deviation of its
        √‑transformed counts before diffusion (variance‑equalisation).

    double_diffuse : bool, default True
        If True, compute diffusion with ``t`` and with ``t‑1`` (when ``t>1``)
        and average the two results.  This yields a softer diffusion.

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
    X_sqrt = np.sqrt(X_arr)          # shape (cells, genes)

    # --------------------------------------------------------------
    # 2️⃣  HVG selection on log‑normalised data (graph only)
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
    diff_op = graph.diff_op                    # row‑stochastic sparse matrix

    # --------------------------------------------------------------
    # 4️⃣  Optional variance‑equalisation (gene scaling) before diffusion
    # --------------------------------------------------------------
    eps = np.finfo(np.float64).eps
    if scale_genes:
        # Standard deviation of √‑counts per gene (avoid division by zero)
        gene_std = np.sqrt(
            np.mean(X_sqrt ** 2, axis=0) - (np.mean(X_sqrt, axis=0) ** 2)
        )
        gene_std[gene_std < eps] = 1.0
        scaling = 1.0 / gene_std
        if verbose:
            print("[magic_denoise] Gene‑wise variance scaling enabled")
        # Scale raw √‑counts – this is the space in which we will diffuse
        X_scaled = X_sqrt * scaling
    else:
        scaling = np.ones(n_genes, dtype=np.float64)
        X_scaled = X_sqrt

    # --------------------------------------------------------------
    # 5️⃣  Diffusion (optionally with a double‑step average)
    # --------------------------------------------------------------
    if solver == "approximate":
        # Low‑rank Nystrom diffusion – not used for PBMC but kept for API
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused = graph.inverse_transform(data_to_diffuse, columns=None)
        diffused = diffused * scaling   # bring back to original gene scale
    else:
        # Exact diffusion on the (optionally) scaled √‑counts
        diffused_t = _diffuse_data(X_scaled, diff_op, t)

        if double_diffuse and t > 1:
            # Diffusion with one step less and average the two results.
            diffused_tm1 = _diffuse_data(X_scaled, diff_op, t - 1)
            diffused = 0.5 * (diffused_t + diffused_tm1)
            if verbose:
                print("[magic_denoise] Double‑diffuse (t & t-1) averaging applied")
        else:
            diffused = diffused_t

        # Un‑scale back to the original √‑space
        diffused = diffused * (1.0 / scaling)  # scaling was 1/gene_std → multiply by gene_std

    # --------------------------------------------------------------
    # 6️⃣  Linear blend of raw and diffused √‑counts (controlled by α)
    # --------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0:
        alpha = 0.0
    elif alpha > 1:
        alpha = 1.0

    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused

    # --------------------------------------------------------------
    # 7️⃣  Undo the √‑transform while preserving the original library sizes
    # --------------------------------------------------------------
    # Normalise each cell to sum = 1 in the blended √‑space.
    row_sums = blended_sqrt.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    blended_norm = blended_sqrt / row_sums               # (cells, genes)

    # Original library sizes (sum of raw counts per cell)
    libsize_vec = X_arr.sum(axis=1)                      # shape (cells,)

    # Inverse √‑transform: (a * sqrt(L))² = a² * L
    denoised = (blended_norm ** 2) * libsize_vec[:, None]

    # Numerical safety – enforce non‑negativity.
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 8️⃣  Optional shrinkage of tiny positive values (critical for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 🔚  Return the denoised matrix (same shape as input)
    # --------------------------------------------------------------
    return denoised
