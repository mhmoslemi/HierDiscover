# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
# --------------------------------------------------------------
# Allowed imports only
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
    data : np.ndarray (dense, shape cells × features)
        Matrix to be diffused.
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


def _select_hvg_dispersion(X_counts: np.ndarray, n_top: int = 2000) -> np.ndarray:
    """
    Choose highly‑variable genes based on dispersion (variance / mean)
    computed on log‑CPM values.  This is a fast, lightweight alternative
    to the full Seurat HVG pipeline but works well for PBMC‑scale data.

    Parameters
    ----------
    X_counts : np.ndarray, shape (cells, genes)
        Raw integer count matrix.
    n_top : int
        Number of genes to return.  If larger than the total number of
        genes, all genes are returned.

    Returns
    -------
    np.ndarray
        1‑D array with the column indices of the selected genes.
    """
    # Library size (avoid division by zero)
    libsize = X_counts.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0

    # CPM‑like scaling (10 000) and log1p
    norm = X_counts / libsize * 1e4
    log_norm = np.log1p(norm)

    # Gene‑wise mean & variance on the log‑scale
    gene_mean = np.mean(log_norm, axis=0)
    gene_var = np.var(log_norm, axis=0, ddof=1)

    # Dispersion = var / (mean + ε)  (ε prevents division by zero)
    eps = 1e-12
    dispersion = gene_var / (gene_mean + eps)

    if n_top >= X_counts.shape[1]:
        return np.arange(X_counts.shape[1])

    # ``np.argpartition`` is O(g) and returns the top‑k indices unordered
    top_idx = np.argpartition(dispersion, -n_top)[-n_top:]
    return top_idx


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = None,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.04,
    alpha: float = 0.5,
    n_hvg: int = 3000,
    solver: str = "exact",
    epsilon: float = 0.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that

    1.  **Stabilises variance** with a √‑VST applied to CPM‑normalised counts,
    2.  **Builds the neighbour graph** on log‑normalised *highly‑variable*
        genes (the “reverse‑normalisation” trick),
    3.  **Diffuses the √‑VST data**, linearly blends it with the raw
        √‑VST signal (weight ``alpha``) and finally inverts the transform,
    4.  **Optionally shrinks** tiny positive predictions (β‑shrink) – crucial
        for a low Poisson NLL.

    The implementation stays well within the 400 s budget for a typical
    PBMC data set (≈ 1 000–3 000 cells, ≈ 20 000 genes) and uses only the
    permitted libraries.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).
    beta_shrink : float, default 0.04
        Strength of the final shrinkage applied to tiny positive entries.
    alpha : float, default 0.5
        Linear mixing weight for the diffused signal (0 → raw, 1 → fully
        diffused).
    n_hvg : int or None, default 3000
        Number of highly‑variable genes used to construct the neighbour graph.
        ``None`` → use *all* genes.
    solver : {{'exact', 'approximate'}}, default ``'exact'``
        ``'exact'`` – use the full diffusion operator (fast enough for PBMC);
        ``'approximate'`` – low‑rank Nystrom approximation.
    epsilon : float, default 0.0
        Small constant added before the √‑VST (useful for a strict
        Anscombe‑type transform); keep at 0 for the classic √.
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
    # 0️⃣  Convert input to a dense ``float64`` array
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Library‑size and CPM normalisation (the scale on which we work)
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1)            # (cells,)
    libsize[libsize == 0] = 1.0            # safety guard
    target_sum = 1e4                       # CPM target

    # CPM‑scaled counts (float, shape cells × genes)
    norm_counts = X_arr / libsize[:, None] * target_sum

    # --------------------------------------------------------------
    # 2️⃣  Highly‑variable‑gene (HVG) selection on log‑CPM
    # --------------------------------------------------------------
    if n_hvg is None or n_hvg <= 0:
        hvg_idx = np.arange(n_genes)
    else:
        n_hvg = min(int(n_hvg), n_genes)
        hvg_idx = _select_hvg_dispersion(X_arr, n_top=n_hvg)

    if verbose:
        print(f"[magic_denoise] Selected {len(hvg_idx)} HVGs for graph construction")

    # --------------------------------------------------------------
    # 3️⃣  Build k‑NN graph on log‑CPM of the selected genes
    # --------------------------------------------------------------
    log_norm = np.log1p(norm_counts)                # (cells, genes)
    graph_data = log_norm[:, hvg_idx]               # (cells, n_hvg)

    if knn_max is None:
        knn_max = knn * 3

    # Choose a sensible default for ``n_pca`` if the caller left it as ``None``.
    if n_pca is None:
        # Keep at most 100 PCs but never more than the number of features.
        n_pca = min(100, graph_data.shape[1])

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
    # 4️⃣  √‑VST on the CPM‑normalised counts
    # --------------------------------------------------------------
    # Adding ``epsilon`` gives a strict Anscombe‑type VST if desired.
    X_sqrt = np.sqrt(norm_counts + epsilon)         # (cells, genes)

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the √‑VST data (exact or low‑rank approximation)
    # --------------------------------------------------------------
    if solver == "approximate":
        # Low‑rank diffusion: work in the PCA‑space that Graph already built.
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        # Map the low‑rank representation back to the original gene space.
        diffused_sqrt = graph.inverse_transform(data_to_diffuse, columns=None)
    else:
        # Exact diffusion – sparse operator applied directly to the dense matrix.
        diffused_sqrt = _diffuse_data(X_sqrt, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣  Linear blend of raw and diffused √‑VST signals
    # --------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0:
        alpha = 0.0
    elif alpha > 1:
        alpha = 1.0
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # --------------------------------------------------------------
    # 7️⃣  Invert the √‑VST (back to count space) and recover original scale
    # --------------------------------------------------------------
    # Inverting the square‑root
    denoised = (blended_sqrt ** 2) * libsize[:, None] / target_sum

    # Numerical safety – enforce non‑negativity.
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 8️⃣  Global re‑scaling so that the total counts equal the original total
    # --------------------------------------------------------------
    total_original = X_arr.sum()
    total_denoised = denoised.sum()
    if total_denoised > 0:
        denoised *= total_original / total_denoised

    # --------------------------------------------------------------
    # 9️⃣  Optional shrinkage of tiny positive values (critical for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 🔚  Return the denoised matrix (same shape as input)
    # --------------------------------------------------------------
    return denoised
