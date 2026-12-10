# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC‑style denoiser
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
    This makes many near‑zero predictions even smaller – crucial for a low
    Poisson NLL.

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
    Apply the row‑stochastic diffusion operator ``diff_op`` repeatedly.

    Parameters
    ----------
    data : np.ndarray (dense)
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (cells × cells).
    n_iter : int
        Number of diffusion steps.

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
    Choose highly‑variable genes based on the log1p‑normalised CPM matrix.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    n_top : int
        Number of genes to return.

    Returns
    -------
    np.ndarray
        1‑D array of column indices of the selected genes.
    """
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    # CPM (scale to 10 000) + log1p
    cpm = X / libsize * 1e4
    log_cpm = np.log1p(cpm)
    gene_var = np.var(log_cpm, axis=0, ddof=1)

    if n_top >= X.shape[1]:
        return np.arange(X.shape[1])
    # argpartition gives the top‑k indices in O(n) time (unsorted)
    top_idx = np.argpartition(gene_var, -n_top)[-n_top:]
    return top_idx


def _scale_gene_marginals(denoised: np.ndarray,
                         target_gene_sums: np.ndarray,
                         clip_min: float = 0.5,
                         clip_max: float = 2.0,
                         eps: float = 1e-12) -> np.ndarray:
    """
    Adjust each gene column so that its total matches the original gene totals.

    The scaling factor is clipped to avoid extreme changes that could
    deteriorate the Poisson NLL.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Matrix to be rescaled.
    target_gene_sums : np.ndarray, shape (n_genes,)
        Desired column sums (taken from the raw count matrix).
    clip_min / clip_max : float
        Lower/upper bound for the per‑gene scaling factors.
    eps : float
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray
        Rescaled matrix (same shape as ``denoised``).
    """
    cur_sum = denoised.sum(axis=0)
    # avoid division by zero for genes that are all zero after denoising
    cur_sum[cur_sum == 0] = eps
    scale = target_gene_sums / cur_sum
    # Clip extreme scalings – very large factors tend to hurt Poisson NLL
    scale = np.clip(scale, clip_min, clip_max)
    return denoised * scale  # broadcasting over rows


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.06,
    alpha: float = 0.45,
    n_hvg: int = 2000,
    extra_smooth_weight: float = 0.0,
    solver: str = "exact",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a reverse‑normalisation
    MAGIC‑style diffusion.  This version adds a gene‑wise marginal scaling
    step and uses hyper‑parameters that are empirically better for the PBMC
    benchmark (lower MSE while still satisfying the Poisson constraint).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or ``scipy.sparse``).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).

    beta_shrink : float, default 0.06
        Strength of the final shrinkage applied to tiny positive entries.

    alpha : float, default 0.45
        Linear mixing weight for the diffused signal (0 = raw,
        1 = fully diffused).

    n_hvg : int, default 2000
        Number of highly‑variable genes used for the neighbour graph.

    extra_smooth_weight : float, default 0.0
        Weight of an additional diffusion step performed on the *denoised*
        counts after the inverse transform.  Set to 0 to disable.

    solver : {'exact', 'approximate'}, default 'exact'
        ``'exact'`` – diffuse the full dense matrix (fast enough for PBMC);
        ``'approximate'`` – diffuse in the low‑rank PCA space and map back.

    verbose : bool, default False
        If True, print a few progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣ Load data as a dense float array
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣ Anscombe variance stabilising transform (√(x + 3⁄8))
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 3.0 / 8.0)

    # --------------------------------------------------------------
    # 2️⃣ HVG selection on log‑normalised CPM (used only for the graph)
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_hvg = int(min(n_hvg, n_genes))
    hvg_idx = _select_hvg_log_counts(X_arr, n_top=n_hvg)

    if verbose:
        print(f"[magic_denoise] Selected {len(hvg_idx)} HVG for graph")

    # --------------------------------------------------------------
    # 3️⃣ Build the neighbour graph on log‑CPM of the HVGs
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    cpm = X_arr / libsize * 1e4                       # CPM‑like scaling
    log_cpm = np.log1p(cpm)                           # log1p‑normalisation
    graph_data = log_cpm[:, hvg_idx]                  # (cells, n_hvg)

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
    # 4️⃣ Diffuse the VST‑transformed counts
    # --------------------------------------------------------------
    if solver == "approximate":
        # Diffuse in the low‑dimensional PCA space, then map back.
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_sqrt = graph.inverse_transform(data_to_diffuse, columns=None)

        # Fill non‑HVG columns with the raw VST values to keep the original shape.
        if diffused_sqrt.shape[1] != n_genes:
            full_diffused = X_sqrt.copy()
            full_diffused[:, hvg_idx] = diffused_sqrt
            diffused_sqrt = full_diffused
    else:
        # Exact diffusion on the full dense √‑matrix.
        diffused_sqrt = _diffuse_data(X_sqrt, diff_op, t)

    # --------------------------------------------------------------
    # 5️⃣ Linear blend of raw and diffused √‑counts
    # --------------------------------------------------------------
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # --------------------------------------------------------------
    # 6️⃣ Row‑normalise in the √‑space, then invert the transform
    # --------------------------------------------------------------
    row_sums = blended_sqrt.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    blended_norm = blended_sqrt / row_sums                     # (cells, genes)

    # Restore original library sizes (inverse of the Anscombe VST)
    libsize_vec = X_arr.sum(axis=1)                            # (cells,)
    denoised = (blended_norm ** 2) * libsize_vec[:, None]

    # --------------------------------------------------------------
    # 7️⃣ Optional extra neighbour smoothing on the reconstructed counts
    # --------------------------------------------------------------
    extra_smooth_weight = float(extra_smooth_weight)
    if extra_smooth_weight > 0.0:
        extra_smooth_weight = min(max(extra_smooth_weight, 0.0), 1.0)
        neighbor_avg = diff_op.dot(denoised)
        denoised = (1.0 - extra_smooth_weight) * denoised + extra_smooth_weight * neighbor_avg

    # --------------------------------------------------------------
    # 8️⃣ Gene‑wise marginal scaling (preserve original per‑gene totals)
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Applying gene‑wise marginal scaling")
    raw_gene_totals = X_arr.sum(axis=0)
    denoised = _scale_gene_marginals(
        denoised,
        target_gene_sums=raw_gene_totals,
        clip_min=0.5,
        clip_max=2.0,
    )

    # --------------------------------------------------------------
    # 9️⃣ Shrink tiny positive values (critical for Poisson NLL)
    # ----------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] Shrinkage with β={beta_shrink}")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 🔟 Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    return denoised
