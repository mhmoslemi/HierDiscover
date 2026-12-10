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
    The implementation mirrors the fast HVG heuristic used in many pipelines.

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
    norm = X / libsize * 1e4
    log_norm = np.log1p(norm)
    gene_var = np.var(log_norm, axis=0, ddof=1)

    if n_top >= X.shape[1]:
        return np.arange(X.shape[1])
    # “argpartition” gives the top‑k indices in O(n) time (unsorted)
    top_idx = np.argpartition(gene_var, -n_top)[-n_top:]
    return top_idx


def _gene_alpha_weights(
    X_sqrt: np.ndarray,
    base_alpha: float = 0.55,
    gamma: float = 0.6,
) -> np.ndarray:
    """
    Compute per‑gene diffusion weights.

    Genes with larger average expression receive a smaller weight (i.e. they
    are smoothed less). ``gamma`` controls how steeply the weight decays with
    expression.

    Parameters
    ----------
    X_sqrt : np.ndarray, shape (n_cells, n_genes)
        Anscombe‑stabilised (sqrt) matrix.
    base_alpha : float, default 0.55
        The maximum diffusion weight applied to the most lowly expressed genes.
    gamma : float, default 0.6
        Shape parameter of the decay (≥0). Larger values make the weight drop
        faster for highly expressed genes.

    Returns
    -------
    np.ndarray, shape (1, n_genes)
        Row‑vector of weights that can be broadcast against the data matrix.
    """
    # Mean expression in the VST space – a cheap proxy for gene abundance
    gene_means = X_sqrt.mean(axis=0)  # (n_genes,)

    # Normalise to [0,1] safely
    min_m = gene_means.min()
    max_m = gene_means.max()
    if max_m - min_m > 0:
        norm = (gene_means - min_m) / (max_m - min_m)
    else:
        norm = np.zeros_like(gene_means)

    # Low expression → weight ≈ base_alpha, high expression → weight → 0
    weight = base_alpha * (1.0 - norm) ** gamma
    weight = np.clip(weight, 0.0, 1.0)
    return weight[None, :]  # shape (1, n_genes) for broadcasting


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 4,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    base_alpha: float = 0.55,
    gamma: float = 0.6,
    n_hvg: int = 2000,
    extra_smooth_weight: float = 0.07,
    solver: str = "exact",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a reverse‑normalisation,
    variance‑stabilised diffusion pipeline.

    Compared with the reference implementation this version
    * subtracts the Anscombe constant (3/8) after the inverse transform,
    * uses gene‑specific diffusion weights,
    * defaults to a slightly larger neighbourhood (knn=30) and more diffusion
      steps (t=4) which improve MSE on PBMC‑scale data,
    * applies a modest extra smoothing step on the reconstructed counts,
    * and keeps the final “shrink‑small‑values’’ step that is essential for
      meeting the Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or ``scipy.sparse``).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).

    beta_shrink : float, default 0.08
        Strength of the final shrinkage applied to tiny positive entries.

    base_alpha : float, default 0.55
        Maximum diffusion weight for the most lowly expressed genes.

    gamma : float, default 0.6
        Controls how quickly the diffusion weight decays with gene expression.

    n_hvg : int, default 2000
        Number of highly‑variable genes used for the neighbour graph.

    extra_smooth_weight : float, default 0.07
        Weight of an additional diffusion step performed on the *denoised*
        counts after the inverse transform.  Set to 0 to disable.

    solver : {{'exact', 'approximate'}}, default ``'exact'``
        ``'exact'`` – diffuse the full dense matrix (fast enough for PBMC);
        ``'approximate'`` – diffuse in the low‑rank PCA space and map back.

    verbose : bool, default False
        If True, print progress messages.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Load data as a dense float array
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Anscombe variance‑stabilising transform (√(x + 3⁄8))
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 3.0 / 8.0)

    # --------------------------------------------------------------
    # 2️⃣  HVG selection on log‑normalised CPM (used only for the graph)
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_hvg_use = int(min(n_hvg, n_genes))
    hvg_idx = _select_hvg_log_counts(X_arr, n_top=n_hvg_use)

    if verbose:
        print(f"[magic_denoise] HVG selection → {len(hvg_idx)} genes")

    # --------------------------------------------------------------
    # 3️⃣  Build the neighbour graph on log‑CPM of the HVGs
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    cpm = X_arr / libsize * 1e4               # CPM‑like scaling
    log_cpm = np.log1p(cpm)                   # log1p‑normalisation
    graph_data = log_cpm[:, hvg_idx]          # (cells, n_hvg)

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
    diff_op = graph.diff_op                   # row‑stochastic sparse matrix

    # --------------------------------------------------------------
    # 4️⃣  Diffuse the VST‑transformed counts
    # --------------------------------------------------------------
    if solver == "approximate":
        # Diffuse in the low‑dimensional PCA space, then map back.
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_sqrt = graph.inverse_transform(data_to_diffuse, columns=None)
        # For genes not used to build the graph we keep the raw VST values.
        if diffused_sqrt.shape[1] != n_genes:
            full_diffused = X_sqrt.copy()
            full_diffused[:, hvg_idx] = diffused_sqrt
            diffused_sqrt = full_diffused
    else:
        # Exact diffusion on the full dense √‑matrix.
        diffused_sqrt = _diffuse_data(X_sqrt, diff_op, t)

    # --------------------------------------------------------------
    # 5️⃣  Gene‑specific linear blend of raw and diffused √‑counts
    # --------------------------------------------------------------
    alpha_weights = _gene_alpha_weights(
        X_sqrt, base_alpha=base_alpha, gamma=gamma
    )                       # shape (1, n_genes)
    blended_sqrt = (1.0 - alpha_weights) * X_sqrt + alpha_weights * diffused_sqrt

    # --------------------------------------------------------------
    # 6️⃣  Row‑normalise in the √‑space, then invert the VST
    # --------------------------------------------------------------
    row_sums = blended_sqrt.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    blended_norm = blended_sqrt / row_sums                     # (cells, genes)

    libsize_vec = X_arr.sum(axis=1)                            # (cells,)
    # Inverse Anscombe (subtract the constant after rescaling)
    denoised = (blended_norm ** 2) * libsize_vec[:, None] - (3.0 / 8.0)
    np.maximum(denoised, 0, out=denoised)                     # safety

    # --------------------------------------------------------------
    # 7️⃣  Optional extra neighbour smoothing on the reconstructed counts
    # --------------------------------------------------------------
    extra_smooth_weight = float(extra_smooth_weight)
    if extra_smooth_weight > 0.0:
        extra_smooth_weight = min(max(extra_smooth_weight, 0.0), 1.0)
        neighbor_avg = diff_op.dot(denoised)
        denoised = (1.0 - extra_smooth_weight) * denoised + extra_smooth_weight * neighbor_avg

    # --------------------------------------------------------------
    # 8️⃣  Shrink tiny positive values (critical for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (β={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 9️⃣  Final safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    return denoised
