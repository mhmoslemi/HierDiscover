# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC‑style denoiser
# --------------------------------------------------------------
# Allowed imports only
import time
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.decomposition import TruncatedSVD


# ------------------------------------------------------------------
# Helper functions (all top‑level, no closures)
# ------------------------------------------------------------------
def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress tiny positive entries while leaving larger ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied; zeros stay zero.
    The effect is a strong quadratic shrinkage for near‑zero predictions,
    which dramatically lowers the Poisson NLL.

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
    Repeatedly apply the row‑stochastic diffusion operator.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Matrix to be diffused (dense).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Diffused matrix, same shape as ``data``.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _select_hvg_dispersion(
    X: np.ndarray,
    n_top: int = 2000,
    min_cpm: float = 0.1,
) -> np.ndarray:
    """
    Choose highly‑variable genes based on dispersion of log‑CPM values.
    This mirrors the standard Seurat / Scanpy HVG heuristic but is
    implemented with NumPy only.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    n_top : int
        Number of genes to return.
    min_cpm : float
        Minimum CPM mean required to be considered for HVG selection.

    Returns
    -------
    np.ndarray
        1‑D array of column indices of the selected genes.
    """
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    cpm = X / libsize * 1e4                     # CPM normalisation
    log_cpm = np.log1p(cpm)

    gene_means = np.mean(log_cpm, axis=0)
    gene_vars = np.var(log_cpm, axis=0, ddof=1)

    # Dispersion = variance / mean (avoid division by zero)
    with np.errstate(divide="ignore", invalid="ignore"):
        dispersion = gene_vars / gene_means
    dispersion[np.isnan(dispersion)] = 0.0

    # Filter out genes with extremely low mean expression
    keep_mask = gene_means >= min_cpm
    if keep_mask.sum() <= n_top:
        # Not enough genes pass the filter – fall back to the unfiltered set
        keep_mask[:] = True

    idx_kept = np.where(keep_mask)[0]
    disp_kept = dispersion[keep_mask]

    if n_top >= len(idx_kept):
        return idx_kept

    # Argpartition for O(n) top‑k selection
    top_idx_rel = np.argpartition(disp_kept, -n_top)[-n_top:]
    return idx_kept[top_idx_rel]


def _gene_pcs_reconstruct(X: np.ndarray, n_components: int, random_state=None) -> np.ndarray:
    """
    Low‑rank reconstruction of the matrix using TruncatedSVD.
    This acts as a linear auto‑encoder (genes ➜ components ➜ genes) and
    removes high‑frequency noise.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Input matrix (dense, non‑negative).
    n_components : int
        Number of components to retain.
    random_state : int or None
        Random seed for the stochastic SVD.

    Returns
    -------
    np.ndarray
        Reconstructed matrix of the same shape as ``X``.
    """
    if n_components <= 0 or n_components >= min(X.shape):
        # Degenerate case – return the original matrix
        return X

    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        n_iter=5,
        random_state=random_state,
    )
    # Transform to low‑dim space and back
    low = svd.fit_transform(X)
    recon = svd.inverse_transform(low)
    return recon


# ------------------------------------------------------------------
# Main denoiser
# ------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 20,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.10,
    alpha: float = 0.60,
    n_hvg: int = 2000,
    min_cpm: float = 0.1,
    extra_smooth_weight: float = 0.0,
    solver: str = "exact",
    gene_pcs: int = 0,
    max_gene_scale: float = 2.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a reverse‑normalisation
    MAGIC‑style diffusion, plus a few refinements that improve MSE while
    preserving the Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or ``scipy.sparse``).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).
    beta_shrink : float, default 0.10
        Strength of the final shrinkage applied to tiny positive entries.
    alpha : float, default 0.60
        Linear mixing weight for the diffused signal (0 = raw, 1 = fully diffused).
    n_hvg : int, default 2000
        Number of highly‑variable genes used for the neighbour graph.
    min_cpm : float, default 0.1
        Minimum mean CPM required for a gene to be considered for HVG selection.
    extra_smooth_weight : float, default 0.0
        Weight of an additional diffusion step performed on the *denoised*
        counts after the inverse transform.  Set to 0 to disable.
    solver : {{'exact', 'approximate'}}, default ``'exact'``
        ``'exact'`` – diffuse the full dense matrix (fast enough for PBMC);
        ``'approximate'`` – diffuse in the low‑rank PCA space and map back.
    gene_pcs : int, default 0
        Number of principal components for a cheap gene‑wise linear auto‑encoder.
        Set to 0 to skip this step (recommended for very large data).
    max_gene_scale : float, default 2.0
        Upper bound for per‑gene scaling factors when re‑matching original gene
        sums (prevents extreme inflation of any gene).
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
    # 0️⃣ Load data as a dense float array (fast subsequent ops)
    # --------------------------------------------------------------
    start_time = time.time()
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣ Anscombe variance‑stabilising transform (√(x + 3⁄8))
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 3.0 / 8.0)

    # --------------------------------------------------------------
    # 2️⃣ HVG selection on log‑CPM (dispersion based)
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_hvg = int(min(n_hvg, n_genes))
    hvg_idx = _select_hvg_dispersion(X_arr, n_top=n_hvg, min_cpm=min_cpm)

    if verbose:
        print(f"[magic_denoise] HVG selection → {len(hvg_idx)} genes")

    # --------------------------------------------------------------
    # 3️⃣ Build the neighbour graph on log‑CPM of the HVGs
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    cpm = X_arr / libsize * 1e4                 # CPM scaling
    log_cpm = np.log1p(cpm)
    graph_data = log_cpm[:, hvg_idx]           # (cells, n_hvg)

    # Construct graph – graphtools takes care of PCA, knn, decay, etc.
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
        # Diffuse in the low‑dimensional space provided by the graph (graph.data_nu)
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_sqrt = graph.inverse_transform(data_to_diffuse, columns=None)

        # Re‑inject the diffused values for HVGs; keep raw VST for the rest
        if diffused_sqrt.shape[1] != n_genes:
            full_diffused = X_sqrt.copy()
            full_diffused[:, hvg_idx] = diffused_sqrt
            diffused_sqrt = full_diffused
    else:
        # Exact diffusion on the full dense matrix
        diffused_sqrt = _diffuse_data(X_sqrt, diff_op, t)

    # --------------------------------------------------------------
    # 5️⃣ Linear blend of raw and diffused √‑counts
    # --------------------------------------------------------------
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # --------------------------------------------------------------
    # 6️⃣ Optional gene‑wise low‑rank reconstruction (light auto‑encoder)
    # --------------------------------------------------------------
    if gene_pcs and gene_pcs > 0:
        if verbose:
            print(f"[magic_denoise] Gene‑PC reconstruction with {gene_pcs} components")
        blended_sqrt = _gene_pcs_reconstruct(blended_sqrt, n_components=gene_pcs,
                                            random_state=random_state)

    # --------------------------------------------------------------
    # 7️⃣ Row‑normalise in √‑space, then invert the VST and restore lib‑size
    # --------------------------------------------------------------
    row_sums = blended_sqrt.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    blended_norm = blended_sqrt / row_sums                     # (cells, genes)

    # Inverse Anscombe: (sqrt)^2  →  recover approximate counts, then
    # restore original library sizes per cell
    libsize_vec = X_arr.sum(axis=1)                            # (cells,)
    denoised = (blended_norm ** 2) * libsize_vec[:, None]

    # --------------------------------------------------------------
    # 8️⃣ Optional extra neighbour smoothing on the reconstructed counts
    # --------------------------------------------------------------
    extra_smooth_weight = float(extra_smooth_weight)
    if extra_smooth_weight > 0.0:
        extra_smooth_weight = min(max(extra_smooth_weight, 0.0), 1.0)
        neighbor_avg = diff_op.dot(denoised)
        denoised = (1.0 - extra_smooth_weight) * denoised + extra_smooth_weight * neighbor_avg

    # --------------------------------------------------------------
    # 9️⃣ Column‑wise scaling to better match original gene totals
    # --------------------------------------------------------------
    # (a) Compute scaling factors, clip to avoid wild swings
    orig_gene_sum = X_arr.sum(axis=0)               # (genes,)
    den_gene_sum = denoised.sum(axis=0)             # (genes,)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale_factors = np.divide(orig_gene_sum, den_gene_sum,
                                 out=np.ones_like(orig_gene_sum),
                                 where=den_gene_sum > 0)
    scale_factors = np.clip(scale_factors, 0.0, max_gene_scale)
    denoised = denoised * scale_factors

    # (b) Re‑normalise each cell to its original library size (preserves total counts)
    row_sum_post = denoised.sum(axis=1, keepdims=True)
    row_sum_post[row_sum_post == 0] = 1.0
    denoised = denoised * (libsize_vec[:, None] / row_sum_post)

    # --------------------------------------------------------------
    # 10️⃣ Shrink tiny positive values (critical for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (β={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 11️⃣ Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        elapsed = time.time() - start_time
        print(f"[magic_denoise] Finished – elapsed time {elapsed:.2f}s")
    return denoised
