import numpy as np
import scipy.sparse as sp
import scprep
import scprep.normalize
import scprep.utils
import graphtools
import scanpy as sc
import anndata


def _select_hvg_by_dispersion(X_dense: np.ndarray, n_hvg: int = 2000,
                              min_mean: float = 0.1) -> np.ndarray:
    """
    Simple highly‑variable‑gene selection.
    Uses variance‑to‑mean dispersion on raw counts and keeps the top `n_hvg`
    genes with mean ≥ `min_mean`.

    Parameters
    ----------
    X_dense : np.ndarray, shape (n_cells, n_genes)
        Raw count matrix (dense).
    n_hvg : int, optional (default=2000)
        Number of genes to keep.
    min_mean : float, optional (default=0.1)
        Minimum mean expression to be considered.

    Returns
    -------
    idx : np.ndarray
        Integer indices of the selected HVGs (length = n_hvg, unless the matrix
        contains fewer genes).
    """
    # Compute gene‑wise statistics
    gene_means = X_dense.mean(axis=0)
    gene_vars = X_dense.var(axis=0)
    eps = 1e-12
    dispersion = gene_vars / (gene_means + eps)

    # Filter low‑expressed genes first
    mask = gene_means >= min_mean
    if mask.sum() < n_hvg:
        # Not enough genes pass the filter – just take the top by dispersion
        candidates = np.arange(X_dense.shape[1])
    else:
        candidates = np.where(mask)[0]

    # Sort candidates by dispersion (high → low)
    sorted_idx = candidates[np.argsort(dispersion[candidates])[::-1]]
    n_sel = min(n_hvg, len(sorted_idx))
    return sorted_idx[:n_sel]


def magic_denoise(
    X,
    knn: int = 20,
    t: int = 2,
    n_hvg: int = 2000,
    n_pca: int = 30,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    threshold: float = 0.0,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with several practical enhancements (HVG selection, exact diffusion,
    adjusted defaults).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (sparse or dense).
    knn : int, default 20
        Number of neighbours for the k‑NN graph.
    t : int, default 2
        Number of diffusion steps to ensemble (average 1 … t).
    n_hvg : int, default 2000
        Number of highly‑variable genes used for graph construction.
    n_pca : int, default 30
        If >0, PCA is applied internally to the HVG matrix before building the
        graph.  Set to ``None`` to skip PCA.
    solver : {"exact", "approximate"}, default "exact"
        Diffusion mode.  “exact” uses the full data matrix (no low‑rank
        approximation) – this is the recommended setting for best MSE.
    decay : float, default 1.0
        Exponential decay for the affinity kernel.
    knn_max : int or None, default None
        Upper bound on neighbours examined when building the graph.
    random_state : int or None, default None
        Seed for stochastic parts of graph construction.
    n_jobs : int, default 1
        Number of threads used inside graphtools.
    verbose : bool, default False
        Print diagnostic information.
    threshold : float, default 0.0
        Soft‑threshold applied after inverse transform; values below this are
        set to zero.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix – same shape as the input.
    """
    # ------------------------------------------------------------------ #
    # 0. Basic sanity checks
    # ------------------------------------------------------------------ #
    if t < 1:
        raise ValueError("`t` must be >= 1")
    if solver not in {"exact", "approximate"}:
        raise ValueError("`solver` must be 'exact' or 'approximate'")
    if knn_max is None:
        knn_max = knn * 5

    # ------------------------------------------------------------------ #
    # 1. Load data, ensure dense float64 for the sqrt‑transform
    # ------------------------------------------------------------------ #
    X_dense = scprep.utils.toarray(X).astype(np.float64)          # (cells, genes)

    # Keep a copy of the raw library sizes (total UMIs per cell) – not used for
    # the final scaling (the Poisson‑norm uses only a global factor), but handy
    # for diagnostics.
    libsize_counts = X_dense.sum(axis=1)                        # shape (cells,)

    # ------------------------------------------------------------------ #
    # 2. Variance‑stabilising sqrt transform + row‑wise normalisation
    # ------------------------------------------------------------------ #
    X_sqrt = np.sqrt(X_dense)                                   # sqrt‑VST
    # Normalise each row to sum = 1  (store the original sqrt‑library size)
    X_norm_full, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )  # X_norm_full.shape == X_dense.shape

    # ------------------------------------------------------------------ #
    # 3. Select highly‑variable genes (HVGs) *for the graph only*
    # ------------------------------------------------------------------ #
    n_cells, n_genes = X_dense.shape
    if n_hvg is None or n_hvg >= n_genes:
        hvg_idx = np.arange(n_genes)
    else:
        hvg_idx = _select_hvg_by_dispersion(X_dense, n_hvg=n_hvg, min_mean=0.1)

    if verbose:
        print("[magic_denoise] HVG selection: keeping", len(hvg_idx), "genes out of", n_genes)

    # Sub‑matrix of the normalised sqrt data that contains only HVGs
    X_hvg_norm = X_norm_full[:, hvg_idx]

    # ------------------------------------------------------------------ #
    # 4. Build the affinity graph on the HVG space
    # ------------------------------------------------------------------ #
    # Decide whether to apply an extra PCA step inside GraphTools
    pca_dim = n_pca if (n_pca is not None and X_hvg_norm.shape[1] > n_pca) else None

    graph = graphtools.Graph(
        X_hvg_norm,
        n_pca=pca_dim,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # sparse (n_cells, n_cells) row‑stochastic

    # ------------------------------------------------------------------ #
    # 5. Choose data to diffuse – use the *full* normalised sqrt matrix
    # ------------------------------------------------------------------ #
    # For the exact mode we diffuse the full matrix; approximate mode would
    # use graph.data_nu (low‑rank) but we keep exact for best MSE.
    data_to_diffuse = X_norm_full

    # ------------------------------------------------------------------ #
    # 6. Diffusion (ensemble over 1 … t steps)
    # ------------------------------------------------------------------ #
    # Note: diff_op @ X works with a dense right‑hand side.
    cur = diff_op @ data_to_diffuse                     # step 1
    imputed_sum = cur.copy()
    for step in range(2, t + 1):
        cur = diff_op @ cur
        imputed_sum += cur
    data_imputed_norm = imputed_sum / float(t)          # average of steps 1…t

    # ------------------------------------------------------------------ #
    # 7. Inverse transform back to raw‑count scale
    # ------------------------------------------------------------------ #
    # Undo sqrt‑VST
    data_imputed = np.square(data_imputed_norm)

    # Restore the original (sqrt) library size for each cell.
    # This is the exact inverse of the normalisation we performed earlier.
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize_sqrt, axis=0
    )

    # ------------------------------------------------------------------ #
    # 8. Post‑processing
    # ------------------------------------------------------------------ #
    # Numerical issues can lead to tiny negative values – clip.
    np.maximum(data_imputed, 0, out=data_imputed)

    if threshold > 0.0:
        # Soft‑threshold: zero out very small values.
        data_imputed[data_imputed < threshold] = 0.0

    # ------------------------------------------------------------------ #
    # 9. Verbose diagnostics (optional)
    # ------------------------------------------------------------------ #
    if verbose:
        total_counts_before = X_dense.sum()
        total_counts_after = data_imputed.sum()
        print("[magic_denoise] input shape:", X_dense.shape)
        print("[magic_denoise] raw total UMIs:", total_counts_before)
        print("[magic_denoise] denoised total UMIs:", total_counts_after)
        print("[magic_denoise] diff_op density:", diff_op.nnz / (diff_op.shape[0] * diff_op.shape[1]))
        print("[magic_denoise] final min / max:", data_imputed.min(), data_imputed.max())

    # ------------------------------------------------------------------ #
    # 10. Return dense array with the same shape as the input
    # ------------------------------------------------------------------ #
    return data_imputed
