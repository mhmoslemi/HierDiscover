import numpy as np
import scipy.sparse as sp
import scanpy as sc
import anndata
import graphtools
import scprep


def _hvg_mask_raw_counts(X_counts, n_top_genes=2000):
    """
    Compute a boolean mask of highly‑variable genes using Scanpy's HVG routine
    on the *raw* counts matrix.  If the matrix has fewer genes than `n_top_genes`
    the mask contains all genes.
    """
    if X_counts.shape[1] <= n_top_genes:
        return np.ones(X_counts.shape[1], dtype=bool)

    # Scanpy expects an AnnData object; it works with dense or sparse matrices.
    adata = anndata.AnnData(X_counts)
    # Use Seurat v3 dispersion method – fast and robust.
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=n_top_genes,
        flavor="seurat_v3",
        subset=False,
        inplace=True,
    )
    return np.asarray(adata.var["highly_variable"])


def _diffuse_ensemble(diff_op, X, t, ensemble):
    """
    Apply diffusion using the row‑stochastic operator `diff_op`.
    If `ensemble` is True the average of the 1…t steps is returned,
    otherwise the matrix is multiplied `t` times.
    """
    if t == 1:
        return diff_op @ X

    if ensemble:
        cur = diff_op @ X
        imputed_sum = cur.copy()
        for step in range(2, t + 1):
            cur = diff_op @ cur
            imputed_sum += cur
        return imputed_sum / float(t)
    else:
        cur = X
        for _ in range(t):
            cur = diff_op @ cur
        return cur


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 30,
    n_hvg: int | None = 2000,
    solver: str = "exact",  # kept for compatibility – we always use the full operator
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    threshold: float = 0.0,
    transform: str = "log",  # "log" or "sqrt"
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion
    that follows the *reversed normalisation* recipe (denoise first, normalise
    after).  The implementation adds a highly‑variable‑gene pre‑selection and
    an ensemble diffusion step.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 10
        Number of neighbours for the k‑NN graph.
    t : int, default 2
        Maximum number of diffusion steps.
    n_pca : int, default 30
        Number of principal components used inside the graph construction.
    n_hvg : int or None, default 2000
        Number of highly‑variable genes to retain for the graph.  If ``None`` all
        genes are used.
    solver : {"exact", "approximate"}, default "exact"
        Kept for API compatibility – the implementation always uses the exact
        diffusion operator (fast, sparse multiplication).
    decay : float, default 1.0
        Exponential decay for the affinity kernel.
    knn_max : int or None, default None
        Upper bound on neighbours examined when building the graph (defaults to
        ``5*knn``).
    random_state : int or None, default None
        Random seed for stochastic graph‑construction steps.
    n_jobs : int, default 1
        Number of threads to use inside graphtools.
    verbose : bool, default False
        Print basic diagnostics.
    threshold : float, default 0.0
        Soft‑threshold applied after the inverse transform; values below this
        are set to zero.
    transform : {"log", "sqrt"}, default "log"
        Variance‑stabilising transform applied before diffusion.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix.
    """
    # ------------------------------------------------------------------ #
    # 1. Convert to dense float32 – this is the format expected by graphtools
    # ------------------------------------------------------------------ #
    X_dense = scprep.utils.toarray(X).astype(np.float32)

    # Preserve the original library sizes (total counts per cell)
    original_libsize = X_dense.sum(axis=1)  # shape (n_cells,)

    # ------------------------------------------------------------------ #
    # 2. Variance‑stabilising transform (log1p or sqrt)
    # ------------------------------------------------------------------ #
    if transform == "log":
        X_trans = np.log1p(X_dense)
    elif transform == "sqrt":
        X_trans = np.sqrt(X_dense)
    else:
        raise ValueError("`transform` must be either 'log' or 'sqrt'")

    # ------------------------------------------------------------------ #
    # 3. Highly‑variable‑gene selection (only for graph construction)
    # ------------------------------------------------------------------ #
    if n_hvg is not None:
        hvg_mask = _hvg_mask_raw_counts(X_dense, n_top_genes=n_hvg)
        if verbose:
            print("[magic_denoise] HVG selection: keep", hvg_mask.sum(), "of", X_dense.shape[1], "genes")
    else:
        hvg_mask = np.ones(X_dense.shape[1], dtype=bool)

    # Data used for the graph – only the HVGs, still in the transformed space
    X_graph = X_trans[:, hvg_mask]

    # ------------------------------------------------------------------ #
    # 4. Build the k‑NN affinity graph
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 5

    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op  # row‑stochastic sparse matrix (n_cells × n_cells)

    # ------------------------------------------------------------------ #
    # 5. Diffusion of the *full* transformed matrix
    # ------------------------------------------------------------------ #
    # The diffusion operator is independent of the number of genes, therefore we
    # can multiply it with the full (log‑transformed) count matrix.
    imputed = _diffuse_ensemble(diff_op, X_trans, t=t, ensemble=True)

    # ------------------------------------------------------------------ #
    # 6. Inverse variance‑stabilising transform
    # ------------------------------------------------------------------ #
    if transform == "log":
        imputed = np.expm1(imputed)        # back to count‑scale
    else:  # sqrt
        imputed = np.square(imputed)

    # ------------------------------------------------------------------ #
    # 7. Restore original library sizes (per‑cell scaling)
    # ------------------------------------------------------------------ #
    # After the inverse transform the total counts per cell are typically
    # different from the original ones.  We rescale each cell so that the sum
    # matches the original library size.
    current_libsize = imputed.sum(axis=1)
    # Avoid division by zero – for cells that ended up with sum 0 we keep them at 0.
    scale = np.divide(
        original_libsize,
        current_libsize,
        out=np.ones_like(original_libsize, dtype=imputed.dtype),
        where=current_libsize != 0,
    )
    imputed = imputed * scale[:, None]

    # ------------------------------------------------------------------ #
    # 8. Post‑processing – non‑negative & optional soft‑threshold
    # ------------------------------------------------------------------ #
    np.maximum(imputed, 0, out=imputed)  # clip tiny negatives

    if threshold > 0.0:
        imputed[imputed < threshold] = 0.0

    # Ensure we return a dense ``np.ndarray`` with the original shape
    denoised_X = np.asarray(imputed, dtype=np.float64)

    if verbose:
        print("[magic_denoise] Input shape:", X_dense.shape)
        print("[magic_denoise] Transform:", transform)
        print("[magic_denoise] Diffusion steps (t):", t)
        print("[magic_denoise] After inverse transform – min / max:", denoised_X.min(), denoised_X.max())
        print("[magic_denoise] Library‑size scaling – mean scale factor:",
              scale.mean())

    return denoised_X
