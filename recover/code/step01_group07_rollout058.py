# --------------------------------------------------------------------------- #
#  Helper utilities (top‑level, no closures)
# --------------------------------------------------------------------------- #
import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
from typing import Optional, Union


def _select_hvgs(X: np.ndarray, n_hvg: int) -> np.ndarray:
    """
    Very fast, variance‑over‑mean dispersion based HVG selector.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Normalised (row‑sum = 1) matrix – any float type.
    n_hvg : int
        Number of genes to keep. If n_hvg >= n_genes all genes are returned.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Indices of the selected highly variable genes.
    """
    n_cells, n_genes = X.shape
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes, dtype=int)

    # mean and variance across cells
    gene_means = X.mean(axis=0)
    gene_vars = X.var(axis=0)

    # dispersion = var / mean (zero‑mean genes get zero dispersion)
    with np.errstate(divide="ignore", invalid="ignore"):
        dispersion = np.where(gene_means > 0, gene_vars / gene_means, 0.0)

    # pick the top‑n_hvg indices (argpartition is O(n))
    top_idx = np.argpartition(dispersion, -n_hvg)[-n_hvg:]
    # optional: sort them (mostly for reproducibility / debugging)
    top_idx = top_idx[np.argsort(dispersion[top_idx])[::-1]]
    return top_idx.astype(int)


# --------------------------------------------------------------------------- #
#  Main denoising routine
# --------------------------------------------------------------------------- #
def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 30,
    n_hvg: int = 2000,
    alpha: float = 0.7,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    ensemble: bool = True,
    threshold: float = 0.0,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with a few practical improvements (HVG‑based graph, weighted
    original‑diffused blend, optional soft‑threshold).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 15
        Number of neighbours for the k‑NN graph.
    t : int, default 3
        Maximum diffusion steps. When ``ensemble=True`` the result is the
        average of steps 1…t.
    n_pca : int, default 30
        Number of PCs used internally by graphtools (skipped if the
        feature dimension is smaller).
    n_hvg : int, default 2000
        Number of highly‑variable genes used to construct the graph.
        If the dataset has fewer genes, all genes are used.
    alpha : float, default 0.7
        Weight of the diffused signal in the final blend:
        ``result = alpha*diffused + (1‑alpha)*original``.
        ``alpha=1`` reproduces the pure MAGIC output.
    solver : {"exact", "approximate"}, default "exact"
        Kept for API compatibility – only "exact" is used because it
        yields the best accuracy.  The "approximate" path falls back to
        the exact diffusion on the full matrix.
    decay : float, default 1.0
        Exponential decay for the affinity kernel (as used by graphtools).
    knn_max : int or None, default None
        Upper bound on the number of neighbours examined when building
        the graph.  If ``None`` it is set to ``knn*5``.
    random_state : int or None, default None
        Seed for stochastic parts of the graph construction.
    n_jobs : int, default 2
        Number of threads used inside graphtools.
    verbose : bool, default False
        Print a few sanity‑checks.
    ensemble : bool, default True
        If ``True`` average the diffused matrices for steps 1…t.
    threshold : float, default 0.0
        Soft‑threshold applied after the inverse transform; values below
        ``threshold`` are set to zero.
    **kwargs : dict
        Additional arguments are ignored (kept for forward compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix – same shape as the input.
    """
    # --------------------------------------------------------------- #
    # 1. Imports (local – no side‑effects on import time)
    # --------------------------------------------------------------- #
    import numpy as np
    import graphtools
    import scprep
    import scipy.sparse as sp

    # --------------------------------------------------------------- #
    # 2. Basic sanity checks / parameter handling
    # --------------------------------------------------------------- #
    if knn_max is None:
        knn_max = knn * 5
    if t < 1:
        raise ValueError("`t` must be >= 1")
    if not isinstance(ensemble, bool):
        raise ValueError("`ensemble` must be a bool")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("`alpha` must be in [0, 1]")

    # --------------------------------------------------------------- #
    # 3. Pre‑processing – sqrt‑transform + library‑size normalisation
    # --------------------------------------------------------------- #
    X_dense = scprep.utils.toarray(X).astype(np.float64)

    # Variance‑stabilising square‑root transform
    X_sqrt = np.sqrt(X_dense)

    # Normalise each cell to sum 1 (store the original “sqrt‑library” size)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )  # X_norm rows sum to 1

    # Guard against empty cells (libsize == 0)
    zero_lib = libsize == 0
    if np.any(zero_lib):
        libsize[zero_lib] = 1.0
        X_norm[zero_lib, :] = 0.0

    n_cells, n_genes = X_norm.shape

    # --------------------------------------------------------------- #
    # 4. Gene selection for graph construction (highly variable genes)
    # --------------------------------------------------------------- #
    hvgs = _select_hvgs(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] Using {} HVGs out of {} genes".format(len(hvgs), n_genes))

    X_graph = X_norm[:, hvgs] if len(hvgs) < n_genes else X_norm

    # --------------------------------------------------------------- #
    # 5. Build the affinity graph on the HVG space
    # --------------------------------------------------------------- #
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
    diff_op = graph.diff_op  # sparse (n_cells, n_cells)

    # --------------------------------------------------------------- #
    # 6. Diffusion of the *full* normalised matrix (exact multiplication)
    # --------------------------------------------------------------- #
    # Ensure we are working with a CSR matrix for fast row‑wise ops
    if not sp.isspmatrix_csr(diff_op):
        diff_op = diff_op.tocsr()

    # Step‑1 diffusion
    cur = diff_op.dot(X_norm)  # shape (n_cells, n_genes)
    imputed_sum = cur.copy()

    # Additional steps (if t > 1)
    for step in range(2, t + 1):
        cur = diff_op.dot(cur)
        imputed_sum += cur

    if ensemble:
        X_diffused = imputed_sum / float(t)
    else:
        X_diffused = cur

    # --------------------------------------------------------------- #
    # 7. Blend original and diffused signals (α‑weighting)
    # --------------------------------------------------------------- #
    X_blended = alpha * X_diffused + (1.0 - alpha) * X_norm

    # --------------------------------------------------------------- #
    # 8. Inverse variance‑stabilising transform
    # --------------------------------------------------------------- #
    # Square to revert the sqrt‑transform
    X_sq = np.square(X_blended)

    # Multiply by the original “sqrt‑library” size (row‑wise)
    X_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        X_sq, libsize, axis=0
    )  # shape (n_cells, n_genes)

    # --------------------------------------------------------------- #
    # 9. Post‑processing – non‑negative & optional soft‑threshold
    # --------------------------------------------------------------- #
    np.maximum(X_imputed, 0.0, out=X_imputed)  # clip tiny negatives

    if threshold > 0.0:
        X_imputed[X_imputed < threshold] = 0.0

    # --------------------------------------------------------------- #
    # 10. Verbose diagnostics (optional)
    # --------------------------------------------------------------- #
    if verbose:
        print("[magic_denoise] Input shape:", X_dense.shape)
        print("[magic_denoise] sqrt‑transform sum:", X_sqrt.sum())
        print("[magic_denoise] after lib‑size norm sum:", X_norm.sum())
        print("[magic_denoise] graph: n_cells =", graph.n_vertices, "n_features =", graph.n_features)
        print("[magic_denoise] diff_op density:", diff_op.nnz / (diff_op.shape[0] * diff_op.shape[1]))
        print("[magic_denoise] after diffusion (pre‑inverse) sum:", X_blended.sum())
        print("[magic_denoise] final denoised sum:", X_imputed.sum())
        print("[magic_denoise] final min/max:", X_imputed.min(), X_imputed.max())

    return X_imputed
