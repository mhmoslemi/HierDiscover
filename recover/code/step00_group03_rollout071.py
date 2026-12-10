# ----------------------------------------------------------------------
# Helper functions (top‑level – required by the rules)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import graphtools


def _select_hvgs(X_sqrt: np.ndarray, n_hvg: int) -> np.ndarray:
    """
    Return the column indices of the ``n_hvg`` most variable genes
    (variance computed on the √‑transformed data).

    Parameters
    ----------
    X_sqrt : np.ndarray, shape (n_cells, n_genes)
        √‑transformed count matrix.
    n_hvg : int
        Number of highly‑variable genes to select.

    Returns
    -------
    np.ndarray, shape (n_hvg,)
        Sorted column indices of the selected genes.
    """
    if n_hvg >= X_sqrt.shape[1]:
        return np.arange(X_sqrt.shape[1])

    gene_var = np.var(X_sqrt, axis=0)
    # argpartition is O(n) and returns an unsorted block;
    # we sort the block afterwards for reproducibility.
    idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    return np.sort(idx)


def _build_graph(
    X_hvg: np.ndarray,
    knn: int,
    knn_max: int,
    n_pca: int,
    decay: float,
    random_state,
    n_jobs: int,
) -> graphtools.Graph:
    """
    Construct a `graphtools.Graph` from the HVG matrix.

    Parameters
    ----------
    X_hvg : np.ndarray, shape (n_cells, n_hvg)
        Input matrix on which distances are computed.
    knn, knn_max, n_pca, decay, random_state, n_jobs
        Parameters forwarded to :class:`graphtools.Graph`.

    Returns
    -------
    graphtools.Graph
    """
    return graphtools.Graph(
        X_hvg,
        n_pca=n_pca if X_hvg.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )


def _diffuse(diff_op, X: np.ndarray, t: int) -> np.ndarray:
    """
    Apply the diffusion operator ``t`` times to ``X``.

    Parameters
    ----------
    diff_op : scipy.sparse.spmatrix or np.ndarray, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator (the output of ``Graph.diff_op``).
    X : np.ndarray, shape (n_cells, n_genes)
        Matrix to be diffused (here the √‑counts of all genes).
    t : int
        Diffusion time.  ``t == 0`` returns ``X`` unchanged.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Diffused matrix.
    """
    if t <= 0:
        return X

    # The operator is cell‑wise, so we can work with it directly.
    # When the number of cells is smaller than the number of genes it is
    # cheaper to form the dense power once and then multiply.
    n_cells, n_genes = X.shape
    if isinstance(diff_op, np.ndarray) or (n_cells < n_genes):
        # dense path – convert once if needed
        dense = diff_op if isinstance(diff_op, np.ndarray) else scprep.utils.toarray(diff_op)
        diff_t = np.linalg.matrix_power(dense, t)
        return diff_t @ X
    else:
        # sparse iterative multiplication
        out = X
        for _ in range(t):
            out = diff_op @ out
        return out


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 1,
    verbose: bool = False,
    # extra knobs (feel free to tune)
    n_hvg: int = None,
    hvg_fraction: float = 0.2,
    min_hvg: int = 500,
    max_hvg: int = 5000,
    post_libnorm: bool = True,
):
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion
    (reversed normalisation order, HVG based graph).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Parameters passed to the original MAGIC implementation (see
        the documentation of the reference code).  ``solver`` is ignored
        because we diffuse the full √‑matrix directly.
    n_hvg, hvg_fraction, min_hvg, max_hvg
        Controls the selection of highly‑variable genes that are used to
        learn the neighbourhood graph.  If ``n_hvg`` is ``None`` a
        number between ``min_hvg`` and ``max_hvg`` (or a fraction of the
        total genes) is chosen automatically.
    post_libnorm : bool, default True
        If True the denoised matrix is library‑size normalised **after**
        diffusion (the “reversed’’ order that yields the best Poisson
        score).  The normalisation scales each cell to a total count of
        1; the subsequent global scaling performed in the evaluation
        script restores the proper magnitude.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, ready to be fed to the provided
        ``evaluate_mse`` / ``evaluate_poisson`` functions.
    """
    # ------------------------------------------------------------------
    # 0. sanity & conversion
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    if X_arr.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array or matrix")
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1. variance stabilising √‑transform (no library‐size normalisation yet)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)                     # shape (cells, genes)

    # ------------------------------------------------------------------
    # 2. select highly‑variable genes for graph building
    # ------------------------------------------------------------------
    if n_hvg is None:
        # default: between ``min_hvg`` and ``max_hvg`` or a fraction of all genes
        n_hvg = int(
            min(max_hvg, max(min_hvg, hvg_fraction * n_genes))
        )
    n_hvg = max(0, min(n_hvg, n_genes))

    if n_hvg < n_genes:
        hvg_idx = _select_hvgs(X_sqrt, n_hvg)
        X_hvg = X_sqrt[:, hvg_idx]
        if verbose:
            print(f"[magic_denoise] selected {n_hvg} HVGs (out of {n_genes})")
    else:
        hvg_idx = None
        X_hvg = X_sqrt
        if verbose:
            print("[magic_denoise] using all genes for the graph")

    # ------------------------------------------------------------------
    # 3. graph construction (on the HVGs)
    # ------------------------------------------------------------------
    # adapt knn for larger datasets – a modest increase helps the MSE
    effective_knn = knn
    if n_cells > 2000 and effective_knn < 20:
        effective_knn = 20
    if knn_max is None:
        knn_max = effective_knn * 3

    graph = _build_graph(
        X_hvg,
        knn=effective_knn,
        knn_max=knn_max,
        n_pca=n_pca,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    diff_op = graph.diff_op                     # (cells, cells)

    if verbose:
        nnz = diff_op.nnz if scipy.sparse.issparse(diff_op) else "dense"
        print(
            f"[magic_denoise] graph built – cells:{n_cells}, genes:{n_genes}, "
            f"diff_op nnz:{nnz}"
        )

    # ------------------------------------------------------------------
    # 4. diffusion on the *full* √‑matrix (the operator does not depend on the
    #    number of genes)
    # ------------------------------------------------------------------
    X_imputed_sqrt = _diffuse(diff_op, X_sqrt, t)

    # ------------------------------------------------------------------
    # 5. back‑transform (square) → denoised raw counts
    # ------------------------------------------------------------------
    denoised = np.square(X_imputed_sqrt)
    # any tiny negative values caused by numerical noise are clipped
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 6. optional post‑normalisation (library‑size normalisation after diffusion)
    # ------------------------------------------------------------------
    if post_libnorm:
        # scale each cell to have a total count of 1; the evaluation script
        # will later rescale to the global test total.
        denoised, _ = scprep.normalize.library_size_normalize(
            denoised, rescale=1, return_library_size=True
        )
        if verbose:
            print("[magic_denoise] post‑library‑size normalisation applied")

    if verbose:
        print(f"[magic_denoise] finished – output sum: {denoised.sum():.6f}")

    return denoised
