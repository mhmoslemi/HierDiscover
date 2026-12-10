import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc


def _choose_solver(n_cells, solver_requested):
    """
    Choose an exact or approximate solver based on the number of cells.
    For small data sets an exact diffusion operator is cheap and more
    accurate, while for larger data sets the Nystrom approximation is
    required for speed.
    """
    if solver_requested in ("exact", "approximate"):
        return solver_requested
    # automatic choice
    return "exact" if n_cells <= 2000 else "approximate"


def _scale_to_library_counts(matrix, target_counts):
    """
    Scale each cell (row) of *matrix* so that its row sum equals the
    corresponding entry in *target_counts* (a 1‑D array of length n_cells).
    Rows that sum to zero are left untouched (they stay zero).
    """
    row_sums = matrix.sum(axis=1, keepdims=True)
    # avoid division by zero
    scale = np.ones_like(row_sums)
    nonzero = row_sums.squeeze() > 0
    # broadcasting the per‑cell scaling factor
    scale[nonzero] = (target_counts[nonzero][:, None] /
                      row_sums[nonzero])
    return matrix * scale


def magic_denoise(
    X,
    knn=5,
    t=3,
    n_pca=100,
    solver="auto",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
    zero_threshold=1.0,
):
    """
    Denoise a raw count matrix with a MAGIC‑style diffusion operator.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw UMI count matrix (dense or sparse).
    knn : int, default 5
        Number of nearest neighbours for the affinity graph.  When
        ``knn`` is left at the default value it is internally increased
        to at least 8 for better smoothing on typical PBMC data.
    t : int, default 3
        Diffusion time (number of operator applications).
    n_pca : int, default 100
        Dimensionality of the PCA space used by graphtools.
    solver : {"auto", "exact", "approximate"}, default "auto"
        Choose the diffusion solver.  ``"auto"`` selects ``"exact"``
        for ≤ 2000 cells and ``"approximate"`` otherwise.
    decay : float, default 1
        Decay parameter passed to the graphtools ``Graph`` constructor.
    knn_max : int or None, default None
        Maximum number of neighbours used in the approximate Nystrom
        construction.  If ``None`` it is set to ``3 * knn``.
    random_state : int or None, default None
        Random seed for the neighbour search.
    n_jobs : int, default 1
        Number of CPU cores for the neighbour search.
    verbose : bool, default False
        Print progress information.
    zero_threshold : float, default 1.0
        After the inverse variance‑stabilising transform, values smaller
        than this are forced to zero (helps Poisson loss).

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (floating point, non‑negative).
    """
    # ------------------------------------------------------------------
    # 1. Basic conversion and bookkeeping
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X.shape

    # original library sizes (total UMI per cell)
    libsize_raw = X.sum(axis=1)          # shape (n_cells,)
    if libsize_raw.ndim == 1:
        libsize_raw = libsize_raw[:, None]   # column vector for broadcasting

    # ------------------------------------------------------------------
    # 2. Variance‑stabilising transform + library‑size normalisation
    # ------------------------------------------------------------------
    # sqrt is a simple variance stabiliser for Poisson counts
    X_sqrt = np.sqrt(X)

    # normalise each cell to unit sum (after sqrt) – this removes
    # library‑size effects before building the affinity graph.
    # ``rescale=1`` forces the sum to one.
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3. Build the affinity graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # If the user kept the default ``knn`` we raise it a little – more
    # neighbours give a smoother representation for typical PBMC data.
    if knn == 5:
        knn = max(knn, 8)

    chosen_solver = _choose_solver(n_cells, solver)

    if verbose:
        print(f"[magic_denoise] Using solver='{chosen_solver}', knn={knn}")

    # graphtools will perform an internal PCA if ``n_pca`` is set.
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 4. Diffusion (t steps)
    # ------------------------------------------------------------------
    # For the Nystrom (approximate) graph the data lives in the reduced
    # space (graph.data_nu).  For the exact graph we use the original
    # (possibly PCA‑reduced) data (graph.data).
    if chosen_solver == "approximate":
        data = graph.data_nu                 # shape (n_cells, n_components)
    else:
        data = graph.data                     # exact coordinates

    diff_op = graph.diff_op                  # usually a row‑stochastic matrix

    # Perform the diffusion.  Using sparse matrix multiplication keeps
    # memory low even for tens of thousands of cells.
    data_imputed = data.copy()
    for step in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # For the approximate case we need to map the low‑dimensional
    # representation back to gene space.
    if chosen_solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5. Inverse variance‑stabilising transform
    # ------------------------------------------------------------------
    # Undo the square‑root transform.
    data_imputed = np.square(data_imputed)

    # ------------------------------------------------------------------
    # 6. Zero‑thresholding  (removes tiny spurious predictions)
    # ------------------------------------------------------------------
    if zero_threshold > 0:
        low_mask = data_imputed < zero_threshold
        if np.any(low_mask):
            data_imputed[low_mask] = 0.0

    # ------------------------------------------------------------------
    # 7. Rescale back to the original library sizes
    # ------------------------------------------------------------------
    # At this point each row sums to something that is *not* the original
    # UMI count.  We enforce the original total counts again (this is
    # the “reversed normalisation” that gives the best Poisson scores).
    data_imputed = _scale_to_library_counts(data_imputed, libsize_raw.ravel())

    # Ensure non‑negativity (numerical noise can produce tiny negatives)
    np.maximum(data_imputed, 0, out=data_imputed)

    if verbose:
        print("[magic_denoise] finished – shape:", data_imputed.shape)

    return data_imputed
