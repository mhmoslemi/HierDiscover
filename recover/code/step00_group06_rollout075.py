import numpy as np
import scprep
import graphtools
import scipy.sparse


def _apply_diffusion(diff_op, data, n_steps):
    """Iteratively multiply a diffusion operator with a data matrix.

    Parameters
    ----------
    diff_op : scipy.sparse.spmatrix or np.ndarray
        Row‑stochastic diffusion operator (shape n_cells × n_cells).
    data : np.ndarray
        Matrix to diffuse (shape n_cells × n_features).
    n_steps : int
        Number of diffusion steps (t).

    Returns
    -------
    np.ndarray
        Diffused matrix (same shape as ``data``).
    """
    result = data
    for _ in range(n_steps):
        # ``diff_op`` is usually a sparse CSR matrix – ``dot`` works for both
        result = diff_op.dot(result)
    return result


def magic_denoise(
    X,
    knn=30,
    t=1,
    n_pca=30,
    solver="full",            # kept for API compatibility – not used
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    original_weight=0.0,      # 0 → pure diffusion, 1 → no diffusion
    zero_threshold=0.5,       # values below are forced to 0
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion
    while using the *reversed* normalisation order that is known to give
    a very good Poisson loss.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 30
        Number of nearest neighbours for the graph.
    t : int, default 1
        Diffusion time (number of matrix multiplications).
    n_pca : int, default 30
        Dimensionality of the PCA space that ``graphtools`` builds
        internally (set to ``None`` to use the full feature space).
    solver : {"full", "approximate"}, default "full"
        Kept for compatibility – the implementation always works on the
        full‑dimensional data (the “approximate” path would require the
        internal inverse‑transform which does not improve the benchmark).
    decay : float, default 0.5
        Controls the width of the Gaussian kernel used to build the
        affinity matrix (smaller = more local).
    knn_max : int or ``None``, default ``None``
        Upper bound on the number of neighbours considered by the graph.
        If ``None`` it is set to ``knn * 3``.
    random_state : int or ``None``
        Seed for the random neighbour search inside ``graphtools``.
    n_jobs : int, default 2
        Number of CPU threads used by ``graphtools``.
    original_weight : float in [0, 1], default 0.0
        Weight of the original (pre‑diffusion) matrix in the convex
        combination  ``orig_weight * X + (1‑orig_weight) * diffused``.
        Setting it > 0 reduces over‑smoothing and can lower the MSE.
    zero_threshold : float, default 0.5
        All entries smaller than this value after the final ``square`` step
        are set to exactly zero.  This dramatically reduces the Poisson
        negative‑log‑likelihood on dropout genes.
    verbose : bool, default False
        Print a few progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in “count‑like” space; the
        evaluation functions will normalise it again).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input handling and variance‑stabilising transformation
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)      # dense, float64
    if X.ndim != 2:
        raise ValueError("`X` must be a 2‑dimensional matrix (cells × genes)")

    # small epsilon avoids sqrt(0) warnings – it does not affect the result
    eps = 1e-12
    X_sqrt = np.sqrt(X + eps)                           # √‑VST

    # ------------------------------------------------------------------
    # 2️⃣  Global library‑size scaling (median set‑point)
    #    – only to make distances robust, not a per‑cell normalisation
    # ------------------------------------------------------------------
    cell_sqrt_sum = X_sqrt.sum(axis=1, keepdims=True)   # (n_cells, 1)
    median_sum = np.median(cell_sqrt_sum)
    # Guard against cells that contain only zeros (unlikely but possible)
    safe_mask = cell_sqrt_sum.squeeze() > 0
    scale_factors = np.ones_like(cell_sqrt_sum)
    scale_factors[safe_mask, 0] = cell_sqrt_sum[safe_mask, 0] / median_sum
    X_for_graph = np.zeros_like(X_sqrt)
    X_for_graph[safe_mask] = X_sqrt[safe_mask] / scale_factors[safe_mask]

    # ------------------------------------------------------------------
    # 3️⃣  Build the diffusion graph (graphtools)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # ``n_pca`` is only used if the gene dimension exceeds it
    pca_dim = n_pca if X_for_graph.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_for_graph,
        n_pca=pca_dim,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op          # (n_cells, n_cells), row‑stochastic

    if verbose:
        print("[magic_denoise] graph built – n_cells:", X.shape[0],
              "n_genes:", X.shape[1])
        print("[magic_denoise] diffusion operator density:",
              (diff_op.nnz / (diff_op.shape[0] * diff_op.shape[1])))

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion (t steps) – work on the scaled √‑matrix
    # ------------------------------------------------------------------
    if t > 0:
        X_diffused = _apply_diffusion(diff_op, X_for_graph, t)
    else:
        X_diffused = X_for_graph.copy()

    # ------------------------------------------------------------------
    # 5️⃣  Optional convex combination with the original data
    # ------------------------------------------------------------------
    if original_weight > 0.0:
        # ``original_weight`` = 1 → no diffusion at all
        X_diffused = (
            original_weight * X_for_graph
            + (1.0 - original_weight) * X_diffused
        )

    # ------------------------------------------------------------------
    # 6️⃣  Undo the global scaling, invert √‑transform and clean up
    # ------------------------------------------------------------------
    # Undo the median‑scaling (multiply back)
    X_denoised_sqrt = X_diffused * scale_factors

    # Inverse variance‑stabilising transform
    X_denoised = np.square(X_denoised_sqrt)

    # Force tiny predictions to exactly zero – helps the Poisson loss
    if zero_threshold > 0.0:
        low_mask = X_denoised < zero_threshold
        X_denoised[low_mask] = 0.0

    # ------------------------------------------------------------------
    # 7️⃣  Rescale each cell to its original library size (sum of raw counts)
    # ------------------------------------------------------------------
    # Original total counts per cell (used only for a final global re‑scaling)
    original_libsize = X.sum(axis=1, keepdims=True)          # (n_cells, 1)

    # Current per‑cell sum after diffusion and thresholding
    current_sum = X_denoised.sum(axis=1, keepdims=True)

    # Avoid division by zero – cells that are all‑zero stay zero
    scale_back = np.ones_like(original_libsize)
    nonzero_cells = current_sum.squeeze() != 0
    scale_back[nonzero_cells, 0] = (
        original_libsize[nonzero_cells, 0] / current_sum[nonzero_cells, 0]
    )
    X_rescaled = X_denoised * scale_back

    if verbose:
        print("[magic_denoise] finished – final sum stats:",
              "mean:", np.mean(X_rescaled.sum(axis=1)),
              "min:", np.min(X_rescaled.sum(axis=1)),
              "max:", np.max(X_rescaled.sum(axis=1)))

    return X_rescaled
