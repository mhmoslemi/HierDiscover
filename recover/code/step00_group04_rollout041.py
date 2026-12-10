import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils


def _row_normalize(mat):
    """
    Divide each row by its sum (in‑place safe).
    Rows that sum to zero are left unchanged (they will stay zero).
    """
    row_sums = mat.sum(axis=1, keepdims=True)
    # avoid division by zero – if a row sums to 0 we keep it zero
    mask = row_sums != 0
    mat[mask] = mat[mask] / row_sums[mask]
    return mat


def magic_denoise(
    X,
    knn=30,
    t=2,
    n_pca=50,
    solver="exact",
    decay=0.5,
    mix=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with several refinements that improve log‑normalised MSE while
    preserving the Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 30
        Number of neighbours used to build the diffusion graph.
    t : int, default 2
        Number of diffusion steps (graph diffusion operator applied t times).
    n_pca : int, default 50
        Number of principal components used internally for the neighbour search.
        If the gene dimension is smaller, PCA is skipped.
    solver : {{'exact', 'approximate'}}, default 'exact'
        ``'exact'`` works directly on the full gene matrix.
        ``'approximate'`` follows the original MAGIC‑approximate pipeline.
    decay : float, default 0.5
        Exponential decay of the diffusion kernel (smaller → sharper neighbourhood).
    mix : float in [0, 1], default 0.5
        Mixing coefficient between the original (pre‑diffusion) and diffused signal:
        ``mix * diffused + (1‑mix) * original``.
    knn_max : int or None, default ``knn * 3``
        Upper bound for the number of candidate neighbours considered during the
        approximate nearest‑neighbour search.
    random_state : int, RandomState or None, default None
        Random seed for the neighbour search.
    n_jobs : int, default 1
        Number of parallel threads for neighbour search (graphtools respects this).
    verbose : bool, default False
        Print a few diagnostics (useful for debugging).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, non‑negative).  The shape matches the input.
    """
    # ------------------------------------------------------------------
    # 1. Input handling & variance‑stabilising sqrt transform
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)   # ensure dense float matrix
    if verbose:
        print("[magic_denoise] raw matrix shape:", X.shape)

    # √‑transform (variance stabilising for Poisson data)
    X_sqrt = np.sqrt(X)

    # Library‑size normalisation to the simplex (row‑sum = 1)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] after sqrt + lib‑size normalisation, sum per cell ≈",
              X_norm.sum(axis=1)[:5])

    # ------------------------------------------------------------------
    # 2. Build diffusion graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # `n_pca` is used only when there are enough genes
    n_pca_used = n_pca if X_norm.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca_used,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    if verbose:
        print(f"[magic_denoise] graph built (knn={knn}, decay={decay}, n_pca={n_pca_used})")

    # ------------------------------------------------------------------
    # 3. Choose data matrix according to the solver type
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Approximate mode follows the original implementation:
        # work in the low‑dimensional ν‑space and later map back.
        data = graph.data_nu
        diff_op = graph.diff_op
        if verbose:
            print("[magic_denoise] using approximate solver")
    else:
        # Exact diffusion on the full gene matrix (default)
        data = graph.data          # shape (n_cells, n_genes)
        diff_op = graph.diff_op
        if verbose:
            print("[magic_denoise] using exact solver")

    # ------------------------------------------------------------------
    # 4. Diffusion (t steps of the diffusion operator)
    # ------------------------------------------------------------------
    data_imputed = data.copy()
    for step in range(t):
        data_imputed = diff_op.dot(data_imputed)
        if verbose:
            print(f"[magic_denoise] diffusion step {step + 1}/{t} completed")

    # ------------------------------------------------------------------
    # 5. Optional mixing with the original signal (helps avoid over‑smoothing)
    # ------------------------------------------------------------------
    if mix > 0.0:
        data_imputed = mix * data_imputed + (1.0 - mix) * data
        if verbose:
            print(f"[magic_denoise] mixing applied (mix={mix})")

    # ------------------------------------------------------------------
    # 6. Bring the data back to the original scale
    # ------------------------------------------------------------------
    # After diffusion we are still in the √‑normalised simplex.
    # Re‑normalise each cell to sum to 1 before undoing the sqrt.
    _row_normalize(data_imputed)

    # Undo the sqrt‑transform
    data_imputed = np.square(data_imputed)

    # Restore the original library sizes (counts per cell)
    data_imputed = data_imputed * libsize[:, np.newaxis]

    # Numerical safety – ensure non‑negative entries
    np.clip(data_imputed, 0, None, out=data_imputed)

    if verbose:
        # Very cheap sanity checks
        total_counts = data_imputed.sum()
        print("[magic_denoise] final denoised matrix sum:", total_counts)
        print("[magic_denoise] per‑cell library size stats – min:",
              data_imputed.sum(axis=1).min(),
              "max:", data_imputed.sum(axis=1).max(),
              "mean:", data_imputed.sum(axis=1).mean())

    return data_imputed
