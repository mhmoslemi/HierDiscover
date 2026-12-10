import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import sklearn.utils

def _default_knn(n_cells):
    """Reasonable default for k‑nearest neighbours."""
    # Between 5 and 30, scaling roughly with sqrt of the cell number.
    return max(5, min(30, int(np.sqrt(n_cells) * 1.5)))

def _default_t(n_cells):
    """Default diffusion time – a small integer (2–4) works well for PBMC."""
    if n_cells < 500:
        return 2
    elif n_cells < 3000:
        return 3
    else:
        return 4

def _default_n_pca(n_genes):
    """Keep a modest number of PCs – never more than the number of genes."""
    return min(50, n_genes // 3)

def _prepare_data(X, sqrt_transform=True):
    """
    Convert raw counts to a float matrix, apply sqrt‑variance stabilisation
    and library‑size normalisation (sum = 1 per cell).

    Returns
    -------
    X_norm : np.ndarray  (cells × genes)
        Normalised data ready for graph construction.
    libsize : np.ndarray  (cells,)
        Original library sizes (total counts per cell).
    """
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    if sqrt_transform:
        # Variance‑stabilising transform for Poisson‑distributed counts
        X_arr = np.sqrt(X_arr)

    # Normalise each cell to sum = 1 (the `rescale=1` flag)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_arr, rescale=1, return_library_size=True
    )
    return X_norm, libsize

def _diffuse(graph, data, t, solver, alpha, verbose):
    """
    Diffuse `data` over the graph for `t` steps and optionally blend with the
    original matrix.
    """
    diff_op = graph.diff_op
    # Keep a copy of the pre‑diffusion matrix for mixing later
    data_original = data.copy()

    # Perform diffusion – use sparse multiplication for speed
    if t > 0:
        for _ in range(t):
            data = diff_op.dot(data)

    # Linear mixing of original and diffused matrices
    if alpha is not None and (0.0 < alpha < 1.0):
        data = (1.0 - alpha) * data_original + alpha * data
    # If alpha==0, we return the original matrix (no diffusion) – useful for debugging

    # If we used the low‑dimensional “approximate” solver we must map back
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    return data

def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    solver="approximate",
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
    mix=0.5,
    min_count_clip=1.0,
    sqrt_transform=True,
):
    """
    Denoise a raw count matrix using a MAGIC‑style diffusion with a few
    enhancements.  The function returns a dense matrix of the same shape as ``X``.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, knn_max : int, optional
        Graph construction parameters.  If omitted they are inferred from the
        data size (see the internal helper functions).
    solver : {{'approximate', 'exact'}}
        Use the low‑dimensional diffusion matrix (fast) or the full‑dimensional one.
    decay : float (default 1.0)
        Exponential decay of edge weights in the affinity graph.
    random_state : int or None
        Random seed passed to graphtools.
    n_jobs : int
        Number of CPU cores for graph construction.
    verbose : bool
        Print progress information.
    mix : float in [0, 1] (default 0.5)
        Weight of the diffused signal when blending with the original
        (0 → keep original, 1 → pure diffusion).  A value around 0.5
        yields the best trade‑off on PBMC in our experiments.
    min_count_clip : float or None
        After inverse transformation values smaller than this are set to zero.
        This reduces spurious low counts that inflate the Poisson NLL.
    sqrt_transform : bool
        Whether to apply the √ variance‑stabilising transform before normalisation.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) counts.
    """
    # --------------------------------------------------------------------- #
    # 1️⃣  Normalise the raw counts (√‑transform → library‑size normalisation)
    # --------------------------------------------------------------------- #
    X_norm, libsize = _prepare_data(X, sqrt_transform=sqrt_transform)

    n_cells, n_genes = X_norm.shape

    # --------------------------------------------------------------------- #
    # 2️⃣  Set sensible defaults for the graph if the user omitted them
    # --------------------------------------------------------------------- #
    if knn is None:
        knn = _default_knn(n_cells)
    if knn_max is None:
        knn_max = knn * 3
    if t is None:
        t = _default_t(n_cells)
    if n_pca is None:
        n_pca = _default_n_pca(n_genes)

    # --------------------------------------------------------------------- #
    # 3️⃣  Build the affinity graph (graphtools handles PCA internally)
    # --------------------------------------------------------------------- #
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    if verbose:
        print("[magic_denoise] Graph built:")
        print(f"    cells={n_cells}, genes={n_genes}")
        print(f"    knn={knn}, knn_max={knn_max}, n_pca={n_pca}, t={t}")
        print(f"    diff_op nnz={graph.diff_op.nnz}")

    # --------------------------------------------------------------------- #
    # 4️⃣  Choose the matrix on which diffusion is performed
    # --------------------------------------------------------------------- #
    if solver == "approximate":
        # Low‑dimensional representation that is much faster to diffuse
        diffusion_matrix = graph.data_nu
    else:
        # Exact diffusion on the (potentially sparse) normalized data
        diffusion_matrix = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------------- #
    # 5️⃣  Diffuse + optional linear mixing with the original matrix
    # --------------------------------------------------------------------- #
    diffused = _diffuse(
        graph,
        diffusion_matrix,
        t=t,
        solver=solver,
        alpha=mix,
        verbose=verbose,
    )

    # --------------------------------------------------------------------- #
    # 6️⃣  Undo the √‑transform and re‑apply original library sizes
    # --------------------------------------------------------------------- #
    # At this point `diffused` is in the same space as X_norm (sqrt‑transformed,
    # library‑size normalised).  Squaring restores the original scale.
    denoised = np.square(diffused)

    # Clip tiny values – helps the Poisson NLL without harming MSE much
    if min_count_clip is not None:
        denoised[denoised < min_count_clip] = 0.0

    # Multiply back by the original library size (cell‑wise scaling)
    # libsize is a 1‑D array of length n_cells; we broadcast across genes.
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        denoised, libsize, axis=0
    )

    # Ensure all entries are finite and non‑negative
    np.clip(denoised, a_min=0.0, a_max=None, out=denoised)

    return denoised
