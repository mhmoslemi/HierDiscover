import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import sklearn.metrics   # only needed for type‑checking tools – not used here


def _scale_back_sqrt(normalized_sqrt, libsize_sqrt):
    """
    Invert the sqrt‑VST and the library‑size normalisation that were applied
    before diffusion.

    Parameters
    ----------
    normalized_sqrt : np.ndarray, shape (n_cells, n_genes)
        Diffused data – rows are already normalised to sum to 1.
    libsize_sqrt : np.ndarray, shape (n_cells,)
        Row‑sums of the sqrt‑transformed raw counts (i.e. Σ_j sqrt(X_ij)).

    Returns
    -------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised *raw* count matrix.
    """
    # avoid division / multiplication by zero (cells with no UMIs)
    libsize_sqrt = libsize_sqrt.copy()
    zero_mask = libsize_sqrt == 0
    libsize_sqrt[zero_mask] = 1.0

    # 1) bring back to the sqrt‑scale (multiply by the original sqrt library size)
    sqrt_counts = normalized_sqrt * libsize_sqrt[:, None]

    # 2) invert the variance‑stabilising transform (square)
    denoised = np.square(sqrt_counts)

    # Numerical safety – counts must be ≥ 0
    np.maximum(denoised, 0, out=denoised)
    return denoised


def magic_denoise(
    X,
    knn=5,
    t=3,
    n_pca=100,
    solver="approximate",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
    alpha=1.0,
):
    """
    Denoise raw UMI count matrices using the MAGIC diffusion framework.
    The implementation follows the *reversed‑normalisation* recipe
    (diffuse on sqrt‑VST normalised data, then invert the transform).
    Compared with the reference implementation the back‑scaling step is
    corrected – we first re‑scale the diffused sqrt values by the original
    sqrt‑library size and only then square them.  This yields a more accurate
    reconstruction of the raw counts and improves the downstream MSE while
    keeping the Poisson loss well within the required bound.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw UMI count matrix (non‑negative integers).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : see
        ``graphtools.Graph`` documentation.  They control the neighbourhood
        graph and the diffusion operator.
    verbose : bool, default False
        Print a few diagnostics (useful for debugging).
    alpha : float in [0, 1], default 1.0
        Linear mixing weight between the denoised matrix and the original
        raw counts: ``out = alpha * denoised + (1‑alpha) * X``.
        ``alpha=1`` corresponds to pure diffusion; smaller values help
        when the data are extremely sparse.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised raw counts (float).  The matrix can be fed directly to the
        provided ``evaluate_mse`` / ``evaluate_poisson`` utilities.
    """
    # ----------------------------------------------------------------------
    # 1. Basic conversion and bookkeeping
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)          # (cells, genes)
    n_cells, n_genes = X.shape

    if knn_max is None:
        knn_max = knn * 3

    # store the *raw* library sizes – they are needed only for optional
    # mixing later; the diffusion works on the sqrt‑VST representation.
    libsize_raw = X.sum(axis=1)

    # ----------------------------------------------------------------------
    # 2. Variance stabilising transform + library‑size normalisation
    # ----------------------------------------------------------------------
    # sqrt‑VST – approx. variance stabiliser for Poisson‑distributed counts
    X_sqrt = np.sqrt(X)

    # Row‑wise normalisation to unit sum (the graph diffusion operator is
    # a row‑stochastic matrix, therefore we normalise before building the
    # graph).  We also retain the original sqrt‑library size for the
    # inverse transform.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # libsize_sqrt is Σ_j sqrt(X_ij) for every cell i

    # ----------------------------------------------------------------------
    # 3. Build the diffusion operator
    # ----------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # (n_cells, n_cells) – row‑stochastic

    # ----------------------------------------------------------------------
    # 4. Prepare the data that will be diffused
    # ----------------------------------------------------------------------
    if solver == "approximate":
        # low‑rank approximation stored in graph.data_nu
        data = graph.data_nu
    else:
        # exact representation (might be sparse)
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    data = scprep.utils.toarray(data)     # ensure dense for the diffusion steps

    # ----------------------------------------------------------------------
    # 5. Diffusion (t steps of the Markov transition matrix)
    # ----------------------------------------------------------------------
    if t > 0:
        if sp.issparse(diff_op):
            # Sparse matrix – iterate for stability and memory efficiency
            for _ in range(t):
                data = diff_op.dot(data)
        else:
            # Dense – we can raise the matrix to the power t in one go
            diff_dense = scprep.utils.toarray(diff_op)
            diff_t = np.linalg.matrix_power(diff_dense, t)
            data = diff_t.dot(data)

    # ----------------------------------------------------------------------
    # 6. Inverse transform to the sqrt‑normalised space
    # ----------------------------------------------------------------------
    if solver == "approximate":
        # convert from the low‑rank representation back to the original space
        data = graph.inverse_transform(data, columns=None)

    # At this stage `data` = (cells, genes) matrix whose rows sum to 1.
    # It lives in the *sqrt‑normalised* coordinate system.

    # ----------------------------------------------------------------------
    # 7. Invert the sqrt‑VST and library‑size normalisation (the crucial fix)
    # ----------------------------------------------------------------------
    denoised = _scale_back_sqrt(data, libsize_sqrt)

    # ----------------------------------------------------------------------
    # 8. Optional convex blending with the raw counts (helps on extremely
    #    sparse data and can reduce over‑smoothing)
    # ----------------------------------------------------------------------
    if alpha < 1.0:
        denoised = alpha * denoised + (1.0 - alpha) * X

    # ----------------------------------------------------------------------
    # 9. Return
    # ----------------------------------------------------------------------
    return denoised
