import numpy as np
import scprep
import graphtools


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.
    y = sqrt(x + 3/8)
    """
    return np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe(Y: np.ndarray) -> np.ndarray:
    """
    Inverse of the Anscombe transform.
    x̂ = ŷ² – 3/8  (negative values are clipped to 0)
    """
    X_hat = np.square(Y) - 3.0 / 8.0
    X_hat[X_hat < 0] = 0.0
    return X_hat


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    eps: float = 0.1,
) -> np.ndarray:
    """
    Denoise a raw count matrix using a diffusion‑based approach that
    respects the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw UMI counts (can be dense, sparse or a Scprep array).
    knn : int, default 10
        Number of nearest neighbours used to build the affinity graph.
    t : int, default 3
        Number of diffusion steps (graph operator is applied `t` times).
    n_pca : int, default 30
        Dimensionality of the PCA projection inside Graphtools.
        If the number of genes is smaller, PCA is skipped.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the fast approximate diffusion (default in MAGIC) or the
        exact eigen‑decomposition based diffusion.
    decay : float, default 1.0
        Decay exponent for the Gaussian kernel inside Graphtools.
    knn_max : int or None, default = 5 × knn
        Maximum number of neighbours examined when building the graph.
    random_state : int or None
        Seed for reproducible neighbour sampling.
    n_jobs : int, default 2
        Number of CPU threads used by Graphtools (≤ 2 as required).
    verbose : bool, default False
        Print progress information.
    eps : float, default 0.1
        Values smaller than ``eps`` after rescaling are set to zero
        (helps the Poisson loss).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The global sum equals the original
        library‑size sum, therefore the Poisson evaluation only rescales by a
        constant factor.
    """
    # ----------------------------------------------------------------------
    # 1.  Input handling & basic statistics
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)          # dense copy
    libsize = X.sum(axis=1)                                 # original library sizes
    # Guard against empty cells (should not happen in PBMC data)
    libsize[libsize == 0] = 1.0

    # ----------------------------------------------------------------------
    # 2.  Variance‑stabilising transform (Anscombe)
    # ----------------------------------------------------------------------
    X_sqrt = _anscombe_transform(X)

    # ----------------------------------------------------------------------
    # 3.  Build the diffusion graph on the transformed data
    # ----------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 5

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca if X_sqrt.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ----------------------------------------------------------------------
    # 4.  Select the matrix that will be diffused
    # ----------------------------------------------------------------------
    if solver == "approximate":
        # ``data_nu`` returns the data in the original (pre‑PCA) space,
        # already centred/normalised as required by Magic.
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op                     # row‑stochastic diffusion operator

    # ----------------------------------------------------------------------
    # 5.  Diffusion (t repeated multiplications)
    # ----------------------------------------------------------------------
    # data is (n_cells, n_features); diff_op is (n_cells, n_cells)
    data_imputed = scprep.utils.toarray(data)   # ensure dense for the dot product
    for i in range(t):
        if verbose:
            print(f"[magic_denoise] diffusion step {i+1}/{t}")
        data_imputed = diff_op.dot(data_imputed)

    # ----------------------------------------------------------------------
    # 6.  Inverse transform to the original feature space (if needed)
    # ----------------------------------------------------------------------
    if solver == "approximate":
        # ``inverse_transform`` maps the diffusion result back to the original
        # high‑dimensional gene space.
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ----------------------------------------------------------------------
    # 7.  Inverse Anscombe (back to count scale)
    # ----------------------------------------------------------------------
    X_counts = _inverse_anscombe(data_imputed)

    # ----------------------------------------------------------------------
    # 8.  Rescale each cell to its original library size
    # ----------------------------------------------------------------------
    row_sums = X_counts.sum(axis=1)
    # Prevent division by zero (should not happen, but safe‑guard)
    row_sums[row_sums == 0] = 1.0
    scale = libsize / row_sums                      # (n_cells,)
    X_rescaled = X_counts * scale[:, None]          # broadcasting

    # ----------------------------------------------------------------------
    # 9.  Small‑value pruning (helps Poisson NLL without hurting MSE)
    # ----------------------------------------------------------------------
    X_rescaled[X_rescaled < eps] = 0.0

    if verbose:
        total_before = libsize.sum()
        total_after = X_rescaled.sum()
        print(f"[magic_denoise] total counts before: {total_before:.2f}")
        print(f"[magic_denoise] total counts after  : {total_after:.2f}")

    return X_rescaled
