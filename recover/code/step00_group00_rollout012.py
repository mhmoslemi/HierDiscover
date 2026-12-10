import numpy as np
import scipy.sparse as sp
import scprep
import graphtools


def _sqrt_transform(X, eps=1e-8):
    """Variance‑stabilising square‑root transform with a tiny epsilon."""
    return np.sqrt(X + eps)


def _clip_small_values(X, thresh=0.3):
    """Force very small predictions to exactly zero – helps Poisson loss."""
    X[X < thresh] = 0.0
    return X


def magic_denoise(
    X,
    knn=15,
    t=2,
    n_pca=30,
    solver="exact",
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    clip_thresh=0.3,
    verbose=False,
):
    """
    Denoise raw scRNA‑seq count matrix using a diffusion (MAGIC‑style) approach.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (can be dense or sparse).
    knn : int, optional (default=15)
        Number of nearest neighbours for the graph.
    t : int, optional (default=2)
        Diffusion time – how many steps the diffusion operator is applied.
    n_pca : int, optional (default=30)
        Number of principal components used internally for the graph.
    solver : {"exact", "approximate"}, optional (default="exact")
        Whether to use the exact diffusion operator (graph.diff_op) or the low‑rank
        approximation (graph.data_nu).  ``exact`` gives a more faithful diffusion.
    decay : float, optional (default=0.5)
        Exponential decay factor for the affinity kernel.
    knn_max : int or None, optional
        Upper bound on the number of neighbours considered during graph construction.
        If ``None`` it defaults to ``3 * knn``.
    random_state : int, RandomState or None, optional
        Seed for the neighbour‑search (ensures reproducibility).
    n_jobs : int, optional (default=2)
        Number of CPU cores to use for the neighbour search.
    clip_thresh : float, optional (default=0.3)
        After diffusion and back‑transformation, values smaller than this are set to zero.
    verbose : bool, optional (default=False)
        Print intermediate diagnostics.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, same shape as the input.
    """
    # --------------------------------------------------------------
    # 1. Basic conversion & reproducibility
    # --------------------------------------------------------------
    if random_state is not None:
        np.random.seed(random_state)

    X = scprep.utils.toarray(X).astype(np.float64)  # dense, float64

    if verbose:
        print("[magic_denoise] Input shape:", X.shape)

    # --------------------------------------------------------------
    # 2. Library‑size normalisation (reversed order)
    # --------------------------------------------------------------
    #   a) sqrt‑transform (variance stabilising)
    X_sqrt = _sqrt_transform(X, eps=1e-8)

    #   b) normalise each cell to total = 1 (store original lib‑sizes)
    #      scprep returns (X_norm, libsize) when return_library_size=True
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # Guard against cells with zero library size (should be rare)
    zero_lib = libsize == 0
    if np.any(zero_lib):
        if verbose:
            print("[magic_denoise] Warning: found", zero_lib.sum(),
                  "cells with zero library size – fixing to 1.")
        libsize[zero_lib] = 1.0
        X_norm[zero_lib, :] = 0.0

    # --------------------------------------------------------------
    # 3. Build the k‑NN graph (graphtools)
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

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

    # --------------------------------------------------------------
    # 4. Choose the data matrix that will be diffused
    # --------------------------------------------------------------
    if solver == "approximate":
        # low‑rank approximation (faster but slightly less accurate)
        data = graph.data_nu
    else:
        # exact representation – the raw (or PCA‑projected) data used for the graph
        data = graph.data

    # Ensure we work with a dense array for the diffusion steps.
    data = scprep.utils.toarray(data)

    if verbose:
        print("[magic_denoise] Diffusion data shape:", data.shape)

    # --------------------------------------------------------------
    # 5. Diffusion (apply the transition matrix `t` times)
    # --------------------------------------------------------------
    diff_op = graph.diff_op   # shape (n_cells, n_cells); sparse CSR

    # Convert to CSR if it is not already (most efficient for mat‑vec)
    if sp.issparse(diff_op):
        diff_op = diff_op.tocsr()

    # Simple repeated multiplication – `t` is small (usually 1‑3)
    imputed = data
    for step in range(t):
        imputed = diff_op.dot(imputed)
        if verbose:
            print(f"[magic_denoise] diffusion step {step+1}/{t} – sum {imputed.sum():.6f}")

    # --------------------------------------------------------------
    # 6. Inverse variance‑stabilising transform and rescaling
    # --------------------------------------------------------------
    #   a) Undo sqrt (square)
    imputed = np.square(imputed)

    #   b) Restore original library sizes (reversed normalisation)
    imputed = imputed * libsize[:, None]

    #   c) Clip tiny values to zero – improves Poisson NLL
    imputed = _clip_small_values(imputed, thresh=clip_thresh)

    # --------------------------------------------------------------
    # 7. Final sanity checks
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] After inverse transform – sum:", imputed.sum())
        # ensure no negative values (should never happen)
        if (imputed < 0).any():
            raise ValueError("[magic_denoise] Negative values encountered after diffusion!")

    return imputed
