import numpy as np
import scipy.sparse
import scprep
import graphtools


def _anscombe_transform(X):
    """Anscombe variance‑stabilising transform for Poisson data."""
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _anscombe_inverse(Y):
    """Analytical inverse of the Anscombe transform."""
    X = (Y / 2.0) ** 2 - 3.0 / 8.0
    # Numerical errors can produce tiny negatives → clip to zero
    np.maximum(X, 0, out=X)
    return X


def _diffuse(diff_op, data, t):
    """
    Apply the diffusion operator `diff_op` `t` times.
    Works with both sparse and dense matrices.
    """
    for _ in range(t):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    knn=5,
    t=3,
    n_pca=100,
    solver="exact",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
    # extra optional arguments that a user may tune
    anscombe_eps=3.0 / 8.0,
):
    """
    Denoise a raw count matrix using a diffusion‑based approach (MAGIC‑style).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 5
        Number of nearest neighbours for the graph.
    t : int, default 3
        Diffusion time (number of matrix multiplications of the diffusion operator).
    n_pca : int, default 100
        Number of principal components used to build the affinity graph.
    solver : {{'exact', 'approximate'}}, default 'exact'
        * ``'exact'`` – diffuse the full gene matrix with the exact diffusion operator.
        * ``'approximate'`` – diffuse in the low‑dimensional space (graph.data_nu) and
          map back with ``graph.inverse_transform`` (slightly faster, small loss of accuracy).
    decay : float, default 1
        Controls how quickly the kernel weight decays with distance.
    knn_max : int or None, default None
        Maximum number of neighbours examined when building the graph.
        If ``None`` it is set to ``knn * 3``.
    random_state : int or None
        Seed for the neighbour‑search randomisation.
    n_jobs : int, default 1
        Number of parallel threads used by graphtools.
    verbose : bool, default False
        If true, print a few diagnostics.
    anscombe_eps : float, default 3/8
        Constant added inside the Anscombe transform (kept as a parameter for reproducibility).

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, same shape as the input.
    """
    # ----------------------------------------------------------------------
    # 1.  Basic conversion, safeguards and bookkeeping
    # ----------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Ensure a dense float64 matrix (scprep handles sparse inputs internally)
    X = scprep.utils.toarray(X).astype(np.float64)

    # Original library sizes (total counts per cell) – used later only for sanity checks
    # (the algorithm works on the transformed data, not directly on these numbers)
    cell_sums = X.sum(axis=1)
    cell_sums[cell_sums == 0] = 1.0   # avoid division by zero in corner cases

    # ----------------------------------------------------------------------
    # 2.  Variance‑stabilising transformation (Anscombe) + library‑size normalisation
    # ----------------------------------------------------------------------
    # 2a) Anscombe transform – makes Poisson noise approximately homoscedastic
    Y = _anscombe_transform(X)  # shape (n_cells, n_genes)

    # 2b) Normalise each cell to unit total (reversed normalisation order)
    #      scprep.normalize.library_size_normalize returns the row‑sums that were used
    Y_norm, row_sums = scprep.normalize.library_size_normalize(
        Y,
        rescale=1.0,               # each cell ends up with sum == 1
        return_library_size=True,
    )
    # row_sums = original sum of Y for each cell (i.e. ∑_g Anscombe(x_gc))

    # ----------------------------------------------------------------------
    # 3.  Build the diffusion graph on the normalised, transformed data
    # ----------------------------------------------------------------------
    graph = graphtools.Graph(
        Y_norm,
        n_pca=n_pca if Y_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    if verbose:
        print("[magic_denoise] Graph built – n_cells:", graph.n_vertices)

    # Diffusion operator (sparse, row‑stochastic)
    diff_op = graph.diff_op

    # ----------------------------------------------------------------------
    # 4.  Diffuse the data
    # ----------------------------------------------------------------------
    if solver == "exact":
        # Diffuse the full (cell × gene) matrix directly
        data = Y_norm
    else:
        # Approximate diffusion in the low‑dimensional embedding,
        # then map the result back to gene space.
        data = graph.data_nu
        if verbose:
            print("[magic_denoise] Using approximate diffusion (data_nu shape:", data.shape, ")")

    # Apply the diffusion operator `t` times
    data = _diffuse(diff_op, data, t)

    # If we used the low‑dimensional embedding, map back to gene space
    if solver != "exact":
        data = graph.inverse_transform(data, columns=None)

    # ----------------------------------------------------------------------
    # 5.  Undo normalisation & Anscombe transform
    # ----------------------------------------------------------------------
    # 5a) Reverse the library‑size normalisation (multiply by the row sums we saved)
    data = data * row_sums[:, None]   # now in the same scale as Y (Anscombe‑transformed)

    # 5b) Inverse Anscombe -> obtain denoised counts in the original count space
    denoised = _anscombe_inverse(data)

    # 5c) Small numeric clean‑up: ensure non‑negative output
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        # Quick sanity‑check diagnostics (useful when experimenting)
        print("[magic_denoise] Input total sum :", X.sum())
        print("[magic_denoise] Denoised total sum :", denoised.sum())
        # Show that the denoised matrix still has the same shape
        print("[magic_denoise] Shape:", denoised.shape)

    return denoised
