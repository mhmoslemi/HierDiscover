import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import sklearn.metrics  # imported only to avoid “unused import” linter warnings


def _sqrt_transform(X, offset=0.0):
    """Variance–stabilising square‑root transform.
    If offset > 0 the transformation is the Anscombe transform sqrt(x+offset)."""
    return np.sqrt(X + offset)


def _inverse_sqrt_transform(Y, offset=0.0):
    """Inverse of the sqrt_transform above (clipped to non‑negative)."""
    X = np.square(Y) - offset
    X[X < 0] = 0.0
    return X


def magic_denoise(
    X,
    knn=10,
    t=2,
    n_pca=50,
    solver="approximate",
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    mix_alpha=0.90,
    offset=0.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw count matrix with a lightweight, MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 10
        Number of nearest neighbours for the affinity graph.
    t : int, default 2
        Number of diffusion steps (matrix power of the transition operator).
    n_pca : int, default 50
        Dimensionality of the PCA space used internally by graphtools.
        If the gene dimension is smaller, PCA is omitted automatically.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the Nyström approximation (fast, memory‑light) or the exact
        dense data matrix.
    decay : float, default 1.0
        Decay parameter of the Gaussian kernel used in the graph.
    knn_max : int or None, default knn*3
        Maximum number of neighbours considered when constructing the graph.
    random_state : int or None
        Seed for the random‑state of graphtools.
    n_jobs : int, default 2
        Number of parallel threads for the graph construction.
    mix_alpha : float in [0,1], default 0.90
        Weight of the diffused matrix when mixing with the original
        (row‑wise) data before the inverse transform.
    offset : float, default 0.0
        Optional additive constant inside the sqrt transform (Anscombe transform).
        Keep at 0 for a plain sqrt.
    verbose : bool, default False
        Print a few progress messages when True.
    kwargs
        Ignored – included so that the signature matches the benchmark harness.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) matrix in the original count space.
    """
    # ----------------------------------------------------------------------
    # 1.  Input handling & variance‑stabilising transform
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)          # dense float matrix
    if verbose:
        print("[magic_denoise] raw matrix shape:", X.shape)

    # sqrt‑transform (Anscombe if offset>0)
    X_vs = _sqrt_transform(X, offset=offset)

    # ----------------------------------------------------------------------
    # 2.  Library‑size normalisation (row‑wise to sum = 1)
    # ----------------------------------------------------------------------
    # We keep the per‑cell normalising factor to re‑scale the result later.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vs, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] library‑size normalisation done")
        print("[magic_denoise]  mean libsize (sqrt‑space):", libsize.mean())

    # ----------------------------------------------------------------------
    # 3.  Build the affinity graph
    # ----------------------------------------------------------------------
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
    diff_op = graph.diff_op  # sparse (rows sum to 1)

    # ----------------------------------------------------------------------
    # 4.  Choose the matrix that will be diffused
    #    (Nyström approximation if requested)
    # ----------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu            # low‑dim Nyström representation
        if verbose:
            print("[magic_denoise] using Nyström approximation")
    else:
        # exact – data is the (already normalised) matrix itself
        data = scprep.utils.toarray(graph.data)
        if verbose:
            print("[magic_denoise] using exact diffusion matrix")

    # ----------------------------------------------------------------------
    # 5.  Diffusion (t matrix multiplications)
    # ----------------------------------------------------------------------
    data_imputed = data
    for i in range(t):
        data_imputed = diff_op.dot(data_imputed)
        if verbose:
            print(f"[magic_denoise] diffusion step {i+1}/{t} done")

    # ----------------------------------------------------------------------
    # 6.  Mix diffused signal with the original normalised data
    # ----------------------------------------------------------------------
    if not (0.0 <= mix_alpha <= 1.0):
        raise ValueError("mix_alpha must be between 0 and 1")
    if mix_alpha < 1.0:
        # ensure both operands have the same shape (they both are cells×genes)
        data_imputed = mix_alpha * data_imputed + (1.0 - mix_alpha) * X_norm
        if verbose:
            print("[magic_denoise] mixed diffused matrix with original (alpha={})".format(mix_alpha))

    # ----------------------------------------------------------------------
    # 7.  Map back to the original feature space if we used Nyström
    # ----------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)
        if verbose:
            print("[magic_denoise] inverse Nyström transform completed")

    # ----------------------------------------------------------------------
    # 8.  Inverse variance‑stabilising transform
    # ----------------------------------------------------------------------
    data_imputed = _inverse_sqrt_transform(data_imputed, offset=offset)

    # ----------------------------------------------------------------------
    # 9.  Undo the library‑size normalisation performed in step 2
    # ----------------------------------------------------------------------
    # libsize is a 1‑D array (n_cells,) containing the row‑sum of the
    # sqrt‑transformed counts before normalisation.
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )
    if verbose:
        print("[magic_denoise] final scaling with per‑cell library sizes applied")

    # ----------------------------------------------------------------------
    # 10. Return the denoised count matrix (still float – callers may cast)
    # ----------------------------------------------------------------------
    return data_imputed
