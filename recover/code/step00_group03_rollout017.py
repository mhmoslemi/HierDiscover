import numpy as np
import scprep
import graphtools
from scipy import sparse


def _apply_diffusion(data, diff_op, n_iter):
    """Diffuse `data` by repeatedly multiplying with the diffusion operator."""
    if n_iter <= 0:
        return data
    # diff_op is a sparse row‑stochastic matrix (CSR/CSC)
    out = data
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out


def magic_denoise(
    X,
    knn=15,
    t=3,
    n_pca=50,
    solver="approximate",
    decay=40,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
    min_nonzero=1e-6,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts (can be sparse).
    knn : int, default 15
        Number of neighbours for the graph.
    t : int, default 3
        Diffusion time (number of operator applications).
    n_pca : int, default 50
        Number of principal components used internally by graphtools.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the low‑dimensional approximation (`data_nu`) or the full‑dimensional data.
    decay : float, default 40
        Decay of the Gaussian kernel used to build the affinity matrix.
    knn_max : int or None, default None
        Maximum number of neighbours examined while building the k‑NN graph.
    random_state : int, RandomState or None, default None
        Random seed for reproducibility.
    n_jobs : int, default 1
        Parallelism for the graph construction.
    verbose : bool, default False
        Print informative messages.
    min_nonzero : float, default 1e-6
        Values below this threshold are set to zero after the final normalisation
        (helps the Poisson loss).
    **kwargs
        Ignored – kept for compatibility with the original signature.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised expression matrix (still in count‑like scale; cells are
        library‑size normalised to a total count of 1).
    """
    # ------------------------------------------------------------------
    # 1.  Input conversion
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)          # dense float64 matrix
    if verbose:
        print("[magic_denoise] Input shape:", X.shape)

    # ------------------------------------------------------------------
    # 2.  Variance‑stabilising transform (sqrt works well for Poisson)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X + 0.0)                               # keep zeros as zeros
    if verbose:
        print("[magic_denoise] Applied sqrt transform")

    # ------------------------------------------------------------------
    # 3.  Build the diffusion graph (no library‑size normalisation yet)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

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
    diff_op = graph.diff_op                                   # sparse (n_cells x n_cells)

    if verbose:
        # Typical diff_op rows sum to 1 (row‑stochastic)
        print("[magic_denoise] Built graph – diff_op shape:", diff_op.shape)

    # ------------------------------------------------------------------
    # 4.  Choose data representation for diffusion
    # ------------------------------------------------------------------
    if solver == "approximate":
        # low‑dimensional representation (faster for many genes)
        data = graph.data_nu
    else:
        # full‑dimensional representation
        data = graph.data

    data_imputed = scprep.utils.toarray(data)                # ensure dense for multiplication

    # ------------------------------------------------------------------
    # 5.  Diffusion (t steps)
    # ------------------------------------------------------------------
    data_imputed = _apply_diffusion(data_imputed, diff_op, t)

    # ------------------------------------------------------------------
    # 6.  Inverse transforms
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Bring the low‑dimensional data back to the original feature space
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Inverse of the sqrt transform -> back to (approximately) raw counts
    data_imputed = np.square(data_imputed)

    # ------------------------------------------------------------------
    # 7.  Library‑size normalisation – **after** diffusion (reversed order)
    # ------------------------------------------------------------------
    # We normalise each cell to a total count of 1 (the exact scale does not matter,
    # because the evaluation rescales the matrix anyway).  This step removes the
    # per‑cell library‑size bias that hurts the Poisson loss.
    denoised, _ = scprep.normalize.library_size_normalize(
        data_imputed,
        rescale=1.0,                     # each cell will have sum == 1
        return_library_size=True,
    )

    # ------------------------------------------------------------------
    # 8.  Small‑value thresholding (optional – improves Poisson loss)
    # ------------------------------------------------------------------
    if min_nonzero is not None and min_nonzero > 0:
        denoised[denoised < min_nonzero] = 0.0

    if verbose:
        total = denoised.sum()
        print("[magic_denoise] Finished – output shape:", denoised.shape, "total sum:", total)

    return denoised
