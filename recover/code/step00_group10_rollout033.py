import numpy as np
import graphtools
import scprep
import sklearn.metrics


def _scale_genes(X):
    """Z‑score each gene (column). Small epsilon avoids division by zero."""
    eps = np.finfo(np.float64).eps
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True) + eps
    return (X - mean) / std, mean, std


def _inverse_scale_genes(X_scaled, mean, std):
    """Undo the gene‑wise scaling performed by `_scale_genes`."""
    return X_scaled * std + mean


def magic_denoise(
    X,
    knn=15,
    t=2,
    n_pca=50,
    solver="approximate",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    alpha=0.30,
    threshold=None,
    verbose=False,
):
    """
    Denoise a raw count matrix with an improved MAGIC‑style pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : passed to
        ``graphtools.Graph`` (see its documentation for details).
    solver : {{'approximate', 'exact'}}
        Retained for backward compatibility – the diffusion operator is
        always taken from ``graph.diff_op`` (exact Markov matrix).  The flag
        does not change the mathematics of the algorithm.
    alpha : float in [0, 1] (default 0.30)
        Weight of the diffused component when blending with the original.
    threshold : float or ``None`` (default ``None``)
        If not ``None``, all entries strictly smaller than this value are set
        to zero after the inverse √‑transform.  Helps the Poisson loss.
    verbose : bool
        If ``True`` prints a few diagnostic messages.

    Returns
    -------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still floating point – the evaluation code
        works with floats).
    """
    # ----------------------------------------------------------------------
    # 0.  Basic preparation – dense float64 array
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)

    # ----------------------------------------------------------------------
    # 1.  Variance‑stabilising sqrt transform + library‑size normalisation
    #     (rows sum to 1 after normalisation)
    # ----------------------------------------------------------------------
    X_sqrt = np.sqrt(X)
    # `library_size_normalize` returns (normalised_matrix, libsize)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )  # libsize = Σ sqrt(counts) per cell, shape (n_cells, 1)

    # ----------------------------------------------------------------------
    # 2.  Gene‑wise scaling (Z‑score) – improves the Euclidean distance used
    #     by the k‑NN graph.
    # ----------------------------------------------------------------------
    X_scaled, gene_mean, gene_std = _scale_genes(X_norm)

    # ----------------------------------------------------------------------
    # 3.  Build k‑NN graph on the scaled data
    # ----------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op               # sparse (n_cells, n_cells) Markov matrix

    # ----------------------------------------------------------------------
    # 4.  Diffusion – apply `t` steps of the diffusion operator
    # ----------------------------------------------------------------------
    # Using the scaled space; after diffusion we will undo the scaling.
    X_diffused_scaled = X_scaled.copy()
    for step in range(t):
        X_diffused_scaled = diff_op.dot(X_diffused_scaled)

    # ----------------------------------------------------------------------
    # 5.  Undo gene‑wise scaling
    # ----------------------------------------------------------------------
    X_diffused = _inverse_scale_genes(X_diffused_scaled, gene_mean, gene_std)

    # ----------------------------------------------------------------------
    # 6.  Blend raw‑normalised matrix with its diffused counterpart
    # ----------------------------------------------------------------------
    imputed_norm = (1.0 - alpha) * X_norm + alpha * X_diffused

    # ----------------------------------------------------------------------
    # 7.  Inverse sqrt‑transform (square) and re‑scale by the original
    #     library size (Σ sqrt(counts) per cell)
    # ----------------------------------------------------------------------
    imputed_squared = np.square(imputed_norm)
    denoised = imputed_squared * libsize   # broadcasting over genes

    # ----------------------------------------------------------------------
    # 8.  Optional low‑value truncation (helps Poisson loss)
    # ----------------------------------------------------------------------
    if threshold is not None:
        denoised = np.where(denoised < threshold, 0.0, denoised)

    if verbose:
        print("[magic_denoise]  input shape :", X.shape)
        print("[magic_denoise]  sqrt‑norm sum per cell (first 5):", libsize[:5].ravel())
        print("[magic_denoise]  knn :", knn, "t :", t, "alpha :", alpha)
        print("[magic_denoise]  denoised sum (first 5 cells):", denoised[:5].sum(axis=1))

    return denoised
