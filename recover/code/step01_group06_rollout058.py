# --------------------------------------------------------------
#  Improved MAGIC‑style denoising
# --------------------------------------------------------------

import numpy as np
import graphtools
import scprep
import scipy.sparse  # needed by graphtools internally


def _anscombe_transform(mat: np.ndarray) -> np.ndarray:
    """
    Variance‑stabilising Anscombe transform for Poisson data.
    y = 2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(mat + 3.0 / 8.0)


def _inverse_anscombe_transform(mat: np.ndarray) -> np.ndarray:
    """
    Unbiased inverse of the Anscombe transform.
    x ≈ (y/2)^2 - 1/8
    Values below zero (caused by numerical noise) are clipped.
    """
    # make sure we never take sqrt of a negative number
    mat = np.maximum(mat, 0.0, out=mat)
    return np.square(mat / 2.0) - 1.0 / 8.0


def _sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Legacy square‑root transform (kept for API compatibility)."""
    return np.sqrt(mat)


def _inverse_sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Legacy inverse square‑root (i.e. squaring)."""
    return np.square(mat)


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 2.0,
    solver: str = "approximate",
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    transform: str = "anscombe",
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based
    (MAGIC) approach with a few mathematically‑motivated tweaks.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    knn, t, n_pca, decay, solver, knn_max, random_state, n_jobs,
    verbose : see original implementation – kept for backward compatibility.

    transform : {{'anscombe', 'sqrt'}}, default 'anscombe'
        Which variance‑stabilising transformation to apply before graph
        construction.  ``'anscombe'`` (the default) is unbiased for Poisson
        data; ``'sqrt'`` reproduces the behaviour of the reference code.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, same shape as the input.
    """

    # -----------------------------------------------------------------
    # 1.  Convert to a dense float matrix
    # -----------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    if X.ndim != 2:
        raise ValueError("Input matrix X must be 2‑dimensional (cells × genes).")

    # -----------------------------------------------------------------
    # 2.  Variance‑stabilising transform
    # -----------------------------------------------------------------
    if transform == "anscombe":
        X_tf = _anscombe_transform(X)
    elif transform == "sqrt":
        X_tf = _sqrt_transform(X)
    else:
        raise ValueError("transform must be 'anscombe' or 'sqrt'")

    # -----------------------------------------------------------------
    # 3.  Library‑size normalisation (rows sum to 1)
    # -----------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_tf,
        rescale=1.0,
        return_library_size=True,
    )
    # Guard against empty rows – should not happen for real PBMC data
    libsize = np.where(libsize == 0, 1e-12, libsize)

    # -----------------------------------------------------------------
    # 4.  Gene‑wise standardisation (zero‑mean, unit‑variance)
    # -----------------------------------------------------------------
    gene_means = X_norm.mean(axis=0)
    gene_stds = X_norm.std(axis=0, ddof=0)
    # Avoid division by zero for completely constant genes
    gene_stds[gene_stds == 0] = 1.0
    X_std = (X_norm - gene_means) / gene_stds

    # -----------------------------------------------------------------
    # 5.  Build the affinity graph
    # -----------------------------------------------------------------
    if knn_max is None:
        knn_max = int(knn * 3)

    # ``n_pca`` must not exceed the intrinsic dimensionality
    n_pca_use = n_pca if X_std.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_std,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    if verbose:
        print(
            f"[magic_denoise] Graph built – cells:{graph.n_vertices} "
            f"genes:{X_std.shape[1]} knn:{knn} t:{t} decay:{decay}"
        )

    # -----------------------------------------------------------------
    # 6.  Choose the matrix on which diffusion is performed
    # -----------------------------------------------------------------
    if solver == "approximate":
        # Low‑dimensional (PCA) representation – fast & memory‑light
        data = graph.data_nu
    elif solver == "exact":
        # Full‑dimensional data – more accurate but slower
        data = graph.data
    else:
        raise ValueError("solver must be either 'approximate' or 'exact'")

    data = scprep.utils.toarray(data)  # ensure a dense array for the loop

    # -----------------------------------------------------------------
    # 7.  Diffusion (apply the Markov operator t times)
    # -----------------------------------------------------------------
    diff_op = graph.diff_op  # sparse n_cells × n_cells matrix
    if t > 0:
        for step in range(t):
            data = diff_op.dot(data)
            if verbose:
                print(f"[magic_denoise] diffusion step {step + 1}/{t}")

    # -----------------------------------------------------------------
    # 8.  Map back to the original (standardised) feature space
    # -----------------------------------------------------------------
    if solver == "approximate":
        X_std_denoised = graph.inverse_transform(data, columns=None)
    else:
        X_std_denoised = data

    # Undo gene‑wise standardisation
    X_norm_denoised = X_std_denoised * gene_stds + gene_means

    # -----------------------------------------------------------------
    # 9.  Inverse variance‑stabilising transform
    # -----------------------------------------------------------------
    if transform == "anscombe":
        X_back = _inverse_anscombe_transform(X_norm_denoised)
    else:  # sqrt
        X_back = _inverse_sqrt_transform(X_norm_denoised)

    # -----------------------------------------------------------------
    # 10.  Restore the per‑cell library‑size scaling used before the
    #     diffusion.  This mirrors the original MAGIC implementation.
    # -----------------------------------------------------------------
    X_back = X_back * libsize[:, None]

    # -----------------------------------------------------------------
    # 11.  Numerical safety – clip tiny negatives to zero
    # -----------------------------------------------------------------
    np.maximum(X_back, 0, out=X_back)

    if verbose:
        print(
            "[magic_denoise] finished – stats:",
            f"min={X_back.min():.4g}",
            f"max={X_back.max():.4g}",
            f"mean={X_back.mean():.4g}",
            f"total_sum={X_back.sum():.4g}",
        )

    return X_back
