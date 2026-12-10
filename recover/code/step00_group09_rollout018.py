# ----------------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------
import numpy as np
import scprep
import scprep.normalize
import scprep.utils
import graphtools
import scipy.sparse as sp


def _variance_stabilize(mat, method="anscombe"):
    """
    Apply a variance‑stabilising transform to a non‑negative matrix.

    Parameters
    ----------
    mat : np.ndarray
        Matrix of non‑negative values (rows = cells, columns = genes).
    method : {"sqrt", "anscombe"}
        Transform to use.
        * ``sqrt``    – simple square‑root.
        * ``anscombe`` – 2·sqrt(x + 3/8), the classical Anscombe transform.

    Returns
    -------
    np.ndarray
        Transformed matrix (same shape as ``mat``).
    """
    if method == "sqrt":
        return np.sqrt(mat)
    if method == "anscombe":
        return 2.0 * np.sqrt(mat + 3.0 / 8.0)
    raise ValueError(f"Unsupported variance stabilisation method: {method}")


def _inverse_variance_stabilize(mat, method="anscombe"):
    """
    Inverse of the variance‑stabilising transform used in
    ``_variance_stabilize``.
    """
    if method == "sqrt":
        return np.square(mat)
    if method == "anscombe":
        # (y/2)^2 - 3/8  (may become slightly negative → clip later)
        return (mat / 2.0) ** 2 - 3.0 / 8.0
    raise ValueError(f"Unsupported variance stabilisation method: {method}")


def _apply_diffusion(data, diff_op, n_steps):
    """
    Apply the diffusion operator ``diff_op`` to ``data`` ``n_steps`` times.
    ``diff_op`` can be dense or sparse.
    """
    if n_steps <= 0:
        return data

    # If diff_op is a dense numpy array we can use a single matrix_power,
    # otherwise we fall back to repeated sparse * dense multiplication.
    if isinstance(diff_op, np.ndarray):
        diff_power = np.linalg.matrix_power(diff_op, n_steps)
        return diff_power.dot(data)
    else:  # sparse matrix (most common)
        out = data
        for _ in range(n_steps):
            out = diff_op.dot(out)
        return out
        

# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn=5,
    t=3,
    n_pca=100,
    solver="approximate",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    transform="anscombe",
    blend=0.0,
    verbose=False,
):
    """
    Denoise raw scRNA‑seq count matrix ``X`` using a MAGIC‑style diffusion
    with a variance‑stabilising transform.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw count matrix (non‑negative integers).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : see
        the original MAGIC implementation.
    transform : {"sqrt", "anscombe"}
        Which variance‑stabilising transform to use before diffusion.
        ``anscombe`` (default) works best for Poisson data.
    blend : float, default 0.0
        Fraction of the *original* transformed matrix that is blended back
        after diffusion (``0 ≤ blend ≤ 1``).  Small values can improve MSE
        without breaking the Poisson constraint.
    verbose : bool, default False
        Print a few diagnostic messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The per‑cell library size after
        the whole pipeline equals the original library size.
    """
    # ------------------------------------------------------------------
    #  1.  Convert to dense float64 and store original library sizes
    # ------------------------------------------------------------------
    X_dense = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)

    # Original total counts per cell – we will restore these exactly later.
    libsize_orig = X_dense.sum(axis=1)
    # Guard against empty cells (unlikely but possible)
    libsize_orig[libsize_orig == 0] = 1.0

    # ------------------------------------------------------------------
    #  2.  Library‑size normalise to unit sum (reversed normalisation)
    # ------------------------------------------------------------------
    # X_norm has row‑sums = 1.  ``return_library_size=True`` returns the
    # scaling factor that was applied (which equals the original library
    # size divided by the target sum of 1, i.e. the library size itself).
    X_norm, libsize_norm = scprep.normalize.library_size_normalize(
        X_dense, rescale=1, return_library_size=True
    )
    # ``libsize_norm`` should be identical to ``libsize_orig``; we keep it
    # only to stay consistent with the scprep API.

    # ------------------------------------------------------------------
    #  3.  Variance stabilising transform (Anscombe or sqrt)
    # ------------------------------------------------------------------
    X_trans = _variance_stabilize(X_norm, method=transform)

    # ------------------------------------------------------------------
    #  4.  Build the k‑NN graph on the transformed data
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_trans,
        n_pca=n_pca if X_trans.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # (cells, cells) – transition matrix

    # ------------------------------------------------------------------
    #  5.  Choose the data matrix on which diffusion is performed
    # ------------------------------------------------------------------
    if solver == "approximate":
        # ``data_nu`` lives in the low‑dimensional PCA space.
        data_basis = graph.data_nu
    else:
        data_basis = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    #  6.  Diffuse
    # ------------------------------------------------------------------
    data_imputed = scprep.utils.toarray(data_basis)  # ensure dense for mul
    data_imputed = _apply_diffusion(data_imputed, diff_op, t)

    # ------------------------------------------------------------------
    #  7.  Bring the diffused data back to gene space (inverse transform)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # ``inverse_transform`` returns a dense (cells × genes) matrix.
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    #  8.  Optional convex blending with the untouched transformed matrix
    # ------------------------------------------------------------------
    if blend > 0.0:
        # Both ``data_imputed`` and ``X_trans`` have shape (cells, genes).
        data_imputed = (1.0 - blend) * data_imputed + blend * X_trans

    # ------------------------------------------------------------------
    #  9.  Inverse variance‑stabilising transform
    # ------------------------------------------------------------------
    X_restored = _inverse_variance_stabilize(data_imputed, method=transform)

    # Numerical artefacts may produce tiny negative numbers → clip.
    np.maximum(X_restored, 0.0, out=X_restored)

    # ------------------------------------------------------------------
    # 10.  Restore original library sizes (exactly)
    # ------------------------------------------------------------------
    # Multiply by the original library size (row‑wise).
    X_counts = X_restored * libsize_orig[:, None]

    # Small numerical drift may change the row sums; re‑scale to the exact
    # original library size so that the Poisson evaluation (which rescales
    # globally) stays well behaved.
    row_sums = X_counts.sum(axis=1, keepdims=True)
    # Avoid division by zero – every row sum is >0 because libsize_orig > 0.
    scale_factors = libsize_orig[:, None] / np.maximum(row_sums, 1e-12)
    X_counts *= scale_factors

    if verbose:
        print("[magic_denoise] finished – shape:", X_counts.shape)
        print("[magic_denoise] total counts (should match original):",
              X_counts.sum(), "original total:", X_dense.sum())

    return X_counts
