# ----------------------------------------------------------------------
# Imports (top‑level – required by the helper functions)
# ----------------------------------------------------------------------
import numpy as np
import warnings

import graphtools
import scprep
import scprep.normalize
import anndata
import sklearn.metrics
from sklearn.decomposition import TruncatedSVD


# ----------------------------------------------------------------------
# Helper: highly‑variable‑gene (HVG) selection
# ----------------------------------------------------------------------
def _select_hvgs(X_norm, n_hvgs):
    """
    Select the `n_hvgs` most variable genes of a normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Library‑size normalised data (float32).
    n_hvgs : int
        Number of HVGs to keep.

    Returns
    -------
    hvgs_idx : np.ndarray of ints, shape (n_hvgs,)
        Indices of the selected genes (sorted).
    X_hvg : np.ndarray, shape (n_cells, n_hvgs)
        Sub‑matrix consisting of the HVGs.
    """
    if n_hvgs >= X_norm.shape[1]:
        # All genes are kept – no selection needed
        return None, X_norm

    # Gene‑wise variance (float32 → keep dtype)
    gene_var = np.var(X_norm, axis=0)
    # Partition to get the top‑n indices, then sort for reproducibility
    hvgs_idx = np.argpartition(gene_var, -n_hvgs)[-n_hvgs:]
    hvgs_idx = np.sort(hvgs_idx)
    X_hvg = X_norm[:, hvgs_idx]
    return hvgs_idx, X_hvg


# ----------------------------------------------------------------------
# Helper: low‑rank smoothing via TruncatedSVD
# ----------------------------------------------------------------------
def _low_rank_smooth(X, n_components, random_state=None):
    """
    Denoise a dense matrix by projecting onto the top `n_components`
    singular vectors (TruncatedSVD).  The function works on float32 data
    and returns a matrix of the same shape and dtype.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Data to smooth (float32, rows are normalised cells).
    n_components : int
        Number of components kept.  If `n_components` is <= 0 or larger
        than the intrinsic dimensionality the original matrix is returned.
    random_state : int, RandomState or None
        Seed for the randomised SVD algorithm.

    Returns
    -------
    X_smooth : np.ndarray, shape (n_cells, n_genes), dtype float32
        Low‑rank approximation of ``X`` (negative entries are clipped to 0).
    """
    if n_components <= 0 or n_components >= min(X.shape):
        return X

    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    # Fit and transform (both return float64 → cast back)
    X_red = svd.fit_transform(X)
    X_approx = svd.inverse_transform(X_red).astype(np.float32)

    # Clip small negatives that can appear after the reconstruction
    np.maximum(X_approx, 0, out=X_approx)
    return X_approx


# ----------------------------------------------------------------------
# Main denoiser
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn=10,
    t=3,
    n_pca=30,
    n_components=30,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    n_hvgs=None,
    verbose=False,
    transform="anscombe",
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with several improvements:

    * Anscombe variance‑stabilising transform (instead of plain √).
    * Optional low‑rank smoothing after diffusion (TruncatedSVD).
    * Explicit re‑normalisation of rows after the low‑rank step.
    * Float‑32 arithmetic to stay within the 400 s budget.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn : int, default 10
        Number of nearest neighbours for graph construction.
    t : int, default 3
        Diffusion time (number of successive multiplications with the
        diffusion operator).
    n_pca : int, default 30
        Number of PCs used internally by ``graphtools.Graph``.
    n_components : int, default 30
        Number of components for the optional low‑rank SVD smoothing.
    decay : float, default 1.0
        Exponential decay factor for the affinity kernel.
    knn_max : int or None, default None (=> knn*3)
        Upper bound on the number of neighbours explored by the approx‑NN
        index.
    random_state : int, RandomState or None, default None
        Seed for reproducible neighbour search and the SVD.
    n_jobs : int, default 1
        Number of threads used by ``graphtools``.
    n_hvgs : int or None, default None (=> min(2000, n_genes))
        Number of highly‑variable genes used to build the graph.
    verbose : bool, default False
        Print progress information.
    transform : {\"anscombe\", \"sqrt\"}, default \"anscombe\"
        Choice of variance‑stabilising transform.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes), dtype float32
        Denoised count matrix (still on the original count scale).
    """
    # ------------------------------------------------------------------
    # 1. Input handling & conversion to float32
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float32, copy=False)
    if verbose:
        print("[magic_denoise] Input matrix shape:", X.shape)

    # ------------------------------------------------------------------
    # 2. Variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "anscombe":
        # Anscombe: y = 2 * sqrt(x + 3/8)
        X_ts = 2.0 * np.sqrt(X + 3.0 / 8.0).astype(np.float32)
    elif transform == "sqrt":
        X_ts = np.sqrt(X)
    else:
        raise ValueError("Unsupported transform – choose 'anscombe' or 'sqrt'")

    # ------------------------------------------------------------------
    # 3. Library‑size normalisation (in the transformed space)
    # ------------------------------------------------------------------
    # ``rescale=1.0`` → each cell row will sum to exactly 1.
    X_norm, libsize_ts = scprep.normalize.library_size_normalize(
        X_ts, rescale=1.0, return_library_size=True
    )
    libsize_ts = libsize_ts.astype(np.float32, copy=False)  # (n_cells,)

    if verbose:
        print("[magic_denoise] Library‑size normalisation done. "
              f"Mean transformed libsize = {libsize_ts.mean():.3f}")

    # ------------------------------------------------------------------
    # 4. Highly‑variable‑gene selection for graph construction
    # ------------------------------------------------------------------
    n_cells, n_genes = X_norm.shape
    if n_hvgs is None:
        n_hvgs = min(2000, n_genes)

    hvgs_idx, X_hvg = _select_hvgs(X_norm, n_hvgs)
    if verbose:
        if hvgs_idx is None:
            print("[magic_denoise] Using all genes for the graph.")
        else:
            print(
                f"[magic_denoise] Selected {len(hvgs_idx)} HVGs "
                f"({n_hvgs}/{n_genes} genes kept)."
            )

    # ------------------------------------------------------------------
    # 5. Build the affinity graph on the HVG space
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_hvg,
        n_pca=n_pca if X_hvg.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic sparse matrix

    if verbose:
        nnz = diff_op.nnz if hasattr(diff_op, "nnz") else np.count_nonzero(diff_op)
        print(
            "[magic_denoise] Diffusion operator built – shape:",
            diff_op.shape,
            "nnz:",
            nnz,
        )

    # ------------------------------------------------------------------
    # 6. Diffuse the *full* normalised matrix
    # ------------------------------------------------------------------
    data_imp = X_norm
    for step in range(t):
        data_imp = diff_op.dot(data_imp).astype(np.float32, copy=False)
        if verbose:
            print(f"[magic_denoise] Diffusion step {step + 1}/{t} completed.")

    # ------------------------------------------------------------------
    # 7. (Optional) Low‑rank smoothing on the diffused matrix
    # ------------------------------------------------------------------
    if n_components and n_components < min(data_imp.shape):
        data_imp = _low_rank_smooth(data_imp, n_components, random_state=random_state)
        if verbose:
            print(
                "[magic_denoise] Low‑rank SVD smoothing applied (components =",
                n_components,
                ").",
            )

    # ------------------------------------------------------------------
    # 8. Clip negatives (can appear after the SVD) and re‑normalise rows
    # ------------------------------------------------------------------
    np.maximum(data_imp, 0, out=data_imp)

    row_sums = data_imp.sum(axis=1, keepdims=True)
    # Avoid division by zero – rows with sum 0 stay zero
    nonzero = row_sums != 0
    data_imp[nonzero[:, 0]] /= row_sums[nonzero[:, 0]]

    # ------------------------------------------------------------------
    # 9. Restore the original transformed library size
    # ------------------------------------------------------------------
    # Multiply each cell by its original library size (in the transformed space)
    data_imp = scprep.utils.matrix_vector_elementwise_multiply(
        data_imp, libsize_ts, axis=0
    )

    # ------------------------------------------------------------------
    # 10. Inverse variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "anscombe":
        # Inverse of y = 2 * sqrt(x + 3/8)  => x = (y/2)^2 - 3/8
        inv = (data_imp * 0.5) ** 2 - 3.0 / 8.0
    else:  # sqrt
        inv = np.square(data_imp)

    # Ensure we never return negative counts (possible because of the -3/8 term)
    np.maximum(inv, 0, out=inv)

    # ------------------------------------------------------------------
    # 11. Final checks & return
    # ------------------------------------------------------------------
    if verbose:
        total = inv.sum()
        print("[magic_denoise] Finished. Total counts after denoising:", f"{total:.2f}")

    # Return a dense float32 array – the evaluation code accepts float.
    return inv.astype(np.float32, copy=False)
