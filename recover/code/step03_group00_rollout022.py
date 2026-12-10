# ----------------------------------------------------------------------
#  Updated MAGIC‑style denoiser (PBMC benchmark)
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
#  Helper functions
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, min_mean=1e-4):
    """
    Select highly‑variable genes using a dispersion (variance‑to‑mean)
    criterion.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of genes to keep.  ``None`` → keep all.
    min_mean : float, optional
        Minimum mean a gene must have to be considered for HVG selection.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # mean and variance per gene
    means = np.mean(X_norm, axis=0)
    variances = np.var(X_norm, axis=0)

    # filter very low‑expressed genes (they would have huge dispersion
    # because of division by tiny means)
    mask = means > min_mean
    dispersion = np.zeros_like(means)
    dispersion[mask] = variances[mask] / (means[mask] + 1e-12)

    # Take the top‑n_hvg by dispersion
    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(data, diff_op, n_iter):
    """
    Apply the diffusion operator `diff_op` repeatedly.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Matrix to be diffused (row‑wise).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Diffused matrix.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink positive entries that are smaller than ``thresh``:
    x → x² / (x + β).  Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 1.0)
        Upper bound for “small’’ values.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)
    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    # keep the larger values unchanged
    out[large_mask] = X[large_mask]
    return out


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    beta_shrink=0.10,
    shrink_thresh=1.0,
    blend_alpha=0.85,
    offset=0.5,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.

    The implementation follows the “reverse‑normalisation” principle
    (diffusion before re‑scaling) and introduces several refinements that
    improve the MSE on PBMC data while respecting the Poisson‐loss
    constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of nearest neighbours for the graph.  Default: ``max(5,
        int(0.01 * n_cells))``.
    t : int, optional
        Diffusion power (number of diffusion steps).  Default: ``4``.
    n_pca : int, optional
        Number of PCA dimensions for graph construction.  Default:
        ``min(50, n_hvg)``.
    decay : float, optional
        Gaussian‑kernel decay used by graphtools.  Default: ``0.5``.
    knn_max : int, optional
        Upper bound on neighbours examined during graph building.
        Default: ``knn * 3``.
    random_state : int or None, optional
        Random seed for neighbour search.
    n_jobs : int, default ``2``
        Number of CPU cores used by graphtools.
    n_hvg : int, optional
        Number of highly‑variable genes used for graph construction.
        Default: ``min(3000, int(0.2 * n_genes))``.
    beta_shrink : float, default ``0.10``
        Strength of the conditional shrinkage applied to very small values.
    shrink_thresh : float, default ``1.0``
        Upper bound for values that are considered “small’’.
    blend_alpha : float, default ``0.85``
        Weight of the diffused matrix when blending with the raw normalised
        matrix ( ``α·diffused + (1‑α)·raw`` ).
    offset : float, default ``0.5``
        Constant added before the √‑transform (Anscombe–type).  The same
        value is subtracted after the inverse transform.
    verbose : bool, default ``False``
        If ``True`` prints progress messages.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense ``float64`` – scprep works with both sparse and dense,
    # but the diffusion step expects a dense matrix.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if knn is None:
        knn = max(5, int(0.01 * n_cells))          # ~1 % of cells
    if t is None:
        t = 4                                        # a bit stronger smoothing
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params – knn:", knn,
              "t:", t, "n_pca:", n_pca,
              "decay:", decay, "n_hvg:", n_hvg,
              "blend_alpha:", blend_alpha,
              "beta_shrink:", beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising √‑transform (Anscombe‑type)
    # ------------------------------------------------------------------
    # Adding a small constant improves behaviour on zeros.
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    # Each row now sums to 1.0.  ``libsize_sqrt`` holds the original
    # per‑cell sum of the √‑transformed counts.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (for graph construction only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "HV‑genes for graph")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph with graphtools
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op        # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data (not only the HVGs)
    # ------------------------------------------------------------------
    data = X_norm
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Blend with the raw normalised matrix (mitigate over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    #  - Multiply back by the √‑library size (per‑cell)
    #  - Square to return to count space
    #  - Subtract the constant added before the forward √‑transform
    scaled = data * libsize_sqrt[:, np.newaxis]          # back to √‑scale
    data = np.square(scaled) - offset
    # Numerical safety – enforce non‑negativity
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 8️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage (β={}, "
                  "thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 9️⃣  Final safety check
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
