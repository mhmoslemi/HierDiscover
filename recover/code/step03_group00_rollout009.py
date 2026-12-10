# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark – version 2)
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
#  Helper utilities
# ----------------------------------------------------------------------


def _sqrt_transform(X, offset=0.5):
    """
    Variance‑stabilising square‑root transform.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (non‑negative).
    offset : float, default 0.5
        Constant added before the square‑root.  ``offset=3/8`` implements the
        Anscombe transform; the default matches the original MAGIC code.

    Returns
    -------
    X_sqrt : np.ndarray, dtype=float64
        Square‑root‑transformed matrix.
    """
    return np.sqrt(X.astype(np.float64, copy=False) + offset)


def _select_hvg_dispersion(X_norm, n_hvg, min_mean=0.01):
    """
    Select highly‑variable genes using dispersion = variance / mean.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (each row sums to 1).
    n_hvg : int
        Number of genes to keep.
    min_mean : float, optional (default = 0.01)
        Minimum mean expression a gene must have to be considered.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # means and variances in √‑space (already normalised per cell)
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # dispersion = var / mean (add tiny eps to avoid div‑by‑zero)
    dispersion = gene_vars / (gene_means + 1e-12)

    # filter out very lowly‑expressed genes
    valid = gene_means >= min_mean
    if np.sum(valid) < n_hvg:
        # not enough genes pass the filter – fall back to variance only
        idx = np.argpartition(-gene_vars, n_hvg - 1)[:n_hvg]
        return idx

    # rank by dispersion among the valid genes
    dispersion_valid = dispersion[valid]
    valid_idx = np.where(valid)[0]
    top = np.argpartition(-dispersion_valid, n_hvg - 1)[:n_hvg]
    hvgs = valid_idx[top]
    return hvgs


def _diffuse_data(data, diff_op, n_iter):
    """
    Apply diffusion operator `diff_op` repeatedly.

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
    Compress very small positive entries while leaving larger ones untouched.

    For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray (non‑negative)
        Input matrix (cells × genes).
    beta : float
        Shrinkage strength; larger values give stronger compression.
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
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
    beta_shrink=0.08,
    shrink_thresh=1.0,
    blend_alpha=0.6,
    offset_sqrt=0.5,
    min_gene_mean=0.01,
    gene_total_scaling=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline that respects the Poisson‑loss constraint.

    The implementation follows the “reverse‑normalisation” idea (diffusion
    performed **before** scaling back to raw counts) and adds several
    improvements (Anscombe transform, dispersion‑based HVG selection,
    gene‑wise total matching, more conservative diffusion).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, optional
        Number of nearest neighbours for the graph.  If ``None`` a default
        of ``max(5, int(0.01 * n_cells))`` is used.
    t : int, optional
        Diffusion power (how many times the transition matrix is applied).
        ``None`` → ``2`` (moderate smoothing).
    n_pca : int, optional
        Number of PCA dimensions for the graph; ``None`` → ``min(50, n_hvg)``.
    decay : float, optional
        Gaussian‑kernel decay in graph construction; default ``0.5``.
    knn_max : int, optional
        Upper bound on the neighbours examined during graph building.
        ``None`` → ``knn * 3``.
    random_state : int or ``None``, optional
        Random seed for reproducibility of the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, int(0.2 * n_genes))``.
    beta_shrink : float, default 0.08
        Strength of the small‑value shrinkage (see
        ``_shrink_small_values_conditional``).  Set to ``0`` to disable.
    shrink_thresh : float, default 1.0
        Upper bound for values considered “small”.
    blend_alpha : float, default 0.6
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``alpha * diffused + (1‑alpha) * raw``).  ``0 ≤ alpha ≤ 1``.
    offset_sqrt : float, default 0.5
        Constant added before the square‑root transform.  ``0.375`` gives the
        classic Anscombe transform.
    min_gene_mean : float, default 0.01
        Minimum mean expression (in √‑normalised space) for a gene to be
        considered in HVG selection.
    gene_total_scaling : bool, default True
        If ``True`` rescales each gene after back‑transform so that the
        column‑sum matches the original count matrix.
    verbose : bool, default ``False``
        If ``True`` prints progress messages.
    **kwargs :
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

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    if knn is None:
        knn = max(5, int(0.01 * n_cells))          # ~1 % of cells
    if t is None:
        t = 2                                      # fewer smoothing steps
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    if verbose:
        print("[magic_denoise] X shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params – knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "blend_alpha:", blend_alpha,
              "offset_sqrt:", offset_sqrt, "beta_shrink:", beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform (Anscombe / simple sqrt)
    # ------------------------------------------------------------------
    X_sqrt = _sqrt_transform(X_arr, offset=offset_sqrt)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    # After this step each cell sums to 1.0
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # libsize_sqrt is (n_cells,) – the per‑cell sum of sqrt‑transformed counts

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (dispersion‑based)
    # ------------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg, min_mean=min_gene_mean)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "HV‑genes for graph construction")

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
    diff_op = graph.diff_op          # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data (not only the HVGs)
    # ------------------------------------------------------------------
    data = X_norm
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) "
                  "with raw".format(blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Exact inverse √‑transform and restoration of original library size
    # ------------------------------------------------------------------
    #   X_norm (row‑sums = 1) → multiply back by per‑cell √‑library size
    #   → square → subtract the offset used in the forward transform.
    #   This yields an estimate of the original count matrix.
    #   The result is still float; later steps will enforce non‑negativity.
    X_sqrt_est = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )               # shape (n_cells, n_genes)
    denoised = np.square(X_sqrt_est) - offset_sqrt

    # ------------------------------------------------------------------
    # 8️⃣  Optional per‑gene total‑matching scaling
    # ------------------------------------------------------------------
    if gene_total_scaling:
        # Preserve the original column‑sums (helps the MSE after
        # log‑normalisation).  Genes that are completely zero in the
        # denoised matrix keep a factor of 0.
        orig_gene_sum = X_arr.sum(axis=0)          # (n_genes,)
        den_gene_sum = denoised.sum(axis=0)        # (n_genes,)

        # Compute scaling factors safely
        with np.errstate(divide="ignore", invalid="ignore"):
            scale_factor = np.divide(
                orig_gene_sum,
                den_gene_sum,
                out=np.zeros_like(orig_gene_sum, dtype=np.float64),
                where=den_gene_sum != 0,
            )
        # Broadcast column‑wise multiplication
        denoised *= scale_factor

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔟  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return denoised
