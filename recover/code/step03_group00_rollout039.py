# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark) – version 2
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
#  Helper functions (top‑level – no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X, n_hvg):
    """
    Select `n_hvg` highly‑variable genes based on dispersion
    (variance / mean) computed on a row‑normalised matrix ``X``.
    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised (e.g. √‑transformed and library‑size normalised) data.
    n_hvg : int or None
        Number of genes to keep.  ``None`` or a value larger than the
        number of genes returns all genes.
    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X.shape[1]:
        return np.arange(X.shape[1])

    # mean and variance across cells (float64, ignore NaNs)
    mean = np.mean(X, axis=0)
    var = np.var(X, axis=0)
    # avoid division by zero – add a tiny epsilon
    epsilon = 1e-12
    disp = var / (mean + epsilon)

    # fast top‑k via argpartition
    hvgs = np.argpartition(-disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _compute_gene_scaling(X, eps=1e-6):
    """
    Compute a positive per‑gene scaling factor (√variance) for the
    supplied matrix ``X``.  Returned values are > ``eps``.
    """
    var = np.var(X, axis=0)
    scale = np.sqrt(var) + eps
    return scale


def _diffuse_data(data, diff_op, n_iter):
    """
    Apply the diffusion operator ``diff_op`` repeatedly.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Conditional shrinkage for values ``0 < x < thresh``:
        x → x² / (x + β)
    Zeros stay zero; larger values are unchanged.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)
    # shrink the small entries
    xs = X[small_mask]
    out[small_mask] = (xs * xs) / (xs + beta)
    # keep larger entries unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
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
    beta_shrink=0.12,
    shrink_thresh=1.0,
    blend_alpha=0.85,
    gene_scaling=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline with reverse‑normalisation.

    The algorithm follows these steps:
    1. √‑variance stabilising transform (with 0.5 pseudocount).
    2. Library‑size normalisation in √‑space (each cell → sum 1).
    3. Highly‑variable‑gene (HVG) selection based on dispersion.
    4. Optional gene‑wise scaling (√variance) for graph construction.
    5. Build a cell‑cell graph (graphtools) on the scaled HVGs.
    6. Diffuse the **full** normalised matrix for ``t`` steps.
    7. Blend the diffused matrix with the raw normalised matrix.
    8. Inverse √‑transform and restore the original library‑size factor.
    9. Conditional shrinkage of very small values (helps Poisson loss).
    10. Clip to ``>=0`` and return.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, optional
        Number of neighbours for the graph. Default: ``max(10, int(0.02*n_cells))``.
    t : int, optional
        Diffusion power (times the transition matrix is applied). Default: ``2``.
    n_pca : int, optional
        Dimensionality of PCA used internally by graphtools.
    decay : float, optional
        Gaussian‑kernel decay for the graph. Default ``0.5``.
    knn_max : int, optional
        Upper bound on neighbours examined during graph construction.
    random_state : int or ``None``, optional
        Seed for neighbour search reproducibility.
    n_jobs : int, default 2
        CPUs for graphtools.
    n_hvg : int, optional
        Number of HVGs for graph building. Default:
        ``min(4000, int(0.25*n_genes))``.
    beta_shrink : float, default 0.12
        Strength of the conditional shrinkage (see
        ``_shrink_small_values_conditional``). Set to ``0`` to skip.
    shrink_thresh : float, default 1.0
        Upper bound for values considered “small”.
    blend_alpha : float, default 0.85
        Weight of the diffused matrix when blending with the raw matrix.
        ``0 ≤ α ≤ 1``.
    gene_scaling : bool, default True
        If ``True``, scale HVGs by their √variance before graph construction.
    verbose : bool, default ``False``
        Print progress information.
    kwargs : dict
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

    # Dense view (needed for sqrt & graph construction)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if knn is None:
        knn = max(10, int(0.02 * n_cells))
    if t is None:
        t = 2
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params – knn:", knn, "t:", t,
              "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "beta_shrink:", beta_shrink,
              "blend_alpha:", blend_alpha, "gene_scaling:", gene_scaling)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)                     # tiny constant improves zero handling

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # X_norm now has row‑sums == 1.0

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (dispersion based)
    # ------------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "HV‑genes for graph")

    # ------------------------------------------------------------------
    # 4️⃣  Optional gene‑wise scaling for graph construction
    # ------------------------------------------------------------------
    X_graph = X_norm[:, hvgs]
    if gene_scaling:
        gene_scale = _compute_gene_scaling(X_graph, eps=1e-6)
        # Prevent division by zero (should not happen because eps > 0)
        X_graph = X_graph / gene_scale
        if verbose:
            print("[magic_denoise] applied gene‑wise scaling for graph")

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the **full** normalised data (not only HVGs)
    # ------------------------------------------------------------------
    data = X_norm
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    # data is in √‑space with rows summing to 1.
    data = np.square(data)                                 # (√‑space)² → count‑scale proxy
    # Multiply back by the original √‑library size per cell.
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 🔟  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
