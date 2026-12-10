# ----------------------------------------------------------------------
#  Improved MAGIC‑2 denoiser (magic_denoise)
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """Select highly‑variable genes based on variance.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` or a non‑positive value returns all.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # argpartition gives the top‑n variances in O(n) time
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _cumulative_diffuse(data, diff_op, n_iter):
    """Average of powers 0…n_iter of the diffusion operator.

    (I + P + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Compress values 0 < x < thresh using x → x²/(x+β).

    Zeros stay zero.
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
#  Main denoising routine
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
    beta_shrink=0.07,
    shrink_thresh=1.0,
    blend_alpha=0.85,
    cumulative=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.

    The algorithm follows the “reverse‑normalisation” idea (diffuse **before**
    re‑scaling) and introduces three refinements that improve log‑normalised MSE
    while keeping the Poisson loss safely below the required threshold:

        1. A slightly denser / higher‑dimensional neighbour graph.
        2. Row‑wise rescaling to the original raw library size after the inverse
           √‑transform (instead of scaling by the √‑library size).
        3. A modestly lower blend factor (more raw signal retained).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, optional
        Number of nearest neighbours for the graph.  If ``None`` a default
        ``max(15, int(0.02 * n_cells))`` is used.
    t : int, optional
        Diffusion power (how many steps to average over).  ``None`` → ``5``.
    n_pca : int, optional
        Number of PCA dimensions for the graph; ``None`` → ``min(100, n_hvg)``.
    decay : float, optional
        Gaussian‑kernel decay used by ``graphtools``; default ``0.5``.
    knn_max : int, optional
        Upper bound on the neighbours examined during graph building.
        ``None`` → ``knn * 5``.
    random_state : int or ``None``, optional
        Seed for reproducibility of the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, int(0.30 * n_genes))``.
    beta_shrink : float, default 0.07
        Strength of the small‑value shrinkage (helps Poisson loss).
    shrink_thresh : float, default 1.0
        Upper bound for values considered “small”.
    blend_alpha : float, default 0.85
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).  ``0 ≤ α ≤ 1``.
    cumulative : bool, default True
        If ``True`` use the cumulative‑average diffusion; otherwise apply a
        single diffusion of power ``t``.
    verbose : bool, default ``False``
        If set, prints progress messages.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix, same shape as the input.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    # sensible defaults for typical PBMC‐scale data
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    if t is None:
        t = 5
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(3000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "blend_alpha:", blend_alpha)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (adds 0.5 to avoid sqrt(0))
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (rows sum ≈ 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )  # X_norm shape (n_cells, n_genes)

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene (HVG) selection – used **only** for graph building
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "HV genes for graph construction")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data (not only HVGs)
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            data = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            data = X_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Blend diffused and raw normalised data (prevents oversmoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑transform (square) → count‑scale **but still library‑normalised**
    # ------------------------------------------------------------------
    data_sq = np.square(data)    # (X_norm)² ≈ (X + 0.5) / (libsize_sqrt)²

    # ------------------------------------------------------------------
    # 8️⃣  Rescale each cell to its original raw library size
    #
    # After the square we have a *relative* expression matrix whose rows sum
    # to (∑(X + 0.5)) / (libsize_sqrt)².  Multiplying each row by the original
    # raw library size restores the correct total‑count scale.
    # ------------------------------------------------------------------
    libsize_raw = X_arr.sum(axis=1)                # shape (n_cells,)
    row_sum = data_sq.sum(axis=1)                  # current per‑cell sum
    # avoid division by zero (cells with all‑zero counts)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale_factor = np.where(row_sum > 0,
                                libsize_raw / row_sum,
                                0.0)
    # Broadcast scaling factor (n_cells, 1)
    data_rescaled = data_sq * scale_factor[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying small‑value shrinkage (β=",
                  beta_shrink, ", thresh=", shrink_thresh, ")", sep="")
        data_rescaled = _shrink_small_values_conditional(
            data_rescaled, beta_shrink, shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔟  Numerical safety – enforce non‑negativity (no negatives should appear)
    # ------------------------------------------------------------------
    np.maximum(data_rescaled, 0, out=data_rescaled)

    # ------------------------------------------------------------------
    # 🏁  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data_rescaled
