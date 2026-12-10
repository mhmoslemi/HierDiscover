# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark)
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Select the `n_hvg` most‑variable genes from a **row‑normalised** matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. VST‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of highly‑variable genes to retain.  If ``None`` or larger than
        the number of genes, all genes are kept.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # variance across cells (float64, ignore NaNs)
    variances = np.var(X_norm, axis=0)
    # ``np.argpartition`` is O(n) – retrieve the top‑n indices quickly
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(data, diff_op, n_iter):
    """
    Apply the diffusion operator `n_iter` times.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Matrix to be diffused (row‑wise).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix (output of ``graphtools.Graph``).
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

    # masks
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
    beta_shrink=0.06,
    shrink_thresh=0.75,
    blend_alpha=0.9,
    transform="anscombe",
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline with a *proper inverse variance‑stabilising transform*.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of nearest neighbours for the graph.  If ``None`` a sensible
        default (``max(5, int(0.01 * n_cells))``) is chosen.

    t : int, optional
        Diffusion power (how many times the transition matrix is applied).
        ``None`` → ``3`` for moderate smoothing.

    n_pca : int, optional
        Number of PCA dimensions for the graph; ``None`` → ``min(50,
        n_hvg)``.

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

    beta_shrink : float, default 0.06
        Strength of the small‑value shrinkage (see
        ``_shrink_small_values_conditional``).  Set to ``0`` to disable.

    shrink_thresh : float, default 0.75
        Upper bound for values considered “small” by the shrinkage step.

    blend_alpha : float, default 0.9
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).  ``0 ≤ α ≤ 1``.

    transform : {"sqrt", "anscombe"}, default "anscombe"
        Which variance‑stabilising transform to use.
        * ``sqrt``  →   ``√(X+0.5)``  (classical MAGIC)
        * ``anscombe`` → ``2·√(X+3/8)`` (better for pure Poisson noise).

    verbose : bool, default ``False``
        If ``True`` prints progress messages.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Ensure we are working with a dense float64 array (fast arithmetic)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # Reasonable defaults (they work well for the PBMC benchmark)
    if knn is None:
        knn = max(5, int(0.01 * n_cells))          # roughly 1 % of cells
    if t is None:
        t = 3                                       # classic MAGIC diffusion time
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
        print("[magic_denoise] params – knn:", knn, "t:", t,
              "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "beta_shrink:", beta_shrink,
              "blend_alpha:", blend_alpha, "transform:", transform)

    # --------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (VST)
    # --------------------------------------------------------------
    if transform == "sqrt":
        offset = 0.5
        factor = 1.0
        V = np.sqrt(X_arr + offset)
    elif transform == "anscombe":
        # Anscombe transform: 2·√(X + 3/8)
        offset = 3.0 / 8.0          # 0.375
        factor = 2.0
        V = factor * np.sqrt(X_arr + offset)
    else:
        raise ValueError("Unsupported transform '{}'. Choose 'sqrt' or 'anscombe'".format(transform))

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the VST space*
    # --------------------------------------------------------------
    # Normalise each cell to sum‑to‑1; also retrieve the original per‑cell
    # “library size” in the VST space (the denominator we will need for the
    # exact inverse step).
    V_norm, libsize_vst = scprep.normalize.library_size_normalize(
        V, rescale=1.0, return_library_size=True
    )   # V_norm rows sum to 1.0

    # --------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (graph construction only)
    # --------------------------------------------------------------
    hvgs = _select_hvg(V_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    V_graph = V_norm[:, hvgs]

    # --------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (graphtools)
    # --------------------------------------------------------------
    graph = graphtools.Graph(
        V_graph,
        n_pca=n_pca if V_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op        # row‑stochastic transition matrix

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised VST matrix
    # --------------------------------------------------------------
    data = V_norm
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣  (Optional) Blend with the raw normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print(f"[magic_denoise] blending diffused (α={blend_alpha}) with raw")
        data = blend_alpha * data + (1.0 - blend_alpha) * V_norm

    # --------------------------------------------------------------
    # 7️⃣  Exact inverse transform (undo VST & library‑size normalisation)
    # --------------------------------------------------------------
    #   a) Multiply back by the original VST library size (sum of V per cell)
    #   b) Apply the analytical inverse of the VST
    #   c) Clip negatives to zero
    # ``libsize_vst`` is a 1‑D array of length n_cells
    data = data * libsize_vst[:, None]          # back to V‑space

    if transform == "sqrt":
        # Inverse of √(x+½)  →  (·)² – ½
        data = np.square(data) - offset
    else:  # anscombe
        # Inverse of 2·√(x+3/8)  →  (·/2)² – 3/8
        data = (np.square(data) / (factor * factor)) - offset

    # Numerical safety – enforce non‑negativity before shrinkage
    np.maximum(data, 0, out=data)

    # --------------------------------------------------------------
    # 8️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # --------------------------------------------------------------
    # 9️⃣  Final safety – ensure no negative entries remain
    # --------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # --------------------------------------------------------------
    # 🔚  Return denoised matrix (same shape as the input)
    # --------------------------------------------------------------
    return data
