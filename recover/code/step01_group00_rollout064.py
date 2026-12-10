# ----------------------------------------------------------------------
#  Fast, reverse‑normalisation MAGIC denoiser
# ----------------------------------------------------------------------
#  Required imports – they are deliberately placed at module level so that
#  the function can be used as a drop‑in replacement for the original
#  implementation.
# ----------------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving larger ones unchanged.

    For x>0 the transformation is
        f(x) = x**2 / (x + beta)

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength; larger values compress small numbers more.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunk values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _diffuse(data, diff_op, n_iter):
    """Repeatedly apply the diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    beta_shrink: float = 0.05,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion
    operator while respecting the “reverse‑normalisation’’ recommendation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 10
        Number of nearest neighbours for the graph.
    t : int, default 2
        Diffusion steps (graph power). Small values keep more signal.
    n_pca : int, default 50
        Dimensionality of the PCA subspace used by ``graphtools.Graph``.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the Nystrom (fast) approximation or the exact operator.
    decay : float, default 1.0
        Decay factor of the Gaussian kernel in graph construction.
    knn_max : int or None, default ``knn*3``
        Max neighbours examined while building the k‑NN graph.
    random_state : int or None, optional
        Seed for the neighbour search.
    n_jobs : int, default 2
        CPUs used by graphtools.
    beta_shrink : float, default 0.05
        Strength of the small‑value shrinkage (set to 0 to disable).
    verbose : bool, default False
        Print a few diagnostic messages.
    **kwargs : dict
        Additional arguments are ignored (kept for backward compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Convert to dense float array and compute library sizes
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input matrix shape:", X_arr.shape)

    # library size per cell (total UMI counts)
    libsize = X_arr.sum(axis=1).astype(np.float64)          # (n_cells,)
    # avoid division by zero – cells with zero reads are rare but possible
    libsize_safe = np.where(libsize > 0, libsize, 1e-12)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising √‑transform (no cell‑wise L1 normalisation)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)                                 # still in raw scale

    # Scale each cell by the √‑library size → √‑fraction (L2‑normalised)
    sqrt_libsize = np.sqrt(libsize_safe)[:, None]           # (n_cells,1)
    X_input = X_sqrt / sqrt_libsize                          # √(counts / libsize)

    # ------------------------------------------------------------------
    # 3️⃣  Build the neighbour graph on the √‑fraction matrix
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_input,
        n_pca=n_pca if X_input.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
        metric="euclidean",
    )
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 4️⃣  Choose the representation that will be diffused
    # ------------------------------------------------------------------
    data = graph.data_nu if solver == "approximate" else graph.data

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse ``t`` times
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  (If Nystrom) map back to the full cell space
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # Force a dense array – ``scprep`` knows how to handle sparse data as
    # well, but the subsequent arithmetic is easier on ndarrays.
    data = scprep.utils.toarray(data)

    # ------------------------------------------------------------------
    # 7️⃣  Undo the √‑fraction scaling and the √‑transform
    # ------------------------------------------------------------------
    # (a) bring back the √‑library‑size factor
    data = data * sqrt_libsize          # back to √‑space (still √‑scaled)
    # (b) square → estimates on the original count scale (up to a constant)
    data = np.square(data)

    # ------------------------------------------------------------------
    # 8️⃣  Re‑scale each cell to its original library size
    # ------------------------------------------------------------------
    # After diffusion the row sums are no longer exactly the original total.
    # We therefore rescale each cell so that the total UMI count matches the
    # observed library size – this keeps the global Poisson loss low.
    row_sum = data.sum(axis=1)
    scale = libsize_safe / np.maximum(row_sum, 1e-12)      # (n_cells,)
    data = data * scale[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Small‑value shrinkage (helps the Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Shrink small values – beta =", beta_shrink)
        data = _shrink_small_values(data, beta_shrink)

    # ------------------------------------------------------------------
    # 10️⃣  Final sanity‑check and return
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)   # numerical safety
    return data
