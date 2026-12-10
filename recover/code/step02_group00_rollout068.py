# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving larger ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied.
    Zero entries stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    if beta <= 0:
        return X
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _diffuse_data(data, diff_op, n_iter: int):
    """
    Apply the diffusion operator ``diff_op`` repeatedly ``n_iter`` times.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (shape cells × cells).
    n_iter : int
        Number of diffusion steps (power of the operator).

    Returns
    -------
    np.ndarray
        Diffused matrix, dense.
    """
    for _ in range(max(n_iter, 0)):
        data = diff_op.dot(data)
    return data


def _scale_to_library(counts: np.ndarray, target_lib: np.ndarray) -> np.ndarray:
    """
    Rescale each row of ``counts`` so that its sum equals the corresponding entry
    in ``target_lib`` (the original library size). Rows that sum to zero are left
    unchanged.

    Parameters
    ----------
    counts : np.ndarray
        Non‑negative matrix (cells × genes).
    target_lib : np.ndarray, shape (n_cells,)
        Desired library size for each cell.

    Returns
    -------
    np.ndarray
        Row‑scaled matrix.
    """
    cur_sum = counts.sum(axis=1)
    # avoid division by zero – rows with sum zero stay zero
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.divide(target_lib, cur_sum,
                          out=np.ones_like(target_lib, dtype=np.float64),
                          where=cur_sum != 0)
    return counts * scale[:, None]


def magic_denoise(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.10,
    alpha: float = 0.20,
    min_val: float = 0.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion with
    *reversed* normalisation (diffuse the √‑counts first, then restore the
    original library size).

    The algorithm follows these steps

    1. √‑VST of raw counts.
    2. Build a k‑NN graph on the √‑values (no library‑size normalisation yet).
    3. Diffuse the √‑values (exact or Nystrom‑approximate).
    4. Linear blend of the original √‑values and the diffused ones
       (parameter ``alpha`` – 0 = raw, 1 = fully diffused).
    5. Inverse VST (square) and **per‑cell library‑size rescaling** to recover
       the original total counts.
    6. Optional shrinkage of tiny positive values (helps the Poisson loss).
    7. Optional hard‑thresholding – values below ``min_val`` are forced to zero.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction & diffusion hyper‑parameters.
        The defaults work well on PBMC; feel free to tune.

    beta_shrink : float, default 0.10
        Strength of the post‑processing shrinkage.
        Set to 0 to disable shrinkage.

    alpha : float, default 0.20
        Linear mixing weight for the diffused signal (0 → no diffusion,
        1 → pure diffusion).  Small values keep many true zeros → better
        Poisson loss while still benefitting from neighbour smoothing.

    min_val : float, default 0.0
        Hard threshold applied after shrinkage: all entries < ``min_val`` are set
        to zero.  Using a small positive value (e.g. 0.05) often improves the
        Poisson‑norm without hurting MSE.

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Square‑root VST (no normalisation yet)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Build the neighbour graph on √‑counts
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca if X_sqrt.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 3️⃣  Choose data representation (exact vs. Nystrom)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu          # light representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse the data ``t`` times
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 5️⃣  Project back to gene space (only needed for the Nystrom case)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_sqrt = graph.inverse_transform(data, columns=None)
    else:
        diffused_sqrt = data

    diffused_sqrt = scprep.utils.toarray(diffused_sqrt)

    # ------------------------------------------------------------------
    # 6️⃣  Linear blend of raw and diffused √‑values
    # ------------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0:
        alpha = 0.0
    elif alpha > 1:
        alpha = 1.0

    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 7️⃣  Inverse VST (square) → per‑cell library‑size rescaling
    # ------------------------------------------------------------------
    # Square back to (approximate) counts
    denoised = np.square(blended_sqrt)

    # Restore each cell's original total count (library size)
    orig_libsize = X_arr.sum(axis=1)      # shape (n_cells,)
    denoised = _scale_to_library(denoised, orig_libsize)

    # ------------------------------------------------------------------
    # 8️⃣  Optional shrinkage of tiny positives (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying shrinkage (beta={})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 9️⃣  Optional hard‑threshold (set ultra‑small values to exact zero)
    # ------------------------------------------------------------------
    if min_val > 0:
        if verbose:
            print("[magic_denoise] applying hard threshold (min_val={})".format(min_val))
        np.maximum(denoised, min_val, out=denoised)   # keep values >= min_val
        zero_mask = denoised < min_val
        denoised[zero_mask] = 0.0

    # ------------------------------------------------------------------
    # 🔚  Clip any possible negative values (numerical noise) and return
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    return denoised
