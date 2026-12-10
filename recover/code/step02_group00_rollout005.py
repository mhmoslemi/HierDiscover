# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse
import sklearn.metrics  # needed only for the external evaluation code


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β) is applied.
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
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _diffuse_data(data, diff_op, n_iter):
    """
    Repeatedly apply the diffusion operator.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (shape cells × cells).
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Diffused matrix (dense).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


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
    beta_shrink: float = 0.1,
    alpha: float = 0.15,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    respects the *reversed* normalisation trick.

    The workflow is:

    1. √‑VST of raw counts (no library‑size normalisation).
    2. Build a k‑NN graph on the √‑values.
    3. Diffuse the √‑values (exact or Nystrom‑approximate).
    4. Linear blend of raw and diffused √‑values (weight ``alpha``).
    5. **Inverse** √‑transform (square) and rescale each cell to its original
       total count – this replaces the heuristic scaling used previously.
    6. Optional shrinkage of tiny positive values (helps the Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph
        Construction / diffusion hyper‑parameters.
    beta_shrink : float, default 0.1
        Strength of the post‑processing shrinkage.  Set to 0 to disable.
    alpha : float, default 0.15
        Linear mixing weight for the diffused signal (0 → raw, 1 → fully
        diffused).  Small values preserve true zeros → better Poisson loss.
    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic sanity / conversion
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  √‑VST (variance‑stabilising transform) – no library normalisation yet
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 2️⃣  Build the neighbour graph on the √‑data (reversed normalisation)
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 3️⃣  Diffuse the √‑counts
    # --------------------------------------------------------------
    if solver == "approximate":
        # work in the low‑dimensional Nystrom space for speed
        data = graph.data_nu            # (cells × n_components)
        diffused_low = _diffuse_data(data, diff_op, t)
        diffused_sqrt = graph.inverse_transform(diffused_low, columns=None)
    else:
        # exact diffusion on the full √‑matrix
        diffused_sqrt = _diffuse_data(X_sqrt, diff_op, t)

    # --------------------------------------------------------------
    # 4️⃣  Linear blend of raw and diffused √‑values
    # --------------------------------------------------------------
    alpha = float(alpha)
    alpha = np.clip(alpha, 0.0, 1.0)

    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # --------------------------------------------------------------
    # 5️⃣  Inverse √‑transform + restore original library sizes
    # --------------------------------------------------------------
    # Square to return to (approximate) count space
    denoised = np.square(blended_sqrt)

    # Rescale each cell to its original total count
    original_libsize = X_arr.sum(axis=1)               # shape (n_cells,)
    denoised_cell_sum = denoised.sum(axis=1)           # shape (n_cells,)

    # Avoid division by zero – cells with zero sum keep zero output
    eps = 1e-12
    scale = np.where(denoised_cell_sum > eps,
                     original_libsize / denoised_cell_sum,
                     0.0)

    denoised = denoised * scale[:, None]

    # Clip possible tiny negatives that can appear from numerical noise
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 6️⃣  Optional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying shrinkage (beta = {})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 🔚  Return a dense array with the same shape as the input.
    # --------------------------------------------------------------
    return denoised
