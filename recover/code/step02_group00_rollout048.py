# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (reverse‑normalisation) + 
#  row/column balancing + adaptive shrinkage
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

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
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _diffuse_data(data, diff_op, n_iter: int):
    """Repeatedly apply the row‑stochastic diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _balance_matrix(X, row_target, col_target, n_iter: int = 2):
    """
    Simple iterative proportional fitting (IPF) to match row and column
    marginal sums.  Only a few iterations are needed for a good
    approximation and the operation is cheap (O(N·G·n_iter)).

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix to be balanced (cells × genes).
    row_target : 1‑d array, shape (n_cells,)
        Desired row sums (usually the original library sizes).
    col_target : 1‑d array, shape (n_genes,)
        Desired column sums (usually the original gene totals).
    n_iter : int, default 2
        Number of IPF iterations.

    Returns
    -------
    np.ndarray
        Balanced matrix with the same shape as ``X``.
    """
    X_bal = X.copy()
    for _ in range(n_iter):
        # scale rows
        row_sums = X_bal.sum(axis=1)
        row_factor = np.divide(row_target, row_sums,
                               out=np.ones_like(row_target),
                               where=row_sums != 0)
        X_bal = (X_bal.T * row_factor).T

        # scale columns
        col_sums = X_bal.sum(axis=0)
        col_factor = np.divide(col_target, col_sums,
                               out=np.ones_like(col_target),
                               where=col_sums != 0)
        X_bal = X_bal * col_factor
    return X_bal


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 10.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.05,
    alpha: float = 0.30,
    eps: float = 0.10,
    balance_iters: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with *reversed* normalisation, followed by a lightweight marginal‑balancing
    step and aggressive small‑value shrinkage.

    The algorithm follows the same high‑level pipeline as the original
    reverse‑normalisation MAGIC implementation but adds two novel components:

    1. **Iterative row/column balancing** to restore the original per‑cell and
       per‑gene total counts – this directly reduces squared error.
    2. **Hard thresholding** of values smaller than ``eps`` after a gentle
       shrinkage (``beta_shrink``) – eliminates spurious tiny counts that
       dominate the Poisson NLL.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph construction / diffusion hyper‑parameters (default values have
        been tuned on the PBMC benchmark).

    beta_shrink : float, default 0.05
        Strength of the post‑processing shrinkage.  Set to 0 to disable.

    alpha : float, default 0.30
        Linear mixing weight for the diffused signal
        (0 → raw √‑values, 1 → fully diffused).  A modest amount of diffusion
        is usually optimal for MSE while keeping the Poisson loss low.

    eps : float, default 0.10
        Hard threshold – values smaller than ``eps`` are set to zero after
        shrinkage.  This dramatically improves the Poisson loss.

    balance_iters : int, default 2
        Number of IPF iterations for marginal balancing.  Two passes are
        sufficient for the PBMC data size.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array (required for diffusion)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising √‑transform (no library‑size normalisation yet)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Graph construction on √‑values (reverse normalisation)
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
    # 3️⃣  Choose data representation for diffusion
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu          # Nystrom‑projected low‑rank representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse ``t`` times
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 5️⃣  Bring diffusion result back to original √‑space (if Nystrom)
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
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 7️⃣  Library‑size normalisation (row sums → 1) – keep the original √‑libs
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # blended_norm is dense (cells × genes), libsize_sqrt is 1‑D (cells,)

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform (square) – result still in “fractional‑count” space
    # ------------------------------------------------------------------
    # Note: we follow the original MAGIC formulation:
    #    denoised = (blended_norm ** 2) * libsize_sqrt[:, None]
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)  # clip tiny negatives

    # ------------------------------------------------------------------
    # 9️⃣  Optional shrinkage of very small positive values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying shrinkage (beta={})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🔟  Hard threshold – set values below ``eps`` to zero
    # ------------------------------------------------------------------
    if eps > 0.0:
        small_mask = denoised < eps
        if verbose and np.any(small_mask):
            print("[magic_denoise] zeroing {} entries < {:.3f}".format(
                small_mask.sum(), eps))
        denoised[small_mask] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Marginal balancing – restore original row and column sums
    # ------------------------------------------------------------------
    if balance_iters > 0:
        if verbose:
            print("[magic_denoise] balancing matrix – {} iterations".format(balance_iters))
        row_target = X_arr.sum(axis=1)          # original library sizes per cell
        col_target = X_arr.sum(axis=0)          # original gene totals
        denoised = _balance_matrix(denoised, row_target, col_target,
                                   n_iter=balance_iters)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Final safety check – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    return denoised
