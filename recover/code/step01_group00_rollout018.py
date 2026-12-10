# ----------------------------------------------------------------------
#  Revised MAGIC‑style denoising (log‑CPM diffusion)
# ----------------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse


def _shrink_small_values(X, beta):
    """Shrink very small positive entries while leaving larger ones unchanged.

    For each positive element x returns   x**2 / (x + beta) .
    Zero entries stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength; larger values increase compression of tiny numbers.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunk values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _diffuse_data(data, diff_op, n_iter):
    """Repeatedly apply a diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    knn=10,
    t=2,
    n_pca=50,
    solver="approximate",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    beta_shrink=0.05,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    performed **after** a log‑CPM transformation (reversed‑normalisation).

    The algorithm follows the steps that gave the best Poisson score in the
    benchmark:

    1.  Compute per‑cell library sizes and transform the data to log‑CPM.
    2.  Build a k‑NN graph on the log‑CPM space (optionally with a Nystrom
        approximation for speed).
    3.  Diffuse the log‑CPM matrix `t` times with the learned transition matrix.
    4.  Inverse the log‑transform and rescale back to the original library‑size
        scale.
    5.  Optionally shrink extremely small positive entries (helps the Poisson
        loss without hurting MSE).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 10
        Number of nearest neighbours for the graph.
    t : int, default 2
        Diffusion steps (power of the diffusion operator).  Larger values give
        stronger smoothing.
    n_pca : int, default 50
        Dimensionality of the PCA subspace used by ``graphtools.Graph``.
        Set to ``None`` to skip the PCA step.
    solver : {"approximate", "exact"}, default "approximate"
        Use the Nystrom approximation (faster) or the exact diffusion operator.
    decay : float, default 1
        Decay factor for the Gaussian‑like kernel used by the graph builder.
    knn_max : int or None, default ``knn*3``
        Upper bound on neighbourhood size examined during graph construction.
    random_state : int or None
        Random seed for reproducible neighbour search.
    n_jobs : int, default 2
        Number of CPU cores that may be used by ``graphtools``.
    beta_shrink : float, default 0.05
        Strength of the shrinkage applied to tiny positive values after
        back‑transformation.  Set to 0 to disable.
    verbose : bool, default False
        If True, prints a few diagnostic messages.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, same shape as the input.
    """
    # ------------------------------------------------------------------
    # 1️⃣   Load data as a dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 2️⃣   Library‑size (total counts per cell) and log‑CPM transform
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1)
    # Guard against completely empty cells (should be rare)
    libsize = np.where(libsize == 0, 1.0, libsize)

    target_sum = 1e4                # CPM scaling factor
    scale = target_sum / libsize[:, None]   # (cells,1) broadcast factor
    cpm = X_arr * scale                         # CPM‑normalised matrix
    log_cpm = np.log1p(cpm)                     # log1p(CPM)

    # ------------------------------------------------------------------
    # 3️⃣   Build the neighbourhood graph in log‑CPM space
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        log_cpm,
        n_pca=n_pca if log_cpm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op        # rows of diff_op sum to 1

    # ------------------------------------------------------------------
    # 4️⃣   Choose the matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                 # low‑rank Nystrom representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣   Diffuse for ``t`` steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣   Inverse transform if we used the Nystrom approximation
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # Ensure a dense ndarray before the inverse log‑transform
    data = scprep.utils.toarray(data)

    # ------------------------------------------------------------------
    # 7️⃣   Back‑transform to CPM space (exp‑1) and then to raw counts
    # ------------------------------------------------------------------
    cpm_denoised = np.expm1(data)                 # undo log1p
    denoised = cpm_denoised * libsize[:, None] / target_sum

    # Clip any tiny negative numbers caused by numerical noise
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 8️⃣   Optional shrinkage of extremely small positive entries
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying shrinkage (beta =", beta_shrink, ")")
        denoised = _shrink_small_values(denoised, beta_shrink)

    return denoised
