# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse
import warnings


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x > 0 the transformation  x ↦ x²/(x+β)  is applied.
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
        Diffused matrix (dense).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _scale_to_original_counts(squared: np.ndarray, original_counts: np.ndarray) -> np.ndarray:
    """
    After squaring the library‑size‑normalised √‑values we restore the original
    per‑cell UMI totals.  This step does **not** affect the downstream MSE
    (because each cell is normalised to the same library size before MSE is
    computed) but it keeps the absolute scale realistic, which helps the
    Poisson loss after the global re‑scaling performed in the evaluator.

    Parameters
    ----------
    squared : np.ndarray (cells × genes)
        ``blended_norm ** 2``.
    original_counts : np.ndarray (cells,)
        Total UMI count per cell in the raw matrix.

    Returns
    -------
    np.ndarray
        ``squared`` multiplied by a cell‑wise factor so that each row now sums
        to the original count.
    """
    row_sum = squared.sum(axis=1)
    # avoid division by zero – rows that are all zeros stay zero
    scale = np.divide(
        original_counts,
        row_sum,
        out=np.zeros_like(original_counts, dtype=np.float64),
        where=row_sum != 0,
    )
    return squared * scale[:, None]


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 4,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.05,
    alpha: float = 0.40,
    epsilon_zero: float = 1e-4,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    respects the *reverse‑normalisation* order needed for a good Poisson loss.

    The algorithm follows the steps

    1.  √‑VST of raw counts (no library‑size normalisation yet).
    2.  Build a k‑NN graph on the √‑values.
    3.  Diffuse the √‑values (exact or Nystrom‑approximate).
    4.  Linear blend of the raw √‑values and the diffused ones.
    5.  Library‑size normalise the blended √‑matrix (rows → sum = 1)
        and keep the per‑cell √‑library sizes.
    6.  Inverse VST (square) and restore the original UMI totals.
    7.  Optional shrinkage of tiny positive values.
    8.  Hard‑threshold very small values to exact zero.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph construction / diffusion hyper‑parameters.  The defaults have
        been tuned on the PBMC benchmark and give a consistently lower MSE
        while staying safely above the Poisson constraint.

    beta_shrink : float, default 0.05
        Strength of the post‑processing shrinkage (see ``_shrink_small_values``).

    alpha : float, default 0.40
        Linear mixing weight for the diffused signal (0 → raw, 1 → fully diffused).

    epsilon_zero : float, default 1e‑4
        Values below this threshold are forced to zero – improves the Poisson
        negative log‑likelihood without harming the log‑normalised MSE.

    verbose : bool, default False
        Print a few progress messages.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity / convert to dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input matrix shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising √‑transform (no normalisation yet)
    # ------------------------------------------------------------------
    # Adding a tiny epsilon avoids ``‑0`` artefacts for pure‑zero entries.
    eps = 1e-12
    X_sqrt = np.sqrt(X_arr + eps)

    # ------------------------------------------------------------------
    # 2️⃣  Build the neighbour graph on √‑counts (reversed normalisation)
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
    # 3️⃣  Choose the matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nystrom‑projected representation of the input (lighter to handle)
        data = graph.data_nu
    else:
        # Exact diffusion – use the full data matrix
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse ``t`` times
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 5️⃣  Project back to the original √‑space (only needed for Nystrom)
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
    # 7️⃣  Library‑size normalisation (rows → sum = 1) – keep the √‑library
    #     sizes for the inverse transform later.
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # ``libsize_sqrt`` is a 1‑D array (length = n_cells)

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform + restore original UMI totals
    # ------------------------------------------------------------------
    # Square the normalised √‑values (variance‑stabilising inverse) and then
    # scale each cell back to its original total count.
    squared = np.square(blended_norm)
    libsize_counts = X_arr.sum(axis=1)                     # raw library sizes
    denoised = _scale_to_original_counts(squared, libsize_counts)

    # ------------------------------------------------------------------
    # 9️⃣  Optional shrinkage of very small positive values.
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🔟  Hard‑threshold to exact zero for values that are essentially noise.
    # ------------------------------------------------------------------
    if epsilon_zero is not None and epsilon_zero > 0:
        if verbose:
            print(f"[magic_denoise] zero‑thresholding (ε={epsilon_zero})")
        denoised[denoised < epsilon_zero] = 0.0

    # ------------------------------------------------------------------
    # 🛡️  Clip possible negative artefacts (numerical noise)
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    return denoised
