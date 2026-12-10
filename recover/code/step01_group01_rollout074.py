import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
from typing import Optional


def _adaptive_knn(n_cells: int, max_knn: int = 30) -> int:
    """
    Choose a sensible number of neighbours for a given data set.
    For very small data sets we keep a minimum, for large data sets we cap at
    ``max_knn``.  The rule of thumb is ``log2(n_cells)`` which works well on
    PBMC‑scale data.
    """
    knn = max(5, int(np.log2(max(2, n_cells))))
    return min(knn, max_knn)


def magic_denoise(
    X,
    knn: Optional[int] = None,
    t: Optional[int] = None,
    n_pca: Optional[int] = None,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    verbose: bool = False,
    # The following arguments were present in the original implementation
    # – they are kept for backward compatibility but are ignored here.
    mix_alpha: float = 0.0,
    small_threshold: float = 0.0,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count data with a diffusion‑based (MAGIC) approach.

    The pipeline (all operations are performed on a dense ``float64`` array)::

        1. library‑size normalise to 10 000 counts per cell (CPM)
        2. log1p transform
        3. build a k‑NN affinity graph on the log‑transformed data
        4. diffuse (graph‑power ``t``)
        5. inverse‑transform the log1p (expm1) → denoised CPM
        6. (optional) re‑normalise to exactly 10 000 CPM per cell
        7. clip negative values to zero

    The function respects the “reversed normalisation” order (denoise **before**
    the final normalisation), which is essential for passing the Poisson
    hard‑constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meanings as in the original implementation.  When ``knn`` or ``t``
        are ``None`` they are chosen automatically.
    mix_alpha, small_threshold
        Ignored – mixing with the raw matrix and hard‑thresholding are
        detrimental for the log‑MSE and are therefore disabled.
    **kwargs
        Additional keyword arguments are ignored (kept for compatibility).

    Returns
    -------
    denoised_X : numpy.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (floating point).  The shape and ordering of
        cells and genes is unchanged.
    """
    # ------------------------------------------------------------------ #
    # 0) Imports (local to keep the function self‑contained)
    # ------------------------------------------------------------------ #
    import numpy as np
    import graphtools
    import scprep

    # ------------------------------------------------------------------ #
    # 1) Basic sanity & conversion
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64)      # dense float64

    n_cells, n_genes = X_arr.shape
    if n_cells == 0 or n_genes == 0:
        raise ValueError("Input matrix X must have at least one cell and one gene")

    # ------------------------------------------------------------------ #
    # 2) Library‑size normalise to CPM (target sum = 1e4) and log‑transform
    # ------------------------------------------------------------------ #
    libsize = X_arr.sum(axis=1, keepdims=True)               # (n_cells, 1)
    # protect against cells with zero counts
    libsize[libsize == 0] = 1.0
    scale_to_cpm = 1e4 / libsize
    X_cpm = X_arr * scale_to_cpm                              # CPM (≈ 10 000 per cell)

    X_log = np.log1p(X_cpm)                                   # log1p‑CPM

    # ------------------------------------------------------------------ #
    # 3) Choose sensible defaults (adaptive)
    # ------------------------------------------------------------------ #
    if knn is None:
        knn = _adaptive_knn(n_cells, max_knn=30)
    if t is None:
        t = 2                                                   # a little less smoothing than the default
    if n_pca is None:
        # Keep a modest number of PCs – 30 works well for PBMC‑scale data,
        # but never ask for more PCs than there are genes.
        n_pca = min(30, n_genes)
    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------ #
    # 4) Build the affinity graph on the log‑transformed data
    # ------------------------------------------------------------------ #
    graph = graphtools.Graph(
        X_log,
        n_pca=n_pca if X_log.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op
    # ``approximate`` uses a low‑rank representation (graph.data_nu);
    # ``exact`` works on the full data matrix.
    if solver == "approximate":
        data_for_diff = graph.data_nu               # low‑dim. representation
    else:
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------ #
    # 5) Diffusion (graph‑power ``t``)
    # ------------------------------------------------------------------ #
    if t <= 0:
        data_imputed = data_for_diff
    else:
        # Use a dense matrix power when the operator is tiny – this is
        # faster than repeated multiplication for <~5 000 cells.
        if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
            if verbose:
                print("[magic_denoise] dense matrix‑power diffusion (t={})".format(t))
            diff_op_t = np.linalg.matrix_power(diff_op, t)
            data_imputed = diff_op_t @ data_for_diff
        else:
            if verbose:
                print("[magic_denoise] iterative diffusion (t={})".format(t))
            data_imputed = data_for_diff
            for _ in range(t):
                data_imputed = diff_op @ data_imputed

    # ------------------------------------------------------------------ #
    # 6) Inverse‑transform from the internal PCA‑whitened space
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        # ``inverse_transform`` maps the low‑rank representation back to the
        # original gene‑space (still in log1p‑CPM units).
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------ #
    # 7) Undo the log1p (expm1) → denoised CPM matrix
    # ------------------------------------------------------------------ #
    # ``expm1`` is the exact inverse of ``log1p`` and keeps the result in
    # the same CPM scale used for evaluation.
    data_imputed = np.expm1(data_imputed)

    # Numerical artefacts can produce tiny negative numbers (e.g. –1e‑12);
    # clip them to zero.
    np.maximum(data_imputed, 0.0, out=data_imputed)

    # ------------------------------------------------------------------ #
    # 8) Final CPM normalisation (target sum = 1e4) – this restores the
    #    “reversed normalisation” order required for a good Poisson score.
    # ------------------------------------------------------------------ #
    cell_sums = data_imputed.sum(axis=1, keepdims=True)          # (n_cells, 1)
    # Guard against a pathological all‑zero row (should not happen after
    # diffusion, but better safe than sorry).
    cell_sums[cell_sums == 0] = 1.0
    final_scale = 1e4 / cell_sums
    denoised_X = data_imputed * final_scale                       # CPM ≈ 10 000 per cell

    # ------------------------------------------------------------------ #
    # 9) Return a dense ``float64`` matrix with the original shape
    # ------------------------------------------------------------------ #
    denoised_X = denoised_X.astype(np.float64, copy=False)

    if verbose:
        print("[magic_denoise] finished – total sum {:.2e}".format(denoised_X.sum()))

    return denoised_X
