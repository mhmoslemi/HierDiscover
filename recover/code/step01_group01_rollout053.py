import numpy as np
import scprep
import graphtools
import scipy.sparse


def _column_standardize(X, eps=1e-12):
    """
    Zero‑mean / unit‑variance standardisation per gene (column).

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Input matrix (floating point, already VST‑transformed).
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    X_std : np.ndarray, shape (n_cells, n_genes)
        Standardised matrix.
    means : np.ndarray, shape (n_genes,)
        Column means that were subtracted.
    stds : np.ndarray, shape (n_genes,)
        Column standard deviations that were used for scaling.
    """
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    # Genes with zero variance are left unchanged (std = 1)
    stds[stds < eps] = 1.0
    X_std = (X - means) / stds
    return X_std, means, stds


def _column_unstandardize(X_std, means, stds):
    """Undo the column standardisation performed by ``_column_standardize``."""
    return X_std * stds + means


def magic_denoise(
    X,
    knn=30,
    t=2,
    n_pca=100,
    solver="approximate",
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    verbose=False,
    mix_alpha=0.01,
    small_threshold=0.1,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense, sparse or any array‑like object).

    knn : int, default 30
        Number of neighbours for the affinity graph.
    t : int, default 2
        Diffusion steps (graph power).  ``t=2`` gives a gentler smoothing
        than the classic ``t=3``.
    n_pca : int, default 100
        Number of principal components kept when the graph builds its
        low‑rank approximation.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the Nystrom low‑rank approximation (fast) or the
        exact diffusion operator.
    decay : float, default 0.5
        Gaussian kernel decay – smaller values make the kernel more
        local.
    knn_max : int or None, default None (=> ``3 * knn``)
        Upper neighbour bound before the decay is applied.
    random_state : int or np.random.RandomState, optional
        Seed for reproducible neighbour selection.
    n_jobs : int, default 2
        Parallel threads used by ``graphtools`` (if the backend respects it).
    verbose : bool, default False
        Print progress information.
    mix_alpha : float in [0, 1], default 0.01
        Linear mixing weight for the raw counts.  A tiny weight reduces
        over‑smoothing while keeping the Poisson loss low.
    small_threshold : float, default 0.1
        Values below this after the inverse transform are set to zero –
        removes spurious tiny signals that inflate the log‑MSE.
    **kwargs :
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------ #
    # 1) Input handling & basic statistics
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    # Convert sparse / unknown types to a dense float64 array.
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # Library size per cell (sum of raw counts) – needed to restore the
    # original sequencing depth after diffusion.
    libsize = X_arr.sum(axis=1)

    # ------------------------------------------------------------------ #
    # 2) Variance‑stabilising transform (square‑root) and gene‑wise
    #    standardisation – *no* library‑size normalisation yet.
    # ------------------------------------------------------------------ #
    X_sqrt = np.sqrt(X_arr)
    X_std, gene_means, gene_stds = _column_standardize(X_sqrt)

    # ------------------------------------------------------------------ #
    # 3) Build the affinity graph on the standardised √‑counts.
    # ------------------------------------------------------------------ #
    if verbose:
        print("[magic_denoise] building graph (knn=%d, n_pca=%d, decay=%g)" %
              (knn, n_pca, decay))

    graph = graphtools.Graph(
        X_std,
        n_pca=n_pca if X_std.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op
    if solver == "approximate":
        data_for_diff = graph.data_nu          # low‑rank data used for diffusion
    else:
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------ #
    # 4) Diffusion (t graph‑power steps).  Use an iterative scheme that
    #    works for both sparse‐ and dense‑diffusion operators.
    # ------------------------------------------------------------------ #
    if t <= 0:
        data_imputed = data_for_diff
    else:
        data_imputed = data_for_diff
        if verbose:
            print("[magic_denoise] diffusing (t = %d)" % t)
        for _ in range(t):
            data_imputed = diff_op @ data_imputed

    # ------------------------------------------------------------------ #
    # 5) Inverse the internal transforms:
    #    * approximate solver → undo the whitening performed by Graph
    #    * column‑standardisation → back to √‑counts
    #    * square → original count scale
    #    * restore per‑cell library size (global depth)
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Undo our gene‑wise standardisation
    data_imputed = _column_unstandardize(data_imputed, gene_means, gene_stds)

    # Undo the square‑root VST
    data_imputed = np.square(data_imputed)

    # Rescale each cell to its original library size.
    # (Avoid division by zero for empty cells)
    cell_sums = data_imputed.sum(axis=1)
    # ``where`` protects against zero‑sum rows.
    scale_factors = np.divide(
        libsize,
        cell_sums,
        out=np.ones_like(libsize),
        where=cell_sums != 0,
    )
    data_imputed = data_imputed * scale_factors[:, None]

    # ------------------------------------------------------------------ #
    # 6) Optional mixing with the raw counts (tiny bias‑variance trade‑off)
    # ------------------------------------------------------------------ #
    if mix_alpha is not None and mix_alpha > 0.0:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        data_imputed = (1.0 - mix_alpha) * data_imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 7) Hard‑threshold very small values – removes spurious noise that
    #    inflates the log‑MSE.
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        data_imputed[data_imputed < small_threshold] = 0.0

    # Numerical safety – tiny negative numbers can appear after the
    # matrix multiplications.
    data_imputed = np.maximum(data_imputed, 0.0)

    denoised_X = data_imputed.astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum = %.2f" % denoised_X.sum())

    return denoised_X
