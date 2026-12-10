import numpy as np
import graphtools
import scprep


def _ipf_balance(mat, target_rows, target_cols, n_iter=2):
    """
    Iterative proportional fitting (matrix balancing).

    Scales ``mat`` so that its row sums approach ``target_rows`` and its
    column sums approach ``target_cols``.  Only a few iterations are needed
    for a good approximation and the operation is cheap for typical scRNA‑seq
    sizes (a few thousand cells × a few thousand genes).

    Parameters
    ----------
    mat : np.ndarray (n_cells, n_genes)
        Matrix to be balanced – must be non‑negative.
    target_rows : np.ndarray (n_cells,)
        Desired row sums (original library sizes).
    target_cols : np.ndarray (n_genes,)
        Desired column sums (original gene totals).
    n_iter : int, default 2
        Number of row/column scaling passes.

    Returns
    -------
    np.ndarray
        Balanced matrix of the same shape as ``mat``.
    """
    # Work on a float copy to avoid modifying the caller’s data.
    mat = mat.astype(np.float64, copy=True)

    for _ in range(n_iter):
        # ---- row scaling -------------------------------------------------
        cur_row = mat.sum(axis=1)
        # avoid division by zero – rows that are exactly zero stay zero
        row_factor = np.where(cur_row != 0,
                              target_rows / cur_row,
                              0.0)
        mat = mat * row_factor[:, None]

        # ---- column scaling ----------------------------------------------
        cur_col = mat.sum(axis=0)
        col_factor = np.where(cur_col != 0,
                              target_cols / cur_col,
                              0.0)
        mat = mat * col_factor[None, :]

    return mat


def magic_denoise(
    X,
    knn=5,
    t=3,
    n_pca=30,
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    transform="sqrt",
    ipf_iter=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based
    approach that **normalises after** diffusion (the “reversed normalisation”
    trick).  The implementation follows the ideas of the original MAGIC
    algorithm but removes the pre‑diffusion library‑size normalisation and
    adds an optional IPF balancing step that forces the denoised matrix to
    have the same row‑ and column‑sums as the input.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (can be dense or sparse).  Must contain only
        non‑negative values.

    knn : int, default 5
        Number of nearest neighbours used to build the affinity graph.

    t : int, default 3
        Diffusion time – the diffusion operator is applied ``t`` times.

    n_pca : int, default 30
        Dimensionality of the PCA embedding that the graph is built on.
        If the number of genes is smaller than ``n_pca`` the argument is
        ignored.

    decay : float, default 1
        Controls the width of the kernel used for the affinity matrix.

    knn_max : int or None, default ``knn*3``
        Maximum number of neighbours examined during the knn search.

    random_state : int, Generator or None, default None
        Seed for the stochastic parts of the graph construction.

    n_jobs : int, default 2
        Number of CPU cores to use for parallel parts (nearest‑neighbour
        search and PCA).

    transform : {"sqrt", "log1p"}, default "sqrt"
        Variance‑stabilising transformation applied before diffusion.
        ``sqrt`` is the classic MAGIC transform; ``log1p`` can be used as
        an alternative.

    ipf_iter : int, default 2
        Number of IPF (row / column balancing) iterations to apply after
        diffusion.  ``0`` disables the step.

    verbose : bool, default False
        If true, prints a few progress messages.

    **kwargs
        Ignored – kept only for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (continuous) count matrix.  Values are non‑negative
        and have the same overall row‑ and column‑totals as the input when
        ``ipf_iter>0``.
    """
    # --------------------------------------------------------------------- #
    # 1.  Input handling & bookkeeping
    # --------------------------------------------------------------------- #
    X = scprep.utils.toarray(X).astype(np.float64, copy=False)

    # Original totals – needed for later re‑scaling
    orig_row_sum = X.sum(axis=1)          # library size per cell
    orig_col_sum = X.sum(axis=0)          # total counts per gene

    # Guard against rows/genes with zero counts (unlikely but possible)
    # Adding a tiny epsilon would break the balancing equations, so we keep
    # zeros as‑is and let the scaling factors become zero where appropriate.
    # --------------------------------------------------------------------- #
    # 2.  Variance stabilising transform (only for the diffusion step)
    # --------------------------------------------------------------------- #
    if transform == "sqrt":
        X_work = np.sqrt(X)
    elif transform == "log1p":
        X_work = np.log1p(X)
    else:
        raise ValueError(f"Unsupported transform {transform!r}. "
                         "Choose 'sqrt' or 'log1p'.")

    # --------------------------------------------------------------------- #
    # 3.  Build the diffusion graph on the *un‑normalised* data
    # --------------------------------------------------------------------- #
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_work,
        n_pca=n_pca if X_work.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=1 if verbose else 0,
    )
    diff_op = graph.diff_op  # typically a sparse row‑stochastic matrix

    # --------------------------------------------------------------------- #
    # 4.  Diffusion (t repeated multiplications)
    # --------------------------------------------------------------------- #
    data = X_work
    for _ in range(t):
        data = diff_op.dot(data)

    # --------------------------------------------------------------------- #
    # 5.  Inverse transform – back to the original count scale
    # --------------------------------------------------------------------- #
    if transform == "sqrt":
        data = np.square(data)
    else:  # log1p
        data = np.expm1(data)

    # --------------------------------------------------------------------- #
    # 6.  Optional IPF balancing (row‑ and column‑total preservation)
    # --------------------------------------------------------------------- #
    if ipf_iter > 0:
        data = _ipf_balance(data, orig_row_sum, orig_col_sum, n_iter=ipf_iter)
    else:
        # Simple row‑scaling only (identical to the original MAGIC post‑step)
        cur_row_sum = data.sum(axis=1)
        row_factor = np.where(cur_row_sum != 0,
                              orig_row_sum / cur_row_sum,
                              0.0)
        data = data * row_factor[:, None]

    # --------------------------------------------------------------------- #
    # 7.  Final safety – ensure non‑negative predictions
    # --------------------------------------------------------------------- #
    np.maximum(data, 0, out=data)

    if verbose:
        mse_dummy = None  # placeholder – real evaluation is done elsewhere
        print("[magic_denoise] finished – shape:", data.shape)

    return data
