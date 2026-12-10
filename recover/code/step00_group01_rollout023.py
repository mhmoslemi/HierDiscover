import numpy as np
import graphtools
import scprep
import scipy.sparse


def _scale_to_library_size(mat, target_libsize):
    """
    Rescale every cell of ``mat`` to the library size given in ``target_libsize``.
    ``target_libsize`` must be a column vector of shape (n_cells, 1).
    """
    current_sum = mat.sum(axis=1, keepdims=True)
    # avoid division by zero – if a cell became all‑zeros we keep it zero
    scale = np.divide(target_libsize, current_sum,
                      out=np.zeros_like(target_libsize),
                      where=current_sum != 0)
    return mat * scale


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    threshold: float = 1.0,
):
    """
    Denoise a raw count matrix with a diffusion‑based (MAGIC) algorithm
    using the *reversed* normalisation order.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (can be sparse).
    knn : int, default 30
        Number of neighbours for the graph.
    t : int, default 2
        Diffusion time (number of diffusion steps).
    n_pca : int, default 50
        Number of PCA components used internally by graphtools.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the Nystrom approximation (fast) or the exact
        diffusion operator.
    decay : float, default 1.0
        Decay parameter for the kernel (default of MAGIC).
    knn_max : int | None, default None
        Upper bound on the number of neighbours explored; if ``None`` the
        function uses ``knn * 3``.
    random_state : int | None, default None
        Random seed for the graph construction.
    n_jobs : int, default 1
        Number of CPU threads used by graphtools.
    verbose : bool, default False
        If True, intermediate diagnostics are printed.
    threshold : float, default 1.0
        Values smaller than ``threshold`` are set to zero after the
        sqrt→diffusion→square pipeline.  This strongly reduces the
        Poisson‑loss without hurting the log‑normalised MSE.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        The imputed count matrix (still on the original count scale,
        i.e. not log‑transformed).
    """
    # --------------------------------------------------------------------- #
    # 1.  Prepare input ---------------------------------------------------- #
    # --------------------------------------------------------------------- #
    X_work = scprep.utils.toarray(X).astype(np.float64)          # (cells, genes)

    # keep original library size – it will be used *after* diffusion
    libsize = X_work.sum(axis=1, keepdims=True)                # (cells, 1)

    # variance‑stabilising sqrt transform (no library‑size normalisation!)
    X_sqrt = np.sqrt(X_work)

    # --------------------------------------------------------------------- #
    # 2.  Build the cell graph (no prior normalisation) ------------------- #
    # --------------------------------------------------------------------- #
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

    # --------------------------------------------------------------------- #
    # 3.  Choose the matrix that will be diffused -------------------------- #
    # --------------------------------------------------------------------- #
    if solver == "approximate":
        # data_nu lives in the low‑dimensional (PCA) space; we have to map it
        # back with ``inverse_transform`` after diffusion.
        data = graph.data_nu                                    # (cells, k)
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)    # (cells, genes)

    # --------------------------------------------------------------------- #
    # 4.  Diffusion (t steps) --------------------------------------------- #
    # --------------------------------------------------------------------- #
    data_imputed = scprep.utils.toarray(data)

    if t > 0:
        diff_op = graph.diff_op                                 # (cells, cells)

        # For typical PBMC data n_cells << n_genes → diff_op is the smaller
        # dimension.  Use a dense matrix power when possible (fast for < 5000 cells).
        if diff_op.shape[1] < data_imputed.shape[1]:
            # dense operation – safe because n_cells is modest
            diff_op_dense = scprep.utils.toarray(diff_op)
            diff_op_t = np.linalg.matrix_power(diff_op_dense, t)
            data_imputed = diff_op_t.dot(data_imputed)
            if verbose:
                print("[magic_denoise] diffusion via dense matrix_power")
        else:
            # fallback to repeated sparse multiplication
            for _ in range(t):
                data_imputed = diff_op.dot(data_imputed)

    # --------------------------------------------------------------------- #
    # 5.  Inverse transform (only needed for the Nystrom approximation) ---- #
    # --------------------------------------------------------------------- #
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------------------- #
    # 6.  Undo the sqrt transform ------------------------------------------ #
    # --------------------------------------------------------------------- #
    denoised = np.square(data_imputed)

    # Numerical artefacts may produce tiny negative numbers
    np.maximum(denoised, 0, out=denoised)

    # Push very low values towards zero – improves the Poisson loss
    if threshold is not None and threshold > 0:
        denoised[denoised < threshold] = 0.0

    # --------------------------------------------------------------------- #
    # 7.  Rescale each cell back to its original library size ------------- #
    # --------------------------------------------------------------------- #
    denoised = _scale_to_library_size(denoised, libsize)

    if verbose:
        print("[magic_denoise] finished – sum:", denoised.sum())

    return denoised
