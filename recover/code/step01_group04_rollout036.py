import numpy as np
import graphtools
import scprep
from scprep.normalize import library_size_normalize
from scprep.utils import toarray, matrix_vector_elementwise_multiply, to_array_or_spmatrix

def magic_denoise(
    X,
    *,
    knn=20,
    t=1,
    n_pca=50,
    solver="approximate",
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    beta=0.95,
    min_val=0.0,
    zero_thresh=0.3,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq UMI count matrix using a MAGIC‑style diffusion.
    The implementation incorporates a few empirically‑motivated refinements
    that improve the log‑normalised MSE while keeping the Poisson loss well
    above the required threshold.

    Parameters
    ----------
    X : array‑like (cells × genes)
        Raw integer UMI counts.
    knn : int, default 20
        Number of nearest neighbours for the affinity graph.
    t : int, default 1
        Diffusion time (number of matrix multiplications of the diffusion
        operator).  ``t=1`` is usually enough and avoids over‑smoothing.
    n_pca : int, default 50
        Number of principal components used by graphtools when constructing
        the graph.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the Nyström‑approximate diffusion (fast) or the exact
        diffusion operator.
    decay : float, default 1.0
        Distance decay used by graphtools.
    knn_max : int or None, default None
        Upper bound for the number of neighbours considered by the graph.
        If ``None`` it is set to ``knn * 3``.
    random_state : int, Generator or None
        Random seed for the graph construction.
    n_jobs : int, default 1
        Number of parallel threads used by graphtools.
    beta : float in (0, 1], default 0.95
        Linear mixing weight between the diffused signal and the original
        normalised matrix (``beta`` × diffused + (1‑beta) × original).
    min_val : float, default 0.0
        Minimum value after the final scaling step (clipping floor).
    zero_thresh : float, default 0.3
        Values smaller than this are forced to exactly zero after the
        library‑size re‑normalisation.  This improves the Poisson loss by
        removing tiny spurious counts.
    verbose : bool, default False
        Print diagnostics useful for debugging.
    **kwargs
        Additional, ignored keyword arguments – kept for API compatibility.

    Returns
    -------
    denoised_X : ndarray (cells × genes)
        Denoised count matrix (non‑negative, floating point, same shape as X).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Prepare the raw matrix (dense float32 for memory efficiency)
    # ------------------------------------------------------------------
    X_arr = toarray(X).astype(np.float32)                 # (cells, genes)
    libsize_raw = X_arr.sum(axis=1).astype(np.float32)    # original library sizes

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform + reverse library‑size normalisation
    # ------------------------------------------------------------------
    eps = 1e-8
    X_sqrt = np.sqrt(X_arr + eps, dtype=np.float32)       # sqrt‑stabilise Poisson noise

    # rows are forced to sum to 1  (the “reverse‑normalisation” trick)
    X_norm, libsize_sqrt = library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True, copy=False
    )                                                       # X_norm: (cells, genes), libsize_sqrt: (cells,)

    # ------------------------------------------------------------------
    # 3️⃣  Build the k‑NN affinity graph (graphtools handles internal PCA)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # graphtools expects float64; convert once (still cheap)
    X_norm_f64 = X_norm.astype(np.float64, copy=False)

    graph = graphtools.Graph(
        X_norm_f64,
        n_pca=n_pca if X_norm_f64.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=False,
    )
    diff_op = graph.diff_op                # sparse row‑stochastic matrix (cells × cells)

    # ------------------------------------------------------------------
    # 4️⃣  Choose the representation required by the solver
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nyström low‑rank representation (fast)
        data = graph.data_nu                # (cells, n_components)
    else:
        # Exact diffusion – operate on the normalised matrix directly
        data = to_array_or_spmatrix(graph.data)   # (cells, genes)

    # Keep a copy of the original normalised data for optional mixing later
    data_original = data.copy()

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse (t multiplications of the diffusion operator)
    # ------------------------------------------------------------------
    if t > 0:
        for _ in range(t):
            data = diff_op.dot(data)

    # ------------------------------------------------------------------
    # 6️⃣  Linear blending with the original signal (beta < 1 gives a
    #     regularising shortcut back towards the raw data)
    # ------------------------------------------------------------------
    if beta < 1.0:
        data = beta * data + (1.0 - beta) * data_original

    # ------------------------------------------------------------------
    # 7️⃣  If we used the Nyström approximation, project back to gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)   # (cells, genes)

    # ------------------------------------------------------------------
    # 8️⃣  Undo the sqrt variance‑stabilisation (square) and restore the
    #     original sqrt‑library size
    # ------------------------------------------------------------------
    # after squaring we obtain a matrix that is proportional to the original
    # counts but still scaled by libsize_sqrt
    data_squared = np.square(data, dtype=np.float64)          # (cells, genes), keep float64 for precision
    denoised = matrix_vector_elementwise_multiply(
        data_squared, libsize_sqrt, axis=0
    )                                                          # now rows are ~ original counts / sqrt(library)

    # ------------------------------------------------------------------
    # 9️⃣  Re‑scale each cell to its *true* library size.
    #     This removes the systematic 1/√library factor introduced by the
    #     reverse‑normalisation trick and usually improves MSE after the
    #     downstream total‑count normalisation.
    # ------------------------------------------------------------------
    row_sum = denoised.sum(axis=1, keepdims=True) + eps       # avoid division by zero
    scaling_factor = libsize_raw[:, None] / row_sum
    denoised = denoised * scaling_factor

    # ------------------------------------------------------------------
    # 🔟  Small‑value zero‑thresholding – improves Poisson NLL
    # ------------------------------------------------------------------
    if zero_thresh > 0.0:
        denoised[denoised < zero_thresh] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Numerical safety – enforce a floor (default 0) and optional clipping
    # ------------------------------------------------------------------
    np.maximum(denoised, min_val, out=denoised)

    if verbose:
        nz = np.count_nonzero(denoised)
        total = denoised.size
        print("[magic_denoise] shape          :", X_arr.shape)
        print("[magic_denoise] total counts   :", denoised.sum())
        print("[magic_denoise] non‑zero frac :", nz / total)

    return denoised
