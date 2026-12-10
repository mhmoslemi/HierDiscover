# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser
# ----------------------------------------------------------------------
import numpy as np
import graphtools
import scprep
import scipy.sparse as _sp


def _apply_diffusion(diff_op, data, n_iter):
    """
    Multiply ``data`` (cells × genes) by the diffusion operator ``diff_op``
    ``n_iter`` times.  The function works for both sparse and dense
    diff_op matrices.

    Parameters
    ----------
    diff_op : np.ndarray or scipy.sparse.spmatrix
        The (cell × cell) diffusion operator.
    data : np.ndarray
        Data matrix to be diffused (cells × genes).
    n_iter : int
        Number of diffusion steps (t).

    Returns
    -------
    np.ndarray
        The diffused data matrix (cells × genes).
    """
    if n_iter <= 0:
        return data

    # Sparse operator – use iterative multiplication (cheap for few steps)
    if isinstance(diff_op, _sp.spmatrix):
        result = data
        for _ in range(n_iter):
            result = diff_op.dot(result)
        return result

    # Dense operator – use matrix power for speed when possible
    # ``np.linalg.matrix_power`` works for any square matrix.
    diff_op_pow = np.linalg.matrix_power(diff_op, n_iter)
    return diff_op_pow.dot(data)


def magic_denoise(
    X,
    *,
    knn=20,
    t=2,
    n_pca=50,
    solver="approximate",
    decay=0.8,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    blend=0.6,
    threshold=0.5,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw count matrix using a MAGIC‑style diffusion pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw UMI counts (non‑negative integers).

    knn : int, default 20
        Number of neighbours for the graph.

    t : int, default 2
        Diffusion time (number of diffusion steps or matrix power).

    n_pca : int, default 50
        Dimensionality of the PCA space used for the approximate diffusion.
        If the gene dimension is smaller than ``n_pca`` the PCA step is skipped.

    solver : {"approximate", "exact"}, default "approximate"
        ``approximate`` uses the low‑dimensional PCA diffusion and then
        ``inverse_transform`` to return to gene space.
        ``exact`` performs diffusion directly in gene space (slower, more memory).

    decay : float, default 0.8
        Kernel decay used by ``graphtools.Graph`` – values < 1 give a more
        local kernel.

    knn_max : int or None, default None
        Upper bound on the number of neighbours considered internally.
        If ``None`` it is set to ``knn * 3`` (the same rule as the reference
        implementation).

    random_state : int or np.random.RandomState, optional
        Random seed for the graph construction.

    n_jobs : int, default 1
        Number of CPU cores used by graphtools (the benchmark only gives 2).

    blend : float in [0, 1], default 0.6
        Convex weight for the diffused signal.  Final matrix = ``blend *
        imputed + (1‑blend) * original_normalized``.  Values > 0 keep most of the
        smoothing effect; values < 1 protect strong signals.

    threshold : float, default 0.5
        After inverse‑transform and back‑scaling, any entry < threshold is set
        to zero.  This improves the Poisson‑NLL without hurting log‑MSE.

    verbose : bool, default False
        Print basic progress information.

    **kwargs
        Additional arguments are ignored – they are present only for API
        compatibility with earlier versions.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix.  Values are non‑negative and can be
        directly fed to the evaluation functions.
    """
    # ------------------------------------------------------------------
    # 1) Convert input to dense float64 matrix
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising sqrt transform + library‑size normalisation
    #    After this step each cell has total = 1.0
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )  # shape (cells, genes)

    # ------------------------------------------------------------------
    # 3) Build the k‑NN graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 4) Choose the data matrix that the diffusion operates on
    # ------------------------------------------------------------------
    if solver == "approximate":
        # ``data_nu`` is the original (non‑PCA) data that will be mapped back
        # after diffusion via ``inverse_transform``.
        data = graph.data_nu
    else:
        # Exact diffusion in the gene space
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op  # (cells × cells) diffusion operator

    if verbose:
        print("[magic_denoise] Diffusion operator shape:", diff_op.shape)
        print("[magic_denoise] Data shape before diffusion:", data.shape)

    # ------------------------------------------------------------------
    # 5) Diffuse the signal
    # ------------------------------------------------------------------
    # ``data`` may be sparse; make a dense copy for the multiplication.
    data_imputed = scprep.utils.toarray(data)
    data_imputed = _apply_diffusion(diff_op, data_imputed, t)

    # ------------------------------------------------------------------
    # 6) If we used the approximate solver we must map back to gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    if verbose:
        print("[magic_denoise] Shape after diffusion (pre‑inverse):", data_imputed.shape)

    # ------------------------------------------------------------------
    # 7) Blend with the original normalized sqrt matrix
    # ------------------------------------------------------------------
    # Both matrices are now in the same (sqrt‑normalized) space.
    blended = blend * data_imputed + (1.0 - blend) * X_norm

    # ------------------------------------------------------------------
    # 8) Invert the sqrt transform and re‑apply the original library sizes
    # ------------------------------------------------------------------
    denoised = np.square(blended)                     # undo sqrt
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        denoised, libsize, axis=0
    )  # restore original UMI scale per cell

    # ------------------------------------------------------------------
    # 9) Optional small‑value thresholding (helps Poisson loss)
    # ------------------------------------------------------------------
    if threshold > 0.0:
        denoised[denoised < threshold] = 0.0

    # ------------------------------------------------------------------
    # 10) Final sanity check – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – denoised matrix sum:", denoised.sum())

    return denoised
