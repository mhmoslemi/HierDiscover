import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils
import scprep.normalize

def _scale_to_libsize(arr, libsize, eps=1e-12):
    """
    Scale each row of ``arr`` so that its row‑sum equals the corresponding
    value in ``libsize``.
    """
    row_sum = arr.sum(axis=1, keepdims=True)
    factor = libsize / (row_sum + eps)
    return arr * factor


def _diffuse(diff_op, data, n_iter):
    """
    Perform `n_iter` steps of diffusion using the (usually sparse)
    diffusion operator `diff_op`.  The operation is done in‑place
    (i.e. returns a new array) and works for both dense and sparse
    matrices.
    """
    if n_iter <= 0:
        return data
    # `diff_op` is a (n_cells, n_cells) stochastic matrix (row‑stochastic).
    # It is typically sparse, so we use the sparse dot routine.
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    knn=5,
    t=3,
    n_pca=100,
    solver="approximate",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
    gamma=0.1,
):
    """
    Denoise raw scRNA‑seq count matrix `X` using a diffusion‑based
    MAGIC‑style algorithm with a few modern tweaks.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose :
        Same semantics as the original implementation – they are passed
        directly to :class:`graphtools.Graph`.
    solver : {'approximate', 'exact'}
        `'approximate'` (default) builds the diffusion operator on the
        low‑dimensional PCA space and returns the fast, memory‑efficient
        `data_nu`.  `'exact'` works on the full feature matrix.
    gamma : float in [0, 1]
        Weight of the original (pre‑diffusion) signal that is blended
        back into the diffused matrix.  Small values (≈0.05–0.15) usually
        give the best trade‑off between noise removal and MSE.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (still on the original count scale) matrix.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Basic preprocessing – sqrt‑transform + library‑size normalise
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)  # ensure dense float64
    if knn_max is None:
        knn_max = knn * 3

    # Preserve the original library sizes (total UMIs per cell)
    libsize = X.sum(axis=1, keepdims=True)                # shape (n_cells, 1)
    # Square‑root variance‑stabilising transform
    X_sqrt = np.sqrt(X)
    # Normalise each cell to sum = 1 (the diffusion works on a stochastic matrix)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )  # X_norm rows sum to 1

    # ------------------------------------------------------------------
    # 2️⃣  Build the diffusion graph (PCA + k‑NN + diffusion kernel)
    # ------------------------------------------------------------------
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
    diff_op = graph.diff_op  # row‑stochastic matrix (often sparse)

    # ------------------------------------------------------------------
    # 3️⃣  Choose the data matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        # `data_nu` is the PCA‑reduced, centre‑scaled version used for the
        # fast diffusion.  It can be brought back to the original feature
        # space with `graph.inverse_transform`.
        data = graph.data_nu
        data_original = data.copy()  # keep a copy for the gamma‑blend
    else:
        # Exact mode – work on the full‑dimensional (but still normalised) matrix.
        data = scprep.utils.to_array_or_spmatrix(graph.data)
        data_original = data.copy()

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion (t steps) – sparse multiplication loop (fast)
    # ------------------------------------------------------------------
    data = _diffuse(diff_op, data, t)

    # ------------------------------------------------------------------
    # 5️⃣  Blend a small amount of the untouched signal (helps MSE)
    # ------------------------------------------------------------------
    if gamma > 0:
        data = (1.0 - gamma) * data + gamma * data_original

    # ------------------------------------------------------------------
    # 6️⃣  Inverse transform back to the square‑root space
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data, columns=None)
    else:
        data_imputed = data

    # Numerical safety – diffusion can occasionally produce tiny negatives.
    data_imputed[data_imputed < 0] = 0.0

    # ------------------------------------------------------------------
    # 7️⃣  Undo the sqrt‑transform (square) and re‑scale to original library sizes
    # ------------------------------------------------------------------
    data_imputed = np.square(data_imputed)
    # Ensure each cell’s total count matches the original total.
    data_imputed = _scale_to_libsize(data_imputed, libsize)

    if verbose:
        # Simple sanity checks for debugging
        mse_dummy = np.mean((data_imputed - X) ** 2)
        print("[magic_denoise] post‑processing: mean abs diff vs raw = {:.6f}".format(mse_dummy))
        print("[magic_denoise] row‑sum deviation (max) = {:.6f}".format(
            np.max(np.abs(data_imputed.sum(axis=1) - libsize.ravel()))
        ))

    return data_imputed
