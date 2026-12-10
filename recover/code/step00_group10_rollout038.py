import numpy as np
import graphtools
import scprep
import scipy.sparse


def _clip_low_values(mat: np.ndarray, clip: float) -> np.ndarray:
    """Set values below *clip* to zero (in‑place)."""
    if clip is None:
        return mat
    mat[mat < clip] = 0.0
    return mat


def magic_denoise(
    X,
    knn=15,
    t=4,
    n_pca=50,
    solver="approximate",
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    clip=None,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw count matrix with a MAGIC‑style diffusion that respects the
    “reverse‑normalisation” order proven to give excellent Poisson scores.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, default 15
        Number of nearest neighbours for the affinity graph.
    t : int, default 4
        Diffusion time (graph operator is applied `t` times).
    n_pca : int, default 50
        Dimensionality of the PCA embedding that the graph is built on.
    solver : {{'approximate','exact'}}, default 'approximate'
        Whether to use the Nyström approximation (fast) or the full matrix.
    decay : float, default 1.0
        Decay parameter of the graph (as in `graphtools.Graph`).
    knn_max : int or None, default None
        Upper bound for the number of neighbours explored; if ``None`` it is set to ``3*knn``.
    random_state : int or None, default None
        Random seed for deterministic neighbour search.
    n_jobs : int, default 1
        Number of CPU cores used by `graphtools`.
    clip : float or None, default None
        If not ``None``, all values below ``clip`` are set to zero after the
        inverse Anscombe transform – this improves the Poisson loss.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Additional unused kwargs are accepted for API compatibility.

    Returns
    -------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised (real‑valued) count matrix.
    """
    # --------------------------------------------------------------------- #
    # 1️⃣  Pre‑processing: variance stabilisation + library‑size normalisation
    # --------------------------------------------------------------------- #
    if knn_max is None:
        knn_max = knn * 3

    # Ensure dense float64 matrix
    X_raw = scprep.utils.toarray(X, dtype=np.float64)

    # ---- Anscombe transform (2*sqrt(x+3/8)) ----
    # This is the standard variance‑stabiliser for Poisson data.
    X_ans = 2.0 * np.sqrt(X_raw + 3.0 / 8.0)

    # ---- Library‑size normalisation (rows sum to 1) ----
    # The returned ``libsize`` is the original row‑sum of the transformed matrix.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_ans, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------------- #
    # 2️⃣  Build the affinity graph on the normalised transformed data
    # --------------------------------------------------------------------- #
    if verbose:
        print("[magic_denoise] building graph (knn=%d, n_pca=%d) ..." % (knn, n_pca))

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-5,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op

    # --------------------------------------------------------------------- #
    # 3️⃣  Diffusion (t steps of the diffusion operator)
    # --------------------------------------------------------------------- #
    if solver == "approximate":
        # Nyström‑approximated data matrix (already in the normalised transformed space)
        data = graph.data_nu
    else:
        # Exact data matrix (dense or sparse)
        data = graph.data

    # Ensure *data* is a dense ``np.ndarray`` – multiplication with a sparse
    # ``diff_op`` works with both dense and sparse RHS.
    if scipy.sparse.issparse(data):
        data = data.todense()
    else:
        data = np.asarray(data)

    if verbose:
        print("[magic_denoise] diffusing (t = %d) ..." % t)

    for _ in range(t):
        # ``diff_op`` is a row‑stochastic matrix, so ``diff_op.dot`` keeps the data in the
        # same feature space while smoothing across cells.
        data = diff_op.dot(data)

    # --------------------------------------------------------------------- #
    # 4️⃣  Undo the graph’s internal transform (only needed for the Nyström case)
    # --------------------------------------------------------------------- #
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # --------------------------------------------------------------------- #
    # 5️⃣  Return from the Anscombe‑scale to raw counts
    # --------------------------------------------------------------------- #
    # Undo library‑size normalisation: multiply each row by its original library size.
    # ``matrix_vector_elementwise_multiply`` is memory‑efficient and works for both
    # dense and sparse matrices.
    data = scprep.utils.matrix_vector_elementwise_multiply(data, libsize, axis=0)

    # Inverse Anscombe transform: (y/2)² – 3/8   →  unbiased estimate of the count.
    data = np.square(data / 2.0) - 3.0 / 8.0

    # Numerical artefacts can make a few entries slightly negative → clip.
    np.maximum(data, 0.0, out=data)

    # Optional clipping of very low predictions (helps Poisson NLL).
    data = _clip_low_values(data, clip)

    # --------------------------------------------------------------------- #
    # 6️⃣  Rescale each cell to its original total count
    # --------------------------------------------------------------------- #
    # At this point the sum of each row is *not* guaranteed to be the original
    # UMI total because the diffusion changes the overall scale.  We therefore
    # renormalise each cell to the exact original library size.
    pred_sum = data.sum(axis=1)
    orig_sum = X_raw.sum(axis=1)

    # Avoid division by zero for any empty cells (should not happen for PBMC data).
    scale = np.ones_like(orig_sum, dtype=np.float64)
    nonzero = pred_sum > 0
    scale[nonzero] = orig_sum[nonzero] / pred_sum[nonzero]

    # Apply the per‑cell scaling.
    data = data * scale[:, np.newaxis]

    if verbose:
        print("[magic_denoise] finished – shape:", data.shape)

    # Ensure output is a plain ``np.ndarray`` (no sparse wrapper, no memory‑views)
    return np.asarray(data, dtype=np.float64)
