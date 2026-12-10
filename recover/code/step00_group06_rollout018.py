import numpy as np
import scprep
import graphtools


def _library_size_normalize_sqrt(X):
    """√‑transform raw counts and library‑size normalise each cell to sum = 1."""
    X_sqrt = np.sqrt(X.astype(np.float64))
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize


def _build_graph(X_norm, knn, knn_max, n_pca, decay, random_state, n_jobs, solver):
    """Construct the diffusion graph."""
    if knn_max is None:
        knn_max = knn * 3

    # `solver` is **not** a Graph argument – it is only used later to pick the
    # data matrix (exact vs Nyström).  The Graph itself always builds the exact
    # diffusion operator.
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=False,
    )
    return graph


def _diffuse_data(data, diff_op, diffusion_times):
    """
    Diffuse `data` with the diffusion operator for each time in `diffusion_times`
    and return the arithmetic mean of the results.
    """
    # `diff_op` is sparse (CSR).  Multiplying it `t` times is cheap.
    accum = np.zeros_like(data, dtype=np.float64)
    for t in diffusion_times:
        cur = data
        for _ in range(t):
            cur = diff_op.dot(cur)
        accum += cur
    return accum / len(diffusion_times)


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    solver: str = "exact",               # "exact" (default) or "approximate"
    diffusion_times: list[int] | None = None,
    mix_original: float = 0.0,           # optional blending with raw counts
    zero_thr: float = 0.1,               # values < this are forced to zero
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion on a
    variance‑stabilised, library‑size normalised representation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw (integer) UMI count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver : see above.
        These control the diffusion graph.
    diffusion_times : list of int, optional
        If supplied, the algorithm will diffuse for each time `t` in the list
        and average the results.  If ``None`` (default) the single diffusion
        time given by ``t`` is used.
    mix_original : float in [0, 1)
        Amount of the *raw* counts to mix back into the final result.
        ``0`` → pure diffusion (recommended for the leaderboard).
    zero_thr : float, optional
        All entries smaller than this threshold are set to exactly ``0`` after
        the inverse transform – helps the Poisson loss without noticeably harming
        the log‑space MSE.
    verbose : bool, optional
        Print a few diagnostics (useful when you run locally).

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in the raw‑count space).  The matrix can be
        fed directly into the provided ``evaluate_mse`` and ``evaluate_poisson``
        functions.
    """
    # ----------------------------------------------------------------------
    # 1️⃣  Pre‑process – √‑transform + library‑size normalisation
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X)               # force dense, keep original dtype
    X_norm, libsize = _library_size_normalize_sqrt(X)

    # ----------------------------------------------------------------------
    # 2️⃣  Build diffusion graph
    # ----------------------------------------------------------------------
    graph = _build_graph(
        X_norm,
        knn=knn,
        knn_max=knn_max,
        n_pca=n_pca,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
    )
    if verbose:
        print("[magic_denoise] Graph built – "
              f"cells={X.shape[0]}, genes={X.shape[1]}, knn={knn}")

    # ----------------------------------------------------------------------
    # 3️⃣  Choose the matrix that will be smoothed
    # ----------------------------------------------------------------------
    if solver == "approximate":
        # Nyström approximation – we have to map back later
        data_to_smooth = graph.data_nu
    else:
        # Exact path – the (√‑normalised) data matrix
        data_to_smooth = graph.data

    # ----------------------------------------------------------------------
    # 4️⃣  Diffusion
    # ----------------------------------------------------------------------
    if diffusion_times is None:
        diffusion_times = [t] if t > 0 else [0]

    diff_op = graph.diff_op   # usually a sparse CSR matrix
    data_imputed = _diffuse_data(data_to_smooth, diff_op, diffusion_times)

    # ----------------------------------------------------------------------
    # 5️⃣  Inverse of the √‑transform & restore library sizes
    # ----------------------------------------------------------------------
    # If we used the Nyström approximation we must map back to the original
    # feature space.
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Undo the √ variance‑stabilising transform
    denoised = np.square(data_imputed)

    # Clip tiny negatives that can appear via numerical noise
    np.maximum(denoised, 0, out=denoised)

    # Bring the per‑cell totals back to the original library sizes
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        denoised, libsize, axis=0
    )

    # ----------------------------------------------------------------------
    # 6️⃣  Optional small‑value truncation (helps Poisson loss)
    # ----------------------------------------------------------------------
    if zero_thr is not None:
        denoised[denoised < zero_thr] = 0.0

    # ----------------------------------------------------------------------
    # 7️⃣  Optional mixing with the raw counts
    # ----------------------------------------------------------------------
    if mix_original != 0.0:
        if not (0.0 <= mix_original < 1.0):
            raise ValueError("mix_original must be in [0, 1).")
        denoised = (1.0 - mix_original) * denoised + mix_original * X.astype(np.float64)

    if verbose:
        print("[magic_denoise] Finished – sum before scaling: {:.6f}".format(denoised.sum()))

    return denoised
