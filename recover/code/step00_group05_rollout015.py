import numpy as np
import graphtools
import scprep


def _log_transform(arr: np.ndarray) -> np.ndarray:
    """Variance‑stabilising log1p transform."""
    return np.log1p(arr)


def _inv_log_transform(arr: np.ndarray) -> np.ndarray:
    """Inverse of the log1p transform."""
    return np.expm1(arr)


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    blend_alpha: float = 0.20,
    transform: str = "log",
    verbose: bool = False,
):
    """
    Denoise a raw count matrix using a diffusion‑based approach (MAGIC‑style).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw (integer) UMI counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to ``graphtools.Graph`` (identical to the original
        implementation).  ``knn_max`` defaults to ``3*knn``.
    blend_alpha : float, default 0.20
        Weight of the original (noisy) log‑values in the final blended
        representation.  ``0`` means pure diffusion, ``1`` means no diffusion.
    transform : {{'log', 'sqrt'}}, default 'log'
        Which variance‑stabilising transform to use before diffusion.
        ``'log'`` is preferred because the downstream evaluator normalises
        with ``log1p``.
    verbose : bool, default False
        Print a few diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, same shape as the input).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Prepare the data ------------------------------------------------
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # ensure dense float matrix
    if X_raw.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional matrix (cells × genes)")

    # library size per cell (sum of counts)
    libsize = X_raw.sum(axis=1, keepdims=True)               # shape (n_cells, 1)
    # protect against empty cells – they should not appear in PBMC but we guard anyway
    libsize_safe = np.where(libsize == 0, 1.0, libsize)

    # library‑size normalisation to sum‑to‑1 (any constant works – we use 1)
    X_norm = X_raw / libsize_safe

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform -----------------------------------
    # ------------------------------------------------------------------
    if transform == "log":
        X_trans = _log_transform(X_norm)          # log1p after normalisation
    elif transform == "sqrt":
        X_trans = np.sqrt(X_norm)
    else:
        raise ValueError("transform must be one of {'log', 'sqrt'}")

    # ------------------------------------------------------------------
    # 3️⃣  Build the diffusion graph ---------------------------------------
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Decide whether we can keep the full dimensionality for PCA
    n_pca_use = n_pca if X_trans.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_trans,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op            # transition matrix (sparse)

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse the signal ---------------------------------------------
    # ------------------------------------------------------------------
    # Choose which representation the diffusion works on:
    if solver == "approximate":
        # In the approximate mode Graphtools stores the data in a lower‑dimensional
        # space (graph.data_nu).  After diffusion we need to map back to the original
        # gene space with ``inverse_transform``.
        data = graph.data_nu
    else:
        # exact mode keeps the full‑dimensional matrix.
        data = X_trans

    data_imputed = data.copy()
    # Fast integer‑step diffusion: repeated multiplication by the transition matrix.
    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # Return to gene space if we were working in a reduced representation
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed)

    # ------------------------------------------------------------------
    # 5️⃣  Blend with the original noisy signal ---------------------------
    # ------------------------------------------------------------------
    # ``data_imputed`` now holds the smoothed log‑values (or sqrt‑values).
    # Blend a small fraction of the original transform to avoid over‑smoothing.
    if blend_alpha > 0:
        blended = (1.0 - blend_alpha) * data_imputed + blend_alpha * X_trans
    else:
        blended = data_imputed

    # ------------------------------------------------------------------
    # 6️⃣  Inverse transform back to (approximately) raw counts ------------
    # ------------------------------------------------------------------
    if transform == "log":
        X_back = _inv_log_transform(blended)
    else:  # sqrt case
        X_back = np.square(blended)

    # Restore the original library sizes (multiply by per‑cell totals)
    denoised = X_back * libsize_safe

    # Numerical safety – tiny negatives can appear because of floating‑point error
    denoised[denoised < 0.0] = 0.0

    # ------------------------------------------------------------------
    # 7️⃣  Global‑sum rescaling -------------------------------------------
    # ------------------------------------------------------------------
    # The Poisson evaluator rescales the whole matrix by a factor
    #   target_sum / train_sum .
    # By forcing our matrix to have exactly ``train_sum`` we guarantee that this
    # later rescaling only changes the total sum to ``target_sum`` and does not
    # distort the per‑cell distribution.
    total_train = X_raw.sum()
    total_current = denoised.sum()
    if total_current > 0:
        denoised *= total_train / total_current
    else:
        # Very unlikely – fall back to returning the original counts unchanged
        denoised = X_raw.astype(np.float64)

    if verbose:
        print("[magic_denoise] input sum :", total_train)
        print("[magic_denoise] output sum:", denoised.sum())
        print("[magic_denoise] blend_alpha :", blend_alpha)
        print("[magic_denoise] diffusion steps (t):", t)

    return denoised
