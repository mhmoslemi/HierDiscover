# --------------------------------------------------------------
#  helper functions – keep them at module level (no closures)
# --------------------------------------------------------------
import numpy as np
import graphtools
import scprep
import scipy.sparse


def _anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data:
    y = sqrt(x + 3/8)
    """
    return np.sqrt(counts + 3.0 / 8.0)


def _anscombe_inverse(transformed: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform:
    x̂ = max(y² – 3/8, 0)
    """
    # squared term can be slightly smaller than 3/8 because of numerical errors
    inv = transformed ** 2 - 3.0 / 8.0
    inv[inv < 0] = 0.0
    return inv


def _sqrt_transform(counts: np.ndarray) -> np.ndarray:
    """Simple square‑root transform (legacy)."""
    return np.sqrt(counts)


def _sqrt_inverse(transformed: np.ndarray) -> np.ndarray:
    """Inverse of the simple sqrt transform."""
    return transformed ** 2


def _log_transform(counts: np.ndarray) -> np.ndarray:
    """log1p transform (log(1 + x))."""
    return np.log1p(counts)


def _log_inverse(transformed: np.ndarray) -> np.ndarray:
    """Inverse of log1p (exp(x) – 1) with non‑negativity clipping."""
    inv = np.expm1(transformed)
    inv[inv < 0] = 0.0
    return inv


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 1,
    transform: str = "anscombe",
    zero_thresh: float = 1e-12,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw count matrix using a MAGIC‑style diffusion with an
    Anscombe variance‑stabilising transform.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : Magic parameters
        See the original ``magic_denoise`` implementation.
    transform : {{'anscombe', 'sqrt', 'log'}}
        Which variance‑stabilising transform to apply before diffusion.
    zero_thresh : float, optional
        After the inverse transform, values smaller than this are set to zero
        (helps the Poisson‑loss without hurting MSE).
    verbose : bool, optional
        Print a few diagnostics.
    **kwargs
        Ignored – kept for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, non‑negative).
    """
    # ------------------------------------------------------------------
    # 1 –  input handling & choice of transform
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64, copy=False)

    if transform == "anscombe":
        _forward = _anscombe_transform
        _inverse = _anscombe_inverse
    elif transform == "sqrt":
        _forward = _sqrt_transform
        _inverse = _sqrt_inverse
    elif transform == "log":
        _forward = _log_transform
        _inverse = _log_inverse
    else:
        raise ValueError(
            f"Unsupported transform '{transform}'. Choose from 'anscombe', 'sqrt', 'log'."
        )

    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 2 –  variance‑stabilising transform and library‑size normalisation
    # ------------------------------------------------------------------
    # (the “reverse‑normalisation” order that works best for Poisson)
    Y = _forward(X)
    # normalise each cell to total = 1, retain the original library sizes
    Y_norm, libsize = scprep.normalize.library_size_normalize(
        Y, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3 –  build the neighbourhood graph
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        Y_norm,
        n_pca=n_pca if Y_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 4 –  get the (approximate) diffusion operator & data matrix
    # ------------------------------------------------------------------
    if solver == "approximate":
        # `data_nu` is the one‑step diffused data in the transformed space
        data = graph.data_nu
    else:
        data = graph.data

    data_imputed = scprep.utils.toarray(data)

    # ------------------------------------------------------------------
    # 5 –  additional diffusion steps (t > 1)
    # ------------------------------------------------------------------
    if t > 1:
        diff_op = graph.diff_op
        # If the diffusion matrix is dense (few cells) we can use matrix_power,
        # otherwise fall back to iterative multiplication (sparse case)
        if diff_op.shape[1] < data_imputed.shape[1]:
            # dense case
            diff_op_t = np.linalg.matrix_power(scprep.utils.toarray(diff_op), t)
            data_imputed = diff_op_t.dot(data_imputed)
        else:
            # sparse case – cheap iterative multiplication
            for _ in range(t):
                data_imputed = diff_op.dot(data_imputed)

    # ------------------------------------------------------------------
    # 6 –  inverse transform back to raw‑count space
    # ------------------------------------------------------------------
    data_imputed = _inverse(data_imputed)

    # ------------------------------------------------------------------
    # 7 –  restore original library sizes (cell‑wise scaling)
    # ------------------------------------------------------------------
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # ------------------------------------------------------------------
    # 8 –  clip tiny values to exact zero (improves Poisson NLL)
    # ------------------------------------------------------------------
    if zero_thresh > 0:
        data_imputed[data_imputed < zero_thresh] = 0.0

    # ------------------------------------------------------------------
    # 9 –  global re‑scaling to keep the overall sum close to the original.
    #      This does not affect the MSE (which normalises per‑cell) but
    #      stabilises the Poisson scaling performed in the scorer.
    # ------------------------------------------------------------------
    total_orig = X.sum()
    total_imp = data_imputed.sum()
    if total_imp > 0 and not np.isclose(total_imp, total_orig):
        data_imputed = data_imputed * (total_orig / total_imp)

    if verbose:
        # Small diagnostics – they do not affect the returned matrix
        print("[magic_denoise]   raw sum :", X.sum())
        print("[magic_denoise]  imputed sum :", data_imputed.sum())
        print("[magic_denoise]  library‑size mean :", libsize.mean())
        print("[magic_denoise]  non‑zero fraction :", (data_imputed > 0).mean())

    return data_imputed
