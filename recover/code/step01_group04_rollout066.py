# --------------------------------------------------------------
# Imports – only the libraries that are allowed in the competition
# --------------------------------------------------------------
import numpy as np
import graphtools
import scprep
from scprep.utils import (
    toarray,
    matrix_vector_elementwise_multiply,
)

# ----------------------------------------------------------------------
# Helper functions – all defined on the top level (no closures / lambdas)
# ----------------------------------------------------------------------


def _sqrt_normalize(X: np.ndarray, offset: float = 1e-8):
    """
    Square‑root variance–stabilising transform followed by a **reverse**
    library‑size normalisation (row‑sums → 1).

    Returns
    -------
    X_norm        – normalised matrix (rows sum to 1)
    libsize_raw   – original row‑sums of the sqrt‑transformed data
    libsize_safe – same as ``libsize_raw`` but zeros are replaced by 1
                    (to avoid division by zero)
    """
    X_sqrt = np.sqrt(X + offset)
    libsize_raw = X_sqrt.sum(axis=1)               # (n_cells,)
    libsize_safe = libsize_raw.copy()
    libsize_safe[libsize_safe == 0] = 1.0          # safe divisor
    X_norm = X_sqrt / libsize_safe[:, None]       # rows now sum to 1
    return X_norm, libsize_raw, libsize_safe


def _make_graph(
    X_norm,
    knn,
    n_pca,
    knn_max,
    decay,
    random_state,
    n_jobs,
):
    """
    Build a graphtools diffusion graph on the (row‑normalised) data.
    """
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph, graph.diff_op


def _diffuse(data, diff_op, n_iter):
    """
    Repeated multiplication by the diffusion operator.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _inverse_transform_if_needed(graph, data, solver):
    """
    For the Nyström‑approximate solver the low‑rank result must be
    projected back to the full gene space.
    """
    if solver == "approximate":
        return graph.inverse_transform(data, columns=None)
    return data


def _undo_sqrt(data_sqrt, libsize_sqrt_raw):
    """
    Inverse of the sqrt‑VST: square the values and re‑apply the original
    (sqrt) library size.
    """
    sq = np.square(data_sqrt)
    denoised = matrix_vector_elementwise_multiply(
        sq, libsize_sqrt_raw, axis=0
    )
    return denoised


def _log_pipeline(X_raw, libsize_raw, diff_op, n_iter):
    """
    A second auxiliary pipeline that works on log1p‑normalised counts.
    It uses the *same* diffusion operator (built on the sqrt‑matrix) but
    starts from a different data representation.  The result is blended
    with the primary sqrt‑pipeline to improve the MSE while keeping the
    Poisson score high.
    """
    # ------------------------------------------------------------------
    # 1) Row‑normalise the raw counts (rows → total 1)
    # ------------------------------------------------------------------
    libsize_safe = libsize_raw.copy()
    libsize_safe[libsize_safe == 0] = 1.0
    X_norm = X_raw / libsize_safe[:, None]          # (cells × genes)

    # ------------------------------------------------------------------
    # 2) log1p transform
    # ------------------------------------------------------------------
    X_log = np.log1p(X_norm)

    # ------------------------------------------------------------------
    # 3) Diffuse
    # ------------------------------------------------------------------
    X_log = _diffuse(X_log, diff_op, n_iter)

    # ------------------------------------------------------------------
    # 4) Inverse transform (expm1) and restore the original library size
    # ------------------------------------------------------------------
    X_exp = np.expm1(X_log)                         # back to normalised counts
    denoised = matrix_vector_elementwise_multiply(
        X_exp, libsize_raw, axis=0
    )
    # numerical safety
    np.maximum(denoised, 0, out=denoised)
    return denoised


# ----------------------------------------------------------------------
# Main entry point – the function required by the judge
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 1,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    beta: float = 0.85,
    min_val: float = 0.0,
    sqrt_offset: float = 1e-8,
    log_weight: float = 0.15,
    clip_threshold: float = 0.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a hybrid MAGIC‑style
    diffusion.  The primary pipeline (square‑root transform + reverse
    normalisation) is known to give an excellent Poisson score.  An
    auxiliary log‑pipeline is run on the same diffusion operator and
    blended in order to lower the MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (identical to the
        reference MAGIC implementation).
    beta : float ∈ (0, 1]
        Weight for the diffused signal when mixed back with the original
        normalised matrix (higher → stronger smoothing).
    min_val : float, default 0.0
        Minimal value after the final scaling step (clipping floor).
    sqrt_offset : float, default 1e‑8
        Small constant added before the square‑root transform (avoids
        √0 artefacts).
    log_weight : float ∈ [0, 1], default 0.15
        Proportion of the auxiliary log‑pipeline in the final blend.
        ``0`` disables the extra pipeline.
    clip_threshold : float, default 0.0
        After blending, values below this threshold are forced to zero.
    verbose : bool, default False
        If True, prints a few diagnostics useful for debugging.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (non‑negative, floating point).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert input to a dense NumPy array (the algorithm works in‑memory)
    # ------------------------------------------------------------------
    X_arr = toarray(X).astype(np.float64)          # (cells × genes)

    # ------------------------------------------------------------------
    # 1️⃣  Raw library sizes – kept for the log‑pipeline and final scaling
    # ------------------------------------------------------------------
    libsize_raw = X_arr.sum(axis=1)                 # (n_cells,)

    # ------------------------------------------------------------------
    # 2️⃣  √‑pipeline – variance stabilising transform + reverse normalisation
    # ------------------------------------------------------------------
    X_norm_sqrt, libsize_sqrt_raw, _ = _sqrt_normalize(
        X_arr, offset=sqrt_offset
    )

    # ------------------------------------------------------------------
    # 3️⃣  Build diffusion graph on the √‑normalised matrix
    # ------------------------------------------------------------------
    graph, diff_op = _make_graph(
        X_norm_sqrt,
        knn=knn,
        n_pca=n_pca,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # ------------------------------------------------------------------
    # 4️⃣  Choose the representation that matches ``solver``
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_sqrt = graph.data_nu                     # low‑rank representation
    else:
        data_sqrt = X_norm_sqrt                       # exact diffusion on full data

    data_sqrt_original = data_sqrt.copy()            # keep original for blending

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the √‑pipeline data
    # ------------------------------------------------------------------
    data_sqrt = _diffuse(data_sqrt, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Linear blend with the original (controlled by ``beta``)
    # ------------------------------------------------------------------
    if beta < 1.0:
        data_sqrt = beta * data_sqrt + (1.0 - beta) * data_sqrt_original

    # ------------------------------------------------------------------
    # 7️⃣  Project back to full gene space if the Nyström approximation was used
    # ------------------------------------------------------------------
    data_sqrt = _inverse_transform_if_needed(graph, data_sqrt, solver)

    # ------------------------------------------------------------------
    # 8️⃣  Undo the √‑VST (square & re‑apply the original sqrt library size)
    # ------------------------------------------------------------------
    denoised_sqrt = _undo_sqrt(data_sqrt, libsize_sqrt_raw)

    # ------------------------------------------------------------------
    # 9️⃣  OPTIONAL auxiliary LOG‑pipeline (helps the MSE)
    # ------------------------------------------------------------------
    if log_weight > 0.0:
        denoised_log = _log_pipeline(
            X_arr,
            libsize_raw,
            diff_op,
            t,
        )
        # Blend the two estimates
        denoised = (1.0 - log_weight) * denoised_sqrt + log_weight * denoised_log
    else:
        denoised = denoised_sqrt

    # ------------------------------------------------------------------
    # 🔟  Final safety checks – enforce non‑negativity and optional clipping
    # ------------------------------------------------------------------
    if min_val > 0.0:
        np.maximum(denoised, min_val, out=denoised)
    else:
        np.maximum(denoised, 0.0, out=denoised)

    if clip_threshold > 0.0:
        denoised[denoised < clip_threshold] = 0.0

    if verbose:
        nz = np.count_nonzero(denoised)
        total = denoised.sum()
        print("[magic_denoise] shape :", X_arr.shape)
        print(
            "[magic_denoise] non‑zero fraction :",
            f"{nz / denoised.size:.4f}",
        )
        print("[magic_denoise] total sum :", total)

    return denoised
