# ----------------------------------------------------------------------
#  Imports (all allowed by the competition rules)
# ----------------------------------------------------------------------
import numpy as np
import graphtools
import scprep
from scprep.normalize import library_size_normalize

# ----------------------------------------------------------------------
#  Helper functions (kept at module level – no closures)
# ----------------------------------------------------------------------
def _sqrt_transform(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Variance stabilising square‑root transform."""
    return np.sqrt(X + eps)


def _row_normalise_sqrt(X_sqrt: np.ndarray):
    """Row‑wise library‑size normalisation on the sqrt‑transformed data.
    Returns the normalised matrix and the per‑cell library sizes that were
    removed (the sum of the sqrt‑counts)."""
    return library_size_normalize(X_sqrt, rescale=1.0, return_library_size=True)


def _build_graph(
    X_norm,
    knn: int,
    n_pca: int,
    decay: float,
    knn_max: int,
    random_state,
    n_jobs: int,
):
    """Construct a Graphtools diffusion graph."""
    if knn_max is None:
        knn_max = knn * 3
    return graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )


def _diffuse(data, diff_op, t: int):
    """Repeated multiplication by the diffusion operator."""
    for _ in range(t):
        data = diff_op.dot(data)
    return data


def _inverse_transform_if_needed(graph, data, solver: str):
    """For the Nyström‑approximate solver map back to gene space."""
    if solver == "approximate":
        # `inverse_transform` returns a dense (cells × genes) array
        data = graph.inverse_transform(data, columns=None)
    return data


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 25,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    beta: float = 1.0,
    min_val: float = 0.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq UMI count matrix using a MAGIC‑style diffusion.
    The implementation follows the *reverse‑normalisation* order that gives
    the best Poisson score, but uses a more aggressive set of hyper‑parameters
    (larger neighbourhood, longer diffusion) to lower the log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, default 25
        Number of nearest neighbours for the diffusion graph.
    t : int, default 3
        Diffusion time – number of successive multiplications with the
        diffusion operator.
    n_pca : int, default 50
        Number of principal components retained by Graphtools.
    solver : {"approximate", "exact"}, default "approximate"
        Use the Nyström low‑rank approximation (fast) or the exact diffusion.
    decay : float, default 1.0
        Distance‑decay exponent for the affinity kernel.
    knn_max : int or None, default None
        Upper bound for neighbour candidates; if ``None`` set to ``3*knn``.
    random_state : int, Generator or None
        Seed for the stochastic parts of the graph construction.
    n_jobs : int, default 2
        Number of threads used by Graphtools.
    beta : float in (0, 1], default 1.0
        Linear mixing weight between the diffused signal and the original
        normalised matrix.  ``beta=1`` means *no* mixing (maximal smoothing).
    min_val : float, default 0.0
        Floor for the final matrix – values below are clipped.
    verbose : bool, default False
        Print a few diagnostics.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.  It is non‑negative and has
        the same shape as the input.

    Notes
    -----
    * The square‑root transform is a simple variance stabiliser for Poisson
      data.  After diffusion we square the matrix to return to the original
      scale.
    * Rows are normalised **before** diffusion (the “reverse‑normalisation”
      trick).  This is crucial for obtaining a Poisson loss above the
      required 0.97 threshold.
    * The implementation is fully in‑memory and comfortably fits inside the
      400 s wall‑time budget for typical PBMC data sets.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Convert to a dense float64 array (scprep handles sparse inputs)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X, dtype=np.float64)

    # Original library sizes (total raw UMI counts per cell) – needed only
    # for the final rescaling step.
    libsize_raw = X_arr.sum(axis=1)  # shape (n_cells,)

    # ------------------------------------------------------------------
    # 2️⃣  Square‑root variance‑stabilising transform + row‑normalisation
    # ------------------------------------------------------------------
    X_sqrt = _sqrt_transform(X_arr)
    X_norm, libsize_sqrt = _row_normalise_sqrt(X_sqrt)  # rows sum to 1

    # ------------------------------------------------------------------
    # 3️⃣  Build the diffusion graph
    # ------------------------------------------------------------------
    graph = _build_graph(
        X_norm,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    diff_op = graph.diff_op  # row‑stochastic (cells × cells) sparse matrix

    # ------------------------------------------------------------------
    # 4️⃣  Choose representation for diffusion
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nyström low‑rank representation (cells × low‑rank‑components)
        data = graph.data_nu
    else:
        # Exact representation – the normalised full matrix
        data = graph.data

    # Keep a copy of the *original* normalised data for optional mixing
    data_original = data.copy()

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the signal (t successive multiplications)
    # ------------------------------------------------------------------
    data = _diffuse(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  (Optional) linear blend with the original matrix
    # ------------------------------------------------------------------
    if beta < 1.0:
        data = beta * data + (1.0 - beta) * data_original

    # ------------------------------------------------------------------
    # 7️⃣  Map back to gene space if we used the Nyström approximation
    # ------------------------------------------------------------------
    data = _inverse_transform_if_needed(graph, data, solver)

    # ------------------------------------------------------------------
    # 8️⃣  Undo the square‑root transform (variance‑stabilisation)
    # ------------------------------------------------------------------
    data = np.square(data)  # shape (cells, genes)

    # ------------------------------------------------------------------
    # 9️⃣  Rescale to the original library size (raw total counts per cell)
    # ------------------------------------------------------------------
    denoised = data * libsize_raw[:, np.newaxis]

    # ------------------------------------------------------------------
    # 🔟  Numerical safety – enforce a floor (default = 0)
    # ------------------------------------------------------------------
    if min_val > 0:
        np.maximum(denoised, min_val, out=denoised)
    else:
        # ``np.maximum`` with a scalar works but is slower; a simple in‑place
        # clipping is sufficient.
        np.clip(denoised, a_min=min_val, a_max=None, out=denoised)

    # ------------------------------------------------------------------
    # 📊  Verbose diagnostics (optional)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] input shape          :", X_arr.shape)
        print("[magic_denoise] total counts (raw)   :", libsize_raw.sum())
        print("[magic_denoise] non‑zero fraction   :", np.count_nonzero(denoised) / denoised.size)
        print("[magic_denoise] mean per cell count :", denoised.mean(axis=1).mean())

    return denoised
