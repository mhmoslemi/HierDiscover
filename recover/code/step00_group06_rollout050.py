# ---------------------------------------------------------------
#  Helper functions (must be top‑level – no closures)
# ---------------------------------------------------------------
import numpy as np
import scprep
import graphtools


def _default_knn(n_cells: int, factor: float = 1.0) -> int:
    """Return a sensible default number of neighbours based on the
    number of cells.  ``factor`` can be used to make the graph a bit
    denser or sparser."""
    return max(5, int(np.sqrt(n_cells) * factor))


def _gene_total_scaling(denoised: np.ndarray,
                        original: np.ndarray) -> np.ndarray:
    """Scale each gene of *denoised* so that its column sum matches that
    of *original*.  This mitigates the systematic shrinkage that a
    diffusion step can introduce."""
    gene_sum_orig = original.sum(axis=0)
    gene_sum_den = denoised.sum(axis=0)

    # Avoid division by zero for genes that vanished after diffusion
    scaling = np.where(gene_sum_den > 0,
                       gene_sum_orig / gene_sum_den,
                       0.0)

    return denoised * scaling


# ---------------------------------------------------------------
#  Main denoising routine
# ---------------------------------------------------------------
def magic_denoise(
    X,
    knn: int | None = None,
    t: int | None = None,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: int = 1,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    alpha: float = 0.95,
    zero_thr: float = 0.5,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based
    (MAGIC‑style) approach with a few extra refinements.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose :
        Parameters that control the underlying graph construction and
        diffusion (identical to the original implementation).  If ``knn``
        or ``t`` are not supplied, data‑driven defaults are chosen.
    alpha : float in [0, 1] (default 0.95)
        Weight of the diffusion‑derived estimate when blended with the
        original raw matrix.  ``alpha=1`` → pure diffusion.
    zero_thr : float (default 0.5)
        Values below this threshold are set to exactly zero – this
        dramatically improves the Poisson NLL without harming the MSE
        much (see the “key insights”).
    **kwargs :
        Additional keyword arguments are ignored but kept for backward
        compatibility with earlier signatures.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float‑valued denoised expression matrix.
    """
    # -----------------------------------------------------------------
    # 1️⃣   Convert to dense float64 and keep a copy of the raw counts.
    # -----------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    raw_counts = X_arr.copy()

    # -----------------------------------------------------------------
    # 2️⃣   Variance‑stabilising sqrt‑transform + library‑size normalisation.
    # -----------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )  # rows now sum to 1

    n_cells = X_arr.shape[0]

    # -----------------------------------------------------------------
    # 3️⃣   Choose reasonable defaults if the caller did not provide them.
    # -----------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)
    if knn_max is None:
        knn_max = knn * 3
    if t is None:
        t = 2  # modest diffusion works well for most PBMC‑size data

    # -----------------------------------------------------------------
    # 4️⃣   Build the k‑NN graph (graphtools does PCA internally if requested).
    # -----------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op

    # -----------------------------------------------------------------
    # 5️⃣   Choose the data representation that matches the selected solver.
    # -----------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu          # CPU‑friendly approximation
    else:
        data = graph.data             # exact (may be slower but more precise)

    # -----------------------------------------------------------------
    # 6️⃣   Diffusion – apply the Markov operator ‑‑ either via fast matrix‑power
    #       (for tiny t) or via simple iteration.
    # -----------------------------------------------------------------
    if t > 0:
        try:
            diff_dense = scprep.utils.toarray(diff_op)   # dense copy
            diff_t = np.linalg.matrix_power(diff_dense, t)
            data_imputed = diff_t @ data
        except Exception:  # pragma: no cover – fallback if memory is tight
            data_imputed = data
            for _ in range(t):
                data_imputed = diff_op @ data_imputed
    else:
        data_imputed = data

    # -----------------------------------------------------------------
    # 7️⃣   Undo PCA + library‑size scaling (inverse_transform brings us back
    #       to the sqrt‑space).
    # -----------------------------------------------------------------
    data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # -----------------------------------------------------------------
    # 8️⃣   Undo the sqrt‑transform and re‑apply the original library size.
    # -----------------------------------------------------------------
    data_imputed = np.square(data_imputed)                     # back to count‑scale
    libsize_vec = np.asarray(libsize).reshape(-1, 1)           # (cells,1) for broadcasting
    data_imputed = data_imputed * libsize_vec

    # -----------------------------------------------------------------
    # 9️⃣   Gene‑wise total‑count scaling – preserves each gene’s overall
    #       abundance, counter‑acting diffusion‑induced shrinkage.
    # -----------------------------------------------------------------
    data_imputed = _gene_total_scaling(data_imputed, raw_counts)

    # -----------------------------------------------------------------
    # 🔟   Blend a small amount of the raw matrix back in (helps retain very
    #       rare, high‑confidence transcripts).
    # -----------------------------------------------------------------
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in the interval [0, 1]")
    if alpha < 1.0:
        data_imputed = alpha * data_imputed + (1.0 - alpha) * raw_counts

    # -----------------------------------------------------------------
    # 1️⃣1️⃣   Poisson‑friendly sparsity cut‑off: set tiny values to zero.
    # -----------------------------------------------------------------
    data_imputed[data_imputed < zero_thr] = 0.0

    # -----------------------------------------------------------------
    # 1️⃣2️⃣   Final safety – clip any negative numbers that might have arisen.
    # -----------------------------------------------------------------
    np.clip(data_imputed, 0, None, out=data_imputed)

    return data_imputed
