# ---------------------------------------------------------
#  Top‑level helper utilities (required by the rules)
# ---------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scanpy as sc
import sklearn.metrics


def _scale_to_original_gene_counts(denoised: np.ndarray,
                                   raw_counts: np.ndarray) -> np.ndarray:
    """
    Rescale each gene so that the column‑wise sum of ``denoised``
    equals the column‑wise sum of the original (raw) counts.

    Parameters
    ----------
    denoised : np.ndarray
        Imputed count matrix (cells × genes).
    raw_counts : np.ndarray
        Original raw count matrix (same shape).

    Returns
    -------
    np.ndarray
        ``denoised`` after gene‑wise scaling.
    """
    # Original gene totals (float for safe division)
    raw_gene_sum = raw_counts.sum(axis=0).astype(np.float64)

    # Totals after denoising
    imp_gene_sum = denoised.sum(axis=0).astype(np.float64)

    # Compute safe scaling factors
    #   * where imputed sum is zero → keep factor = 0 (gene will be zero)
    #   * where raw sum is zero   → also factor = 0 (no expression expected)
    #   * otherwise                factor = raw / imputed
    scale = np.zeros_like(raw_gene_sum, dtype=np.float64)
    nz_mask = imp_gene_sum != 0
    scale[nz_mask] = raw_gene_sum[nz_mask] / imp_gene_sum[nz_mask]

    # Apply gene‑wise scaling (broadcast over cells)
    denoised_scaled = denoised * scale
    return denoised_scaled


def _apply_threshold(mat: np.ndarray, thr: float) -> np.ndarray:
    """
    Set entries smaller than ``thr`` to zero.

    Parameters
    ----------
    mat : np.ndarray
        Input matrix (dense).
    thr : float
        Threshold value.

    Returns
    -------
    np.ndarray
        Matrix with small entries zeroed out (in‑place modification).
    """
    if thr is not None:
        mat[mat < thr] = 0.0
    return mat


# ---------------------------------------------------------
#  Main denoising routine
# ---------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 40.0,
    knn_max: int = None,
    random_state: int = None,
    n_jobs: int = 2,
    threshold: float = 0.5,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using a diffusion‑based
    approach (MAGIC‑style) with a few refinements that improve MSE
    while keeping the Poisson loss under the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, optional (default=30)
        Number of nearest neighbours for graph construction.
    t : int, optional (default=3)
        Diffusion time (number of matrix multiplications with the
        diffusion operator).
    n_pca : int, optional (default=50)
        Number of principal components used internally by
        :class:`graphtools.Graph`. If the gene dimension is smaller than
        ``n_pca`` it is set to ``None`` (i.e. no PCA).
    solver : {"approximate", "exact"}, optional (default="approximate")
        Which internal representation of the graph to use.  The
        approximate version is faster and already yields high‑quality
        results.
    decay : float, optional (default=40.0)
        Distance decay for the Gaussian kernel (larger ⇒ broader
        neighbourhood).
    knn_max : int, optional
        Upper bound for the number of neighbours examined when building
        the graph.  If ``None`` it defaults to ``3 * knn``.
    random_state : int or None, optional
        Random seed for reproducibility of the k‑NN search.
    n_jobs : int, optional (default=2)
        Parallelism for the nearest‑neighbour search.
    threshold : float, optional (default=0.5)
        Values smaller than this are forced to zero after the
        reconstruction step (helps Poisson NLL).
    verbose : bool, optional
        If True, prints a few diagnostic messages.
    **kwargs
        Additional arguments are ignored (kept for backward compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float‑64, non‑negative).  The matrix
        retains the original shape and can be passed directly to the
        provided evaluation functions.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Convert to dense float64 and keep a copy of the raw counts
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64, copy=False)
    raw_counts = X_raw.copy()                     # needed for gene‑wise scaling

    if verbose:
        print("[magic_denoise] raw matrix shape:", X_raw.shape)

    # ------------------------------------------------------------------
    # 2️⃣  Variance stabilising transform – square‑root
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_raw)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation (row‑wise to sum = 1)
    #     ``libsize`` stores the original row‑sums (sum of sqrt‑values)
    # ------------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # libsize is shape (n_cells,).  It is the factor that was multiplied
    # to bring each row to sum = 1.

    if verbose:
        print("[magic_denoise] after sqrt + lib‑size norm – mean row sum:",
              libsize.mean())

    # ------------------------------------------------------------------
    # 4️⃣  Build the diffusion graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # n_pca does not make sense when the gene dimension is already tiny
    use_n_pca = n_pca if X_norm.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_norm,
        n_pca=use_n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    if verbose:
        print("[magic_denoise] graph constructed – n_cells:",
              graph.n_obs, "n_features:", graph.n_features)

    # ------------------------------------------------------------------
    # 5️⃣  Choose the data matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu        # already normalised (unit‑norm)
    else:  # exact – use the original (potentially dense) data matrix
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op          # diffusion operator (Markov matrix)

    # ------------------------------------------------------------------
    # 6️⃣  Diffusion (t successive multiplications)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] starting diffusion – t =", t)

    for i in range(t):
        # ``diff_op`` can be sparse; ``dot`` works for both sparse & dense.
        data = diff_op.dot(data)

    if verbose:
        print("[magic_denoise] diffusion finished – check sum:",
              np.sum(data))

    # ------------------------------------------------------------------
    # 7️⃣  Inverse transform (only needed for the approximate solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # ------------------------------------------------------------------
    # 8️⃣  Undo the sqrt VST (square) and the cell‑wise normalisation
    # ------------------------------------------------------------------
    data = np.square(data)                     # back to count‑scale (still normalised)
    data = data * libsize[:, None]             # re‑apply the row‑wise scaling factor

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise re‑scaling so marginal gene totals match the raw data
    # ------------------------------------------------------------------
    data = _scale_to_original_gene_counts(data, raw_counts)

    # ------------------------------------------------------------------
    # 10️⃣  Threshold tiny values (helps Poisson NLL)
    # ------------------------------------------------------------------
    data = _apply_threshold(data, threshold)

    # ------------------------------------------------------------------
    # 11️⃣  Enforce non‑negativity (numerical artefacts may create tiny <0)
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    if verbose:
        print("[magic_denoise] final denoised matrix – mean:",
              data.mean(), "non‑zero fraction:",
              np.count_nonzero(data) / data.size)

    return data
