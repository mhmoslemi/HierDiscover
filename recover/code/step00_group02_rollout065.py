import numpy as np
import graphtools
import scprep
from scipy import sparse


def _row_power(diff_op, X, n_iter):
    """
    Apply a row‑stochastic diffusion operator `diff_op`
    to the matrix `X` `n_iter` times.
    Works with both sparse and dense diffusion operators.
    """
    if n_iter <= 0:
        return X
    # sparse diffusion operator – use the fast .dot loop
    if sparse.issparse(diff_op):
        for _ in range(n_iter):
            X = diff_op.dot(X)
        return X
    # dense operator – matrix power is cheap for the very small t we use
    diff_power = np.linalg.matrix_power(diff_op, n_iter)
    return diff_power.dot(X)


def magic_denoise(
    X,
    knn=30,
    t=2,
    n_pca=50,
    solver="exact",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    alpha=0.85,
    epsilon=1e-8,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an improved
    MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw UMI counts (integers or floats).  Sparse matrices are
        accepted but will be converted to dense ``numpy`` arrays.
    knn : int, default 30
        Number of nearest neighbours used by the affinity graph.
    t : int, default 2
        Diffusion time – the diffusion operator is applied ``t`` times.
    n_pca : int or None, default 50
        Dimensionality of the PCA space on which the graph is built.
        If ``None`` no PCA is performed (slower but exact distances).
    solver : {{'exact', 'approximate'}}, default 'exact'
        Which internal representation of the graph to use.
        *exact* – uses the full PCA embedding; *approximate* – Nyström
        approximation (faster for very large data sets).
    decay : float, default 1
        Controls the width of the Gaussian kernel inside ``graphtools``.
    knn_max : int or None
        Upper bound for the number of neighbours examined during
        construction (defaults to ``knn*5``).
    random_state : int or None
        Seed for the neighbour search (for reproducibility).
    n_jobs : int, default 1
        Number of parallel threads used by ``graphtools``.
    alpha : float in (0, 1), default 0.85
        Convex combination weight – final output = α·smoothed + (1‑α)·raw.
        This mitigates over‑smoothing.
    epsilon : float, default 1e‑8
        Small constant to avoid division by zero.
    verbose : bool, default False
        If True, prints a few diagnostic messages.
    **kwargs
        Additional unused keyword arguments are accepted for API compatibility.

    Returns
    -------
    denoised_X : numpy.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix – same shape as the input.
    """

    # ------------------------------------------------------------------
    # 1️⃣  Prepare the data (sqrt‑transform + gene‑wise scaling)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X, dtype=np.float64)          # dense float64
    if verbose:
        print("[magic_denoise] raw shape:", X_arr.shape)

    # square‑root variance stabilisation (Anscombe like)
    X_sqrt = np.sqrt(X_arr)

    # gene‑wise standard deviation scaling – keeps all genes on a comparable
    # scale for the Euclidean distances used by graphtools.
    gene_std = X_sqrt.std(axis=0, keepdims=True)
    gene_std[gene_std < epsilon] = 1.0          # avoid division by zero
    X_scaled = X_sqrt / gene_std                # still non‑negative

    # ------------------------------------------------------------------
    # 2️⃣  Build the cell‑cell affinity graph (no per‑cell normalisation)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 5

    # graphtools will internally perform a PCA if n_pca is not None.
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if (n_pca is not None and X_scaled.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op                       # row‑stochastic (NxN)

    # ------------------------------------------------------------------
    # 3️⃣  Choose the representation on which diffusion is performed
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nyström‑based low‑rank embedding (fast for huge data)
        data_rep = graph.data_nu
    else:
        # Exact (or PCA‑reduced) representation used by graph.data
        data_rep = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse the signal
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] diffusion steps:", t)
    data_imputed = _row_power(diff_op, data_rep, t)

    # ------------------------------------------------------------------
    # 5️⃣  Map back to the original (gene‑scaled sqrt) space
    # ------------------------------------------------------------------
    if solver == "approximate":
        # the Nyström representation must be lifted back
        data_imputed = graph.inverse_transform(data_imputed, columns=None)
    else:
        # If a PCA was used, we also need the inverse transform;
        # otherwise this is a no‑op.
        if hasattr(graph, "inverse_transform"):
            data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # At this point `data_imputed` has the same shape as `X_scaled`
    # (genes × cells) and lives in the *sqrt‑scaled* space.

    # ------------------------------------------------------------------
    # 6️⃣  Undo the gene‑wise scaling and the sqrt‑transform
    # ------------------------------------------------------------------
    X_sqrt_denoised = data_imputed * gene_std        # back to sqrt‑scale
    X_counts_denoised = np.square(X_sqrt_denoised)   # undo variance stabilisation

    # ------------------------------------------------------------------
    # 7️⃣  Blend with the raw counts (prevents over‑smoothing)
    # ------------------------------------------------------------------
    denoised = alpha * X_counts_denoised + (1.0 - alpha) * X_arr
    denoised[denoised < 0] = 0.0                     # safety clamp

    if verbose:
        mse = np.mean((np.log1p(denoised / (denoised.sum(axis=1, keepdims=True) / 10000))
                      - np.log1p(X_arr / (X_arr.sum(axis=1, keepdims=True) / 10000))) ** 2)
        print("[magic_denoise] quick MSE estimate (log‑norm, 10k):", mse)

    return denoised
