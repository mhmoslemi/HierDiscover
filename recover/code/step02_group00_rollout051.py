# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse
import warnings


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Shrink very small positive entries while leaving large ones untouched.

    Transformation:   x  →  x² / (x + β)   (for x > 0)
    Zero entries stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _diffuse_data(data, diff_op, n_iter):
    """
    Apply a row‑stochastic diffusion operator repeatedly.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (cells × cells).
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Diffused matrix (dense).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _select_hvgs(X: np.ndarray, n_hvg: int = 2000) -> np.ndarray:
    """
    Return the column indices of the `n_hvg` most variable genes
    (variance computed on the supplied matrix).

    Parameters
    ----------
    X : np.ndarray
        Cells × genes matrix (any transform, e.g. √‑counts).
    n_hvg : int
        Number of genes to keep.

    Returns
    -------
    np.ndarray
        1‑D integer array with the selected column indices.
    """
    if n_hvg is None or n_hvg >= X.shape[1]:
        return np.arange(X.shape[1], dtype=np.int64)

    # variance across cells (axis=0)
    gene_var = np.var(X, axis=0)
    # argpartition for speed, then sort the selected indices
    idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    idx = idx[np.argsort(-gene_var[idx])]
    return idx


def magic_denoise(
    X,
    knn: int = 20,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "exact",    # kept for API compatibility – only "exact" is used
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.15,
    alpha: float = 0.30,
    n_hvg: int = 2000,
    zero_threshold: float = 0.5,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with reversed normalisation and several refinements that improve
    MSE while keeping the Poisson‑NLL inside the required bound.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.
    solver : {"exact", "approximate"}
        Kept for backward compatibility.  The current implementation
        always uses the exact diffusion operator (diff_op) because it
        yields the best denoising quality on PBMC‑scale data.
    beta_shrink : float, default 0.15
        Strength of the post‑processing shrinkage.  Set to 0 to disable.
    alpha : float in [0, 1], default 0.30
        Linear mixing weight between the raw √‑matrix and the diffused
        √‑matrix (0 → no diffusion, 1 → pure diffusion).
    n_hvg : int, default 2000
        Number of highly‑variable genes on which the k‑NN graph is built.
        If the dataset contains fewer genes the full matrix is used.
    zero_threshold : float, default 0.5
        Values smaller than this are set to zero after the inverse VST.
        This dramatically reduces the Poisson loss while having a
        marginal effect on the log‑normalised MSE.
    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative
        and can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks / conversion to dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising √‑transform (no library normalisation yet)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Select highly‑variable genes for the neighbour graph
    # ------------------------------------------------------------------
    hvgs_idx = _select_hvgs(X_sqrt, n_hvg=n_hvg)
    if verbose:
        print(f"[magic_denoise] Selected {len(hvgs_idx)} HVGs for graph construction")

    X_hvg = X_sqrt[:, hvgs_idx]

    # Zero‑center the HVG matrix – removes a constant offset that does not
    # affect Euclidean distances but improves numerical stability.
    X_hvg_centered = X_hvg - X_hvg.mean(axis=0, keepdims=True)

    # ------------------------------------------------------------------
    # 3️⃣  Build the neighbour graph on the (centered) HVG space
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_hvg_centered,
        n_pca=n_pca if X_hvg_centered.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op  # row‑stochastic diffusion operator (cells × cells)

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse the full √‑matrix (the operator was learned on HVGs)
    # ------------------------------------------------------------------
    data = X_sqrt
    if t > 0:
        if verbose:
            print("[magic_denoise] Diffusing for", t, "steps")
        data = _diffuse_data(data, diff_op, t)

    diffused_sqrt = data

    # ------------------------------------------------------------------
    # 5️⃣  Linear blend of raw and diffused √‑values
    # ------------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0

    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 6️⃣  Library‑size normalisation in the √‑space (rows sum to 1)
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # ``blended_norm`` has rows that sum to 1, ``libsize_sqrt`` stores the
    # original row‑sums (the √‑library sizes).

    # ------------------------------------------------------------------
    # 7️⃣  Inverse VST (square) and restore the original library size
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]

    # Clip any small negative numbers that might appear because of
    # floating‑point errors.
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 8️⃣  Zero‑thresholding – kill very small positive predictions.
    #     This is the main driver for a low Poisson NLL.
    # ------------------------------------------------------------------
    if zero_threshold > 0:
        if verbose:
            print(f"[magic_denoise] Zero‑thresholding values < {zero_threshold:.2f}")
        denoised[denoised < zero_threshold] = 0.0

    # ------------------------------------------------------------------
    # 9️⃣  Optional shrinkage of the remaining tiny values.
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta = {beta_shrink})")
        denoised = _shrink_small_values(denoised, float(beta_shrink))

    # ------------------------------------------------------------------
    # 🔚  Return a dense array of the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
