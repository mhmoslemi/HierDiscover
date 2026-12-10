# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoising (reversed normalisation)
# ----------------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse
from sklearn.preprocessing import StandardScaler


def _shrink_small_values(X, beta):
    """Compress very small positive entries, leave zeros unchanged.

    For each x>0 returns x**2/(x+beta); larger beta -> stronger compression.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X, dtype=np.float64)

    pos = X > 0
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _diffuse_data(data, diff_op, n_iter):
    """Repeatedly apply the diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    *,
    knn=5,
    t=3,
    n_pca=50,
    solver="approximate",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    beta_shrink=0.2,
    transform="log1p",          # "log1p" (default) or "sqrt"
    standardize=True,           # Z‑score genes after transform
    verbose=False,
    **kwargs,
):
    """
    Denoise raw UMI counts with a MAGIC‑style diffusion that respects the
    “reverse‑normalisation” order (diffuse before library‑size normalisation).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 5
        Number of nearest neighbours for the graph.
    t : int, default 3
        Diffusion steps (power of the diffusion operator).
    n_pca : int, default 50
        Dimensionality of the PCA subspace used by ``graphtools.Graph``.
        Set to ``None`` to disable PCA.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the Nystrom approximation (faster, lower memory) or the
        exact diffusion operator.
    decay : float, default 1
        Decay factor for the kernel used in graph construction.
    knn_max : int or None, default ``knn*3``
        Maximum number of neighbours examined during graph building.
    random_state : int or None, optional
        Random seed for reproducible neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    beta_shrink : float, default 0.2
        Strength of the post‑diffusion shrinkage of tiny values (see
        ``_shrink_small_values``).  Set to 0 to disable.
    transform : {"log1p", "sqrt"}, default "log1p"
        Variance‑stabilising transform applied **before** diffusion.
    standardize : bool, default True
        If True, genes are centered and scaled to unit variance after the
        variance‑stabilising transform.  The scaling is undone after diffusion.
    verbose : bool, default False
        If True, prints a few diagnostic messages.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix; same shape as the input.
    """

    # ------------------------------------------------------------------
    # 1️⃣  Load raw counts and remember per‑cell library sizes
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # (cells, genes)
    libsize = X_arr.sum(axis=1, keepdims=True)                     # shape (cells,1)
    # Guard against empty cells (should not happen in PBMC)
    libsize[libsize == 0] = 1.0

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (log1p or sqrt)
    # ------------------------------------------------------------------
    if transform == "log1p":
        X_tr = np.log1p(X_arr)
    elif transform == "sqrt":
        X_tr = np.sqrt(X_arr)
    else:
        raise ValueError(f"Unsupported transform: {transform!r}")

    # ------------------------------------------------------------------
    # 3️⃣  (Optional) Gene‑wise standardisation – improves neighbour search
    # ------------------------------------------------------------------
    if standardize:
        scaler = StandardScaler(with_mean=True, with_std=True)
        X_tr = scaler.fit_transform(X_tr)

    # ------------------------------------------------------------------
    # 4️⃣  Build the k‑NN graph on the *transformed* data (no library‑size norm)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_tr,
        n_pca=n_pca if (X_tr.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Choose the matrix to diffuse (Nystrom vs exact)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                      # low‑dim Nystrom projected data
    else:  # exact
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the transformed data t times
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Undo the Nystrom projection (if used) and the gene‑wise standardisation
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    data = scprep.utils.toarray(data)

    if standardize:
        data = scaler.inverse_transform(data)

    # ------------------------------------------------------------------
    # 8️⃣  Inverse of the variance‑stabilising transform → back to (approx.) counts
    # ------------------------------------------------------------------
    if transform == "log1p":
        data = np.expm1(data)          # exp(x) - 1
    else:  # sqrt
        data = np.square(data)

    # Numerical artefacts may produce tiny negatives – clip them
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 9️⃣  Re‑scale each cell to its original library size
    # ------------------------------------------------------------------
    row_sums = data.sum(axis=1, keepdims=True)
    # Prevent division‑by‑zero (unlikely after diffusion)
    row_sums[row_sums == 0] = 1.0
    scale = libsize / row_sums
    data = data * scale

    # ------------------------------------------------------------------
    # 🔟  Shrink very small positive entries (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying shrinkage (beta =", beta_shrink, ")")
        data = _shrink_small_values(data, beta_shrink)

    # ------------------------------------------------------------------
    # 🡒  Return matrix of the original shape
    # ------------------------------------------------------------------
    return data
