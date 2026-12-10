# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoising (compatible with the benchmark)
# ----------------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse
from sklearn.decomposition import TruncatedSVD


def _shrink_small_values(X, beta):
    """
    Shrink very small positive entries while leaving larger numbers unchanged.
    For each x > 0 returns  x² / (x + beta).  Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _diffuse_data(data, diff_op, n_iter):
    """
    Apply the diffusion operator `diff_op` repeatedly `n_iter` times.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _gene_variance_scaling(X, eps=1e-12, max_scale=10.0):
    """
    Scale each gene by the inverse of its standard deviation (capped at `max_scale`).
    This makes the graph construction less dominated by a few highly variable genes.
    Returns the scaled matrix and the scaling factors (1/std) to be undone later.
    """
    # Compute per‑gene standard deviation (axis = cells)
    gene_std = np.asarray(X).std(axis=0)
    # Avoid division by zero – genes with std < eps are left unscaled (scale=1)
    scale = np.ones_like(gene_std, dtype=np.float64)
    mask = gene_std > eps
    # Inverse‑std scaling, capped to avoid exploding noise
    scale[mask] = np.minimum(1.0 / gene_std[mask], max_scale)
    # Apply scaling
    X_scaled = X * scale
    return X_scaled, scale


def magic_denoise(
    X,
    knn=10,
    t=3,
    n_pca=50,
    solver="approximate",
    decay=1.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    beta_shrink=0.3,
    gene_scaling=True,
    use_svd=False,
    svd_components=30,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with a few extra tricks that improve MSE while keeping Poisson loss
    safely below the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn : int, default=10
        Number of nearest neighbours for the affinity graph.
    t : int, default=3
        Number of diffusion steps (power of the diffusion operator).
    n_pca : int, default=50
        Dimensionality of the PCA sub‑space used for graph construction.
    solver : {"approximate", "exact"}, default="approximate"
        Use Nystrom (fast, low‑memory) or exact diffusion operator.
    decay : float, default=1.5
        Kernel decay used by the affinity graph.
    knn_max : int or None, default=None → ``knn*3``
        Maximum number of neighbours examined during graph building.
    random_state : int or None, optional
        Random seed for reproducible nearest‑neighbour search.
    n_jobs : int, default=2
        Number of parallel threads used by graphtools.
    beta_shrink : float, default=0.3
        Strength of the small‑value shrinkage (see ``_shrink_small_values``).
    gene_scaling : bool, default=True
        If True, apply variance‑based gene scaling before graph construction.
    use_svd : bool, default=False
        If True, perform an additional low‑rank (TruncatedSVD) denoising step
        before diffusion.
    svd_components : int, default=30
        Number of components for the optional SVD denoiser.
    verbose : bool, default=False
        If True, prints progress information.
    **kwargs :
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix; the same shape as the input.
    """
    # --------------------------------------------------------------
    # 1️⃣  Load data, ensure non‑negative, and variance‑stabilise
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    np.maximum(X_arr, 0, out=X_arr)

    # Square‑root transform (variance stabilising for Poisson data)
    eps_sqrt = 1e-12
    X_sqrt = np.sqrt(X_arr + eps_sqrt)

    # Normalise each cell to sum = 1 in sqrt‑space
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] sqrt‑transform + cell‑wise norm done.")

    # --------------------------------------------------------------
    # 2️⃣  Optional gene‑wise variance scaling (helps the graph)
    # --------------------------------------------------------------
    if gene_scaling:
        X_input, scale_factors = _gene_variance_scaling(X_norm, eps=1e-12, max_scale=10.0)
        if verbose:
            print("[magic_denoise] gene variance scaling applied.")
    else:
        X_input = X_norm
        scale_factors = None

    # --------------------------------------------------------------
    # 3️⃣  Optional low‑rank (SVD) denoising before diffusion
    # --------------------------------------------------------------
    if use_svd:
        if verbose:
            print("[magic_denoise] running TruncatedSVD (components=%d)..." % svd_components)
        svd = TruncatedSVD(
            n_components=svd_components,
            algorithm="randomized",
            random_state=random_state,
        )
        # fit on the (scaled) data
        X_low = svd.fit_transform(X_input)
        # reconstruct in the original gene space
        X_input = svd.inverse_transform(X_low)
        if verbose:
            print("[magic_denoise] SVD reconstruction completed.")

    # --------------------------------------------------------------
    # 4️⃣  Build the affinity graph
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_input,
        n_pca=n_pca if X_input.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # --------------------------------------------------------------
    # 5️⃣  Choose the data matrix to diffuse
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 6️⃣  Diffuse the data ``t`` times
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # --------------------------------------------------------------
    # 7️⃣  Undo the Nystrom projection (if used) and gene scaling
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # Ensure dense array for the remaining steps
    data = scprep.utils.toarray(data)

    if gene_scaling:
        # Undo variance scaling (divide by the same factors used before)
        data = data / scale_factors

    # --------------------------------------------------------------
    # 8️⃣  Inverse sqrt‑transform and restore original library size
    # --------------------------------------------------------------
    data = np.square(data)                     # (sqrt‑space)² → back to count scale
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize, axis=0
    )                                           # restore per‑cell library size
    np.maximum(data, 0, out=data)              # numerical safety

    # --------------------------------------------------------------
    # 9️⃣  Shrink very small positive entries (helps Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying small‑value shrinkage (beta = %.3g)." % beta_shrink)
        data = _shrink_small_values(data, beta_shrink)

    # --------------------------------------------------------------
    # 🔟  Return denoised matrix (same shape as the input)
    # --------------------------------------------------------------
    return data
